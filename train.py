import argparse
from pathlib import Path

import torch

from core.config import load_config
from core.dataset import MMDataLoader
from core.losses import AAMMLoss
from core.metric import MetricsTop
from core.scheduler import get_scheduler
from core.utils import is_better, move_to_device, save_checkpoint, setup_seed
from models.aamm import build_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, default="configs/train_mosi.yaml")
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--dry_run_batches", type=int, default=0)
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument(
        "--ablation",
        type=str,
        default="",
        choices=["encoder_fusion", "module1_fusion", "full"],
        help="Run a framework ablation without editing the config file.",
    )
    return parser.parse_args()


def load_args(config_file: str):
    return load_config(config_file)


def apply_overrides(args, opt):
    if opt.seed != -1:
        args["base"]["seed"] = opt.seed
    if opt.batch_size is not None:
        args["base"]["batch_size"] = opt.batch_size
    if opt.lr is not None:
        args["base"]["lr"] = opt.lr
    if opt.epochs is not None:
        args["base"]["n_epochs"] = opt.epochs
    if opt.ablation:
        args.setdefault("model", {})["ablation"] = opt.ablation


def resolve_eval_keys(args, primary_key):
    keys = args["base"].get("save_eval_keys", [primary_key])
    if isinstance(keys, str):
        keys = [item.strip() for item in keys.split(",") if item.strip()]
    keys = list(keys)
    if primary_key not in keys:
        keys.insert(0, primary_key)

    unique_keys = []
    for key in keys:
        if key not in unique_keys:
            unique_keys.append(key)
    return unique_keys


def add_composite_metrics(metrics):
    mae_score = max(0.0, 1.0 - float(metrics["MAE"]) / 3.0)
    composite = (
        0.25 * float(metrics["Corr"])
        + 0.20 * mae_score
        + 0.15 * float(metrics["Has0_acc_2"])
        + 0.15 * float(metrics["Has0_F1_score"])
        + 0.125 * float(metrics["Mult_acc_5"])
        + 0.125 * float(metrics["Mult_acc_7"])
    )
    metrics["Composite"] = round(float(composite), 4)
    return metrics


def train_one_epoch(model, loader, optimizer, loss_fn, device, epoch, dry_run_batches=0):
    model.train()
    loss_sums = {}
    diag_sums = {}
    num_batches = 0

    for batch in loader:
        batch = move_to_device(batch, device)
        out = model(batch)
        loss_dict = loss_fn(out, batch)

        optimizer.zero_grad()
        loss_dict["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        num_batches += 1
        for key, value in loss_dict.items():
            loss_sums[key] = loss_sums.get(key, 0.0) + float(value.detach().cpu())
        for key, value in summarize_outputs(out).items():
            diag_sums[key] = diag_sums.get(key, 0.0) + value

        if dry_run_batches and num_batches >= dry_run_batches:
            break

    averaged = {key: value / max(1, num_batches) for key, value in loss_sums.items()}
    diagnostics = {key: value / max(1, num_batches) for key, value in diag_sums.items()}
    print(f"Train Epoch {epoch}: {averaged}")
    print(f"Train Diagnostics Epoch {epoch}: {diagnostics}")
    return averaged


@torch.no_grad()
def evaluate(model, loader, loss_fn, metric_fn, device, split="valid", dry_run_batches=0):
    model.eval()
    loss_sums = {}
    diag_sums = {}
    preds = []
    labels = []
    num_batches = 0

    for batch in loader:
        batch = move_to_device(batch, device)
        out = model(batch)
        loss_dict = loss_fn(out, batch)

        preds.append(out["sentiment_preds"].detach().cpu())
        labels.append(batch["labels"]["M"].detach().cpu())
        num_batches += 1
        for key, value in loss_dict.items():
            loss_sums[key] = loss_sums.get(key, 0.0) + float(value.detach().cpu())
        for key, value in summarize_outputs(out).items():
            diag_sums[key] = diag_sums.get(key, 0.0) + value

        if dry_run_batches and num_batches >= dry_run_batches:
            break

    metrics = add_composite_metrics(metric_fn(torch.cat(preds, dim=0), torch.cat(labels, dim=0)))
    averaged = {key: value / max(1, num_batches) for key, value in loss_sums.items()}
    diagnostics = {key: value / max(1, num_batches) for key, value in diag_sums.items()}
    print(f"{split.capitalize()} Loss: {averaged}")
    print(f"{split.capitalize()} Diagnostics: {diagnostics}")
    print(f"{split.capitalize()} Metrics: {metrics}")
    return metrics


def summarize_outputs(out):
    diagnostics = {}
    for modality in ("text", "audio", "vision"):
        valid = out["encoder"]["valid_masks"][modality].float()
        denom = valid.sum().clamp_min(1.0)
        diagnostics[f"gate_{modality}"] = float(
            ((out["module1"]["gates"][modality] * valid).sum() / denom).detach().cpu()
        )
        diagnostics[f"missing_{modality}"] = float(
            ((out["module1"]["erase_masks"][modality] * valid).sum() / denom).detach().cpu()
        )
        diagnostics[f"preserve_{modality}"] = float(
            ((out["module1"]["preserve_masks"][modality] * valid).sum() / denom).detach().cpu()
        )
    weights = out["fusion_weights"].detach().cpu().mean(dim=0)
    for index, modality in enumerate(("text", "audio", "vision")):
        diagnostics[f"fusion_{modality}"] = float(weights[index])
    if "fusion_reliability" in out:
        reliability = out["fusion_reliability"].detach().cpu().mean(dim=0)
        for index, modality in enumerate(("text", "audio", "vision")):
            diagnostics[f"fusion_rel_{modality}"] = float(reliability[index])
    module2 = out.get("module2", {})
    if out.get("active_modules", {}).get("module2") and "reliability_gates" in module2:
        for modality in ("text", "audio", "vision"):
            missing = module2["effective_missing"][modality].detach()
            denom = missing.sum().clamp_min(1.0)
            diagnostics[f"completion_gate_{modality}"] = float(
                ((module2["reliability_gates"][modality].detach() * missing).sum() / denom).cpu()
            )
            diagnostics[f"completion_support_{modality}"] = float(
                ((module2["source_support"][modality].detach() * missing).sum() / denom).cpu()
            )
    return diagnostics


def main():
    opt = parse_args()
    args = load_args(opt.config_file)
    apply_overrides(args, opt)

    setup_seed(args["base"]["seed"])
    if opt.device:
        device = torch.device(opt.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Seed: {args['base']['seed']}")
    print(f"Ablation: {args['model'].get('ablation', 'full')}")

    loaders = MMDataLoader(args)
    model = build_model(args).to(device)
    loss_fn = AAMMLoss(args)
    metric_fn = MetricsTop(args["base"]["train_mode"]).getMetics(args["dataset"]["datasetName"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args["base"]["lr"],
        weight_decay=args["base"]["weight_decay"],
    )
    scheduler = get_scheduler(optimizer, args)

    ckpt_root = Path("ckpt") / args["dataset"]["datasetName"]
    key_eval = args["base"].get("key_eval", "MAE")
    save_eval_keys = resolve_eval_keys(args, key_eval)
    ablation = args["model"].get("ablation", "full")
    best_metrics_by_key = {key: {} for key in save_eval_keys}
    best_epoch_by_key = {key: 0 for key in save_eval_keys}
    stale_epochs = 0
    patience = int(args["base"].get("early_stop_patience", 0) or 0)

    for epoch in range(1, args["base"]["n_epochs"] + 1):
        train_one_epoch(
            model,
            loaders["train"],
            optimizer,
            loss_fn,
            device,
            epoch,
            dry_run_batches=opt.dry_run_batches,
        )

        if args["base"].get("do_validation", True):
            metrics = evaluate(
                model,
                loaders["valid"],
                loss_fn,
                metric_fn,
                device,
                split="valid",
                dry_run_batches=opt.dry_run_batches,
            )
        else:
            metrics = evaluate(
                model,
                loaders["test"],
                loss_fn,
                metric_fn,
                device,
                split="test",
                dry_run_batches=opt.dry_run_batches,
            )

        primary_improved = False
        for save_key in save_eval_keys:
            if save_key not in metrics:
                available = ", ".join(sorted(metrics))
                raise KeyError(f"Metric '{save_key}' is not available. Available metrics: {available}")
            if is_better(metrics, best_metrics_by_key[save_key], save_key):
                best_metrics_by_key[save_key] = metrics
                best_epoch_by_key[save_key] = epoch
                primary_improved = primary_improved or save_key == key_eval
                if not opt.no_save:
                    save_checkpoint(
                        ckpt_root / f"best_{save_key}_{ablation}_{args['base']['seed']}.pth",
                        epoch,
                        model,
                        optimizer,
                        metrics,
                    )
                print(f"New best by {save_key}: {metrics}")

        if primary_improved:
            stale_epochs = 0
        else:
            stale_epochs += 1

        test_metrics = evaluate(
            model,
            loaders["test"],
            loss_fn,
            metric_fn,
            device,
            split="test",
            dry_run_batches=opt.dry_run_batches,
        )
        print(f"Epoch {epoch} Test Metrics: {test_metrics}")
        scheduler.step()

        if opt.dry_run_batches:
            print("Dry run finished after one epoch.")
            break
        if patience > 0 and stale_epochs >= patience:
            best_metrics = best_metrics_by_key[key_eval]
            best_epoch = best_epoch_by_key[key_eval]
            print(f"Early stopping at epoch {epoch}. Best {key_eval} was at epoch {best_epoch}: {best_metrics}")
            break

    for save_key in save_eval_keys:
        best_metrics = best_metrics_by_key[save_key]
        if best_metrics:
            best_epoch = best_epoch_by_key[save_key]
            print(f"Best Valid Metrics by {save_key} at epoch {best_epoch}: {best_metrics}")


if __name__ == "__main__":
    main()
