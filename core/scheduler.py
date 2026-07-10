import torch


def get_scheduler(optimizer, args):
    epochs = max(1, int(args["base"].get("n_epochs", 1)))
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

