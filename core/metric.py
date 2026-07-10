import numpy as np
from sklearn.metrics import accuracy_score, f1_score


__all__ = ["MetricsTop"]


class MetricsTop:
    def __init__(self, train_mode: str):
        if train_mode != "regression":
            raise AssertionError("AAMM currently supports regression mode for MOSI.")
        self.metrics_dict = {
            "MOSI": self._eval_mosi_regression,
        }

    @staticmethod
    def _multiclass_acc(y_pred, y_true):
        return np.sum(np.round(y_pred) == np.round(y_true)) / float(len(y_true))

    def _eval_mosi_regression(self, y_pred, y_true):
        test_preds = y_pred.view(-1).cpu().detach().numpy()
        test_truth = y_true.view(-1).cpu().detach().numpy()

        test_preds_a7 = np.clip(test_preds, a_min=-3.0, a_max=3.0)
        test_truth_a7 = np.clip(test_truth, a_min=-3.0, a_max=3.0)
        test_preds_a5 = np.clip(test_preds, a_min=-2.0, a_max=2.0)
        test_truth_a5 = np.clip(test_truth, a_min=-2.0, a_max=2.0)

        mae = np.mean(np.absolute(test_preds - test_truth))
        corr = np.corrcoef(test_preds, test_truth)[0][1] if len(test_preds) > 1 else 0.0
        if np.isnan(corr):
            corr = 0.0
        mult_a7 = self._multiclass_acc(test_preds_a7, test_truth_a7)
        mult_a5 = self._multiclass_acc(test_preds_a5, test_truth_a5)

        non_zeros = np.array([i for i, value in enumerate(test_truth) if value != 0])
        if len(non_zeros) == 0:
            non_zeros = np.arange(len(test_truth))
        non_zeros_binary_truth = test_truth[non_zeros] > 0
        non_zeros_binary_preds = test_preds[non_zeros] > 0

        binary_truth = test_truth >= 0
        binary_preds = test_preds >= 0

        return {
            "Has0_acc_2": round(float(accuracy_score(binary_truth, binary_preds)), 4),
            "Has0_F1_score": round(float(f1_score(binary_truth, binary_preds, average="weighted")), 4),
            "Non0_acc_2": round(float(accuracy_score(non_zeros_binary_truth, non_zeros_binary_preds)), 4),
            "Non0_F1_score": round(
                float(f1_score(non_zeros_binary_truth, non_zeros_binary_preds, average="weighted")), 4
            ),
            "Mult_acc_5": round(float(mult_a5), 4),
            "Mult_acc_7": round(float(mult_a7), 4),
            "MAE": round(float(mae), 4),
            "Corr": round(float(corr), 4),
        }

    def getMetics(self, dataset_name: str):
        return self.metrics_dict[dataset_name.upper()]
