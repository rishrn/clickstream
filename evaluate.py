import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)


def score(y_true, p):
    return {
        "roc_auc": roc_auc_score(y_true, p),
        "pr_auc": average_precision_score(y_true, p),
        "log_loss": log_loss(y_true, p),
        "brier": brier_score_loss(y_true, p),
    }


def lift_table(y_true, p, bins=10):
    d = pd.DataFrame({"y": y_true, "p": p})
    d["decile"] = pd.qcut(d["p"].rank(method="first", ascending=False), bins,
                          labels=range(1, bins + 1))
    table = d.groupby("decile", observed=True).agg(
        views=("y", "size"), cart_rate=("y", "mean"), avg_score=("p", "mean")
    ).reset_index()
    table["lift"] = table["cart_rate"] / d["y"].mean()
    return table


def calibration_table(y_true, p, bins=10):
    d = pd.DataFrame({"y": y_true, "p": p})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), bins, labels=range(1, bins + 1))
    return d.groupby("bin", observed=True).agg(
        views=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")
    ).reset_index()
