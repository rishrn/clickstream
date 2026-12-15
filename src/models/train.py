import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance

from src.config import (FIGURES_DIR, GOLD_DIR, MODELS_DIR, RANDOM_SEED, REFERENCE_END,
                        TABLES_DIR, TRAIN_END, VALID_END)
from src.models import data, evaluate, model_plots, pipelines

GRID = [{"learning_rate": lr, "max_leaf_nodes": leaves}
        for lr in (0.05, 0.1) for leaves in (15, 31, 63)]
ALL = "Boosting: all features"
SIMPLE = "Boosting: price + category"
BASELINE = "Overall rate (no model)"
TOLERANCE = 0.002


def tune(parts):
    rows = []
    for params in GRID:
        model = pipelines.boosted(params).fit(
            parts["train"][data.FEATURES], parts["train"][data.TARGET])
        p = model.predict_proba(parts["valid"][data.FEATURES])[:, 1]
        rows.append({**params, **evaluate.score(parts["valid"][data.TARGET], p)})
    table = pd.DataFrame(rows)
    best = table.sort_values("roc_auc").iloc[-1]
    best_params = {"learning_rate": float(best["learning_rate"]),
                   "max_leaf_nodes": int(best["max_leaf_nodes"])}
    return best_params, table


def candidates(best_params):
    return {
        BASELINE: (pipelines.prior_baseline(), ["price_usd"]),
        "Logistic regression": (pipelines.logistic(), data.FEATURES),
        SIMPLE: (pipelines.boosted(best_params), ["price_usd", "category"]),
        ALL: (pipelines.boosted(best_params), data.FEATURES),
    }


def select_final(metrics, specs):
    valid = metrics[(metrics["split"] == "valid") & (metrics["model"] != BASELINE)]
    valid = valid.set_index("model")["roc_auc"]
    near = [name for name, auc in valid.items() if auc >= valid.max() - TOLERANCE]
    return min(near, key=lambda name: len(specs[name][1]))


def importance_table(model, parts):
    sample = parts["valid"].sample(30_000, random_state=RANDOM_SEED)
    result = permutation_importance(
        model, sample[data.FEATURES], sample[data.TARGET],
        scoring="roc_auc", n_repeats=3, random_state=RANDOM_SEED)
    return pd.DataFrame({
        "feature": data.FEATURES,
        "auc_drop": result.importances_mean,
        "std": result.importances_std,
    }).sort_values("auc_drop", ascending=False).reset_index(drop=True)


def price_whatif(model, parts, features):
    sample = parts["test"].sample(20_000, random_state=RANDOM_SEED)
    rows = []
    for change in range(-50, 51, 10):
        x = sample[features].copy()
        x["price_usd"] = x["price_usd"] * (1 + change / 100)
        rows.append({"price_change_pct": change,
                     "mean_predicted_rate": model.predict_proba(x)[:, 1].mean()})
    table = pd.DataFrame(rows)
    now = table.loc[table["price_change_pct"] == 0, "mean_predicted_rate"].iloc[0]
    table["relative_to_current"] = table["mean_predicted_rate"] / now
    return table


def save_model(model, name, features, df, metrics, best_params, models_dir):
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "view_to_cart_model.joblib")
    test = metrics[(metrics["model"] == name) & (metrics["split"] == "test")].iloc[0]
    categorical = [c for c in data.CATEGORICAL if c in features]
    card = {
        "task": "predict whether a viewed product is added to the cart later in the same session",
        "selected_model": name,
        "estimator": type(model).__name__,
        "params": best_params,
        "features": features,
        "categorical": categorical,
        "categories": {c: [str(v) for v in df[c].cat.categories] for c in categorical},
        "price_range_usd": [float(df["price_usd"].min()), float(df["price_usd"].max())],
        "train_period": f"{REFERENCE_END} to {TRAIN_END}",
        "validation_period": f"{TRAIN_END} to {VALID_END}",
        "test_period": f"from {VALID_END}",
        "test_metrics": {k: float(test[k]) for k in ("roc_auc", "pr_auc", "log_loss", "brier")},
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
    }
    (models_dir / "model_card.json").write_text(json.dumps(card, indent=2))


def run(df, tables_dir=TABLES_DIR, figures_dir=FIGURES_DIR, models_dir=MODELS_DIR):
    tables_dir, figures_dir, models_dir = Path(tables_dir), Path(figures_dir), Path(models_dir)
    for d in (tables_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)
    parts = data.split(df)
    base_rate = float(parts["train"][data.TARGET].mean())
    print("\nSPLITS")
    for name, part in parts.items():
        print(f"  {name:<6}{len(part):>10,} rows   add-to-cart rate {part[data.TARGET].mean():.4f}")

    print("\nTUNING (validation set)")
    best_params, tuning = tune(parts)
    tuning.to_csv(tables_dir / "tuning_results.csv", index=False)
    print(tuning.round(4).to_string(index=False))
    print("best:", best_params)

    specs = candidates(best_params)
    fitted, test_scores, rows = {}, {}, []
    for name, (model, features) in specs.items():
        model.fit(parts["train"][features], parts["train"][data.TARGET])
        fitted[name] = model
        for split in data.SPLITS:
            p = model.predict_proba(parts[split][features])[:, 1]
            rows.append({"model": name, "split": split,
                         **evaluate.score(parts[split][data.TARGET], p)})
            if split == "test":
                test_scores[name] = p
    metrics = pd.DataFrame(rows)
    metrics.to_csv(tables_dir / "model_metrics.csv", index=False)
    print("\nMODEL COMPARISON")
    print(metrics.round(4).to_string(index=False))

    final_name = select_final(metrics, specs)
    final, final_features = fitted[final_name], specs[final_name][1]
    print(f"\nSELECTED MODEL: {final_name}  (fewest inputs within {TOLERANCE} "
          "validation ROC-AUC of the best)")

    y_test = parts["test"][data.TARGET]
    lift = evaluate.lift_table(y_test, test_scores[final_name])
    calib = evaluate.calibration_table(y_test, test_scores[final_name])
    importance = importance_table(fitted[ALL], parts)
    whatif = price_whatif(final, parts, final_features)
    for name, table in [("lift_by_decile", lift), ("calibration", calib),
                        ("feature_importance", importance), ("price_whatif", whatif)]:
        table.to_csv(tables_dir / f"{name}.csv", index=False)
        print(f"\n{name}")
        print(table.round(4).to_string(index=False))

    model_plots.fig_model_comparison(metrics, figures_dir, base_rate, SIMPLE, ALL)
    model_plots.fig_lift(lift, figures_dir)
    model_plots.fig_calibration(calib, figures_dir)
    model_plots.fig_importance(importance, figures_dir)
    model_plots.fig_whatif(whatif, figures_dir)
    save_model(final, final_name, final_features, df, metrics, best_params, models_dir)
    print("\nModel and model card saved to", models_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default=str(GOLD_DIR / "view_features"))
    args = parser.parse_args()
    run(data.load(args.features))


if __name__ == "__main__":
    main()
