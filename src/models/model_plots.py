import matplotlib.pyplot as plt
import numpy as np

from src.features.eda_figures import BLUE, GRID, INK, MUTED, ORANGE, headline, save


def fig_model_comparison(metrics, figures_dir, base_rate, simple, full):
    t = metrics[metrics["split"] == "test"].set_index("model")
    order = list(t.index)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    panels = [("roc_auc", "ROC-AUC (test)", 0.5, "chance 0.50"),
              ("pr_auc", "PR-AUC (test)", base_rate, f"no-skill {base_rate:.2f}")]
    for ax, (col, label, ref, ref_label) in zip(axes, panels):
        ax.scatter(t.loc[order, col], range(len(order)), s=70, color=BLUE, zorder=3)
        ax.axvline(ref, color=ORANGE, lw=1.3, ls="--")
        ax.text(ref, len(order) + 0.05, ref_label, color=ORANGE, fontsize=8.5, ha="center",
                zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        for i, name in enumerate(order):
            ax.text(t.loc[name, col], i + 0.22, f"{t.loc[name, col]:.3f}", ha="center",
                    fontsize=9, color=INK)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order)
        ax.set_xlabel(label)
        ax.set_ylim(-0.6, len(order) + 0.45)
        lo = min(t[col].min(), ref) - 0.03
        ax.set_xlim(lo, t[col].max() + 0.04)
        ax.grid(axis="y", visible=False)
    gain = t.loc[full, "roc_auc"] - t.loc[simple, "roc_auc"]
    title = ("Extra features add nothing beyond price and category" if gain < 0.005
             else "Extra features improve on price and category")
    fig.suptitle(title, x=0.01, y=0.99, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.9, f"Test ROC-AUC: price + category {t.loc[simple, 'roc_auc']:.3f}, "
             f"all features {t.loc[full, 'roc_auc']:.3f}; chance is 0.50",
             fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(f"{figures_dir}/07_model_comparison.png", dpi=200)
    plt.close(fig)
    print("saved", f"{figures_dir}/07_model_comparison.png")


def fig_lift(lift, figures_dir):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(lift["decile"].astype(int), lift["cart_rate"] * 100, color=BLUE, width=0.7)
    overall = (lift["cart_rate"] * lift["views"]).sum() / lift["views"].sum() * 100
    ax.axhline(overall, color=ORANGE, lw=1.4, ls="--")
    ax.text(10.45, overall + 0.8, f"average {overall:.1f}%", color=ORANGE, fontsize=9, ha="right")
    for r in lift.itertuples():
        ax.text(int(r.decile), r.cart_rate * 100 + 0.8, f"{r.cart_rate * 100:.0f}%",
                ha="center", fontsize=8.5)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Score decile on the test period (1 = views the model ranks most likely to convert)")
    ax.set_ylabel("Views that lead to add-to-cart (%)")
    ax.set_ylim(0, lift["cart_rate"].max() * 100 * 1.18)
    ax.grid(axis="x", visible=False)
    top, bottom = lift.iloc[0], lift.iloc[-1]
    headline(ax, "Model scores separate likely from unlikely conversions",
             f"Top 10% of views convert at {top.cart_rate * 100:.0f}% ({top.lift:.1f}x average); "
             f"bottom 10% at {bottom.cart_rate * 100:.0f}% ({bottom.lift:.1f}x)")
    save(fig, figures_dir, "08_lift_by_decile.png")


def fig_calibration(calib, figures_dir):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    hi = max(calib["mean_predicted"].max(), calib["observed_rate"].max()) * 100 * 1.1
    ax.plot([0, hi], [0, hi], color=GRID, lw=2, zorder=1)
    ax.text(hi * 0.62, hi * 0.56, "perfect calibration", color=MUTED, fontsize=8.5, rotation=40)
    ax.plot(calib["mean_predicted"] * 100, calib["observed_rate"] * 100, color=BLUE, lw=2,
            marker="o", markersize=7, markeredgecolor="white")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Average predicted probability (%)")
    ax.set_ylabel("Observed add-to-cart rate (%)")
    gap = (calib["mean_predicted"] - calib["observed_rate"]).abs().max() * 100
    title = ("Predicted probabilities closely match what happened" if gap <= 3
             else "Predicted probabilities drift from what happened")
    headline(ax, title,
             f"Largest gap across the 10 score bins: {gap:.1f} percentage points (test period)")
    save(fig, figures_dir, "09_calibration.png")


def fig_importance(importance, figures_dir, top=10):
    t = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(t["feature"], t["auc_drop"], color=BLUE, height=0.62)
    for i, v in enumerate(t["auc_drop"]):
        ax.text(v + t["auc_drop"].max() * 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_xlim(0, t["auc_drop"].max() * 1.15)
    ax.grid(axis="y", visible=False)
    lead, second = importance.iloc[0], importance.iloc[1]
    headline(ax, "Which features the model relies on",
             f"Shuffling {lead['feature']} costs {lead['auc_drop']:.3f} AUC; "
             f"no other feature costs more than {second['auc_drop']:.3f}")
    save(fig, figures_dir, "10_feature_importance.png")


def fig_whatif(whatif, figures_dir):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(whatif["price_change_pct"], (whatif["relative_to_current"] - 1) * 100, color=BLUE,
            lw=2.2, marker="o", markersize=6, markeredgecolor="white")
    ax.axhline(0, color=GRID, lw=1.2)
    ax.axvline(0, color=GRID, lw=1.2)
    ax.set_xlabel("Change in product price (%)")
    ax.set_ylabel("Change in predicted add-to-cart rate (%)")
    down = whatif.loc[whatif["price_change_pct"] == -10, "relative_to_current"]
    up = whatif.loc[whatif["price_change_pct"] == 10, "relative_to_current"]
    sub = ""
    if len(down) and len(up):
        sub = (f"A 10% price cut changes the predicted rate by {(down.iloc[0] - 1) * 100:+.1f}%, "
               f"a 10% rise by {(up.iloc[0] - 1) * 100:+.1f}%. Indicative only: not a causal estimate")
    headline(ax, "What-if: how price changes the predicted conversion", sub)
    save(fig, figures_dir, "11_price_whatif.png")
