import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, TABLES_DIR

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
FUNNEL_BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.dpi": 110,
})


def headline(ax, title, subtitle):
    ax.set_title(title, pad=26)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=MUTED, va="bottom")


def save(fig, figures_dir, name):
    path = Path(figures_dir) / name
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved", path)


def fig_funnel(tables, figures_dir):
    f = pd.read_csv(Path(tables) / "funnel_overall.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(f))[::-1]
    ax.barh(y, f.sessions, color=FUNNEL_BLUES[: len(f)], height=0.62)
    for yi, row in zip(y, f.itertuples()):
        extra = "" if pd.isna(row.pct_of_previous) or row.Index <= 1 else \
            f"  ({row.pct_of_previous:.0f}% of previous stage)"
        ax.text(row.sessions + f.sessions.max() * 0.012, yi,
                f"{row.sessions:,.0f}  -  {row.pct_of_all:.0f}% of sessions{extra}",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(f.stage)
    ax.set_xlim(0, f.sessions.max() * 1.75)
    ax.xaxis.set_visible(False)
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    last, carted, checkout = f.iloc[-1], f.iloc[2], f.iloc[3]
    headline(ax, f"{last.pct_of_all:.0f}% of sessions end in a purchase",
             f"{100 - carted.pct_of_previous:.0f}% of sessions never add a product to the cart; "
             f"{100 - checkout.pct_of_previous:.0f}% of carts do not reach checkout")
    save(fig, figures_dir, "01_funnel.png")


def fig_category(tables, figures_dir):
    c = pd.read_csv(Path(tables) / "category_conversion.csv").sort_values("view_to_cart_rate")
    overall = c.cart_adds.sum() / c.views.sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(c.category, c.view_to_cart_rate * 100, color=BLUE, height=0.62)
    for i, r in enumerate(c.itertuples()):
        ax.text(r.view_to_cart_rate * 100 + 0.5, i, f"{r.view_to_cart_rate * 100:.1f}%",
                va="center", fontsize=9, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.axvline(overall * 100, color=ORANGE, lw=1.5, ls="--")
    ax.text(overall * 100 + 0.4, -0.75, f"all products {overall * 100:.1f}%", color=ORANGE,
            fontsize=9, va="center")
    ax.set_xlim(0, c.view_to_cart_rate.max() * 100 * 1.15)
    ax.set_xlabel("Page views that lead to an add-to-cart (%)")
    ax.grid(axis="y", visible=False)
    best, worst = c.iloc[-1], c.iloc[0]
    headline(ax, "Conversion varies a lot by product category",
             f"{best.category} converts {best.view_to_cart_rate / worst.view_to_cart_rate:.1f}x "
             f"better than {worst.category}")
    save(fig, figures_dir, "02_category_conversion.png")


def fig_price_band(tables, figures_dir):
    b = pd.read_csv(Path(tables) / "price_band_conversion.csv").sort_values("band_order")
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"{r.price_band}\n{r.views / 1000:,.0f}k views" for r in b.itertuples()]
    ax.bar(labels, b.view_to_cart_rate * 100, color=BLUE, width=0.62)
    for i, r in enumerate(b.itertuples()):
        ax.text(i, r.view_to_cart_rate * 100 + 0.7, f"{r.view_to_cart_rate * 100:.1f}%",
                ha="center", fontsize=9)
    ax.set_ylim(0, b.view_to_cart_rate.max() * 100 * 1.15)
    ax.set_xlabel("Product price band (USD) and number of page views")
    ax.set_ylabel("Views that lead to add-to-cart (%)")
    ax.grid(axis="x", visible=False)
    first, last = b.iloc[0], b.iloc[-1]
    headline(ax, "The higher the price, the lower the conversion",
             f"{first.view_to_cart_rate * 100:.0f}% of views convert below 25 USD, "
             f"only {last.view_to_cart_rate * 100:.0f}% above 400 USD")
    save(fig, figures_dir, "03_price_band_conversion.png")


def fig_segments(tables, figures_dir):
    s = pd.read_csv(Path(tables) / "funnel_by_segment.csv")
    overall = s[s.dimension == "device"].purchase_sessions.sum() / \
        s[s.dimension == "device"].sessions.sum()
    dims = [("device", "Device"), ("source", "Traffic source"), ("country", "Country")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True,
                             gridspec_kw={"width_ratios": [3, 6, 17]})
    for ax, (dim, label) in zip(axes, dims):
        d = s[s.dimension == dim].sort_values("purchase_rate")
        ax.bar(d.value, d.purchase_rate * 100, color=BLUE, width=0.6)
        ax.axhline(overall * 100, color=ORANGE, lw=1.3, ls="--")
        ax.set_xlabel(label)
        ax.tick_params(axis="x", rotation=60 if dim == "country" else 30, labelsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 40)
    axes[0].set_ylabel("Sessions that purchase (%)")
    axes[0].text(0.02, overall * 100 + 1.5, f"overall {overall * 100:.1f}%", color=ORANGE,
                 fontsize=8.5, transform=axes[0].get_yaxis_transform())
    spread = s.purchase_rate.max() - s.purchase_rate.min()
    fig.suptitle("Device, traffic source and country barely change the purchase rate",
                 x=0.01, y=0.985, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.885, f"All 26 segments sit within {spread * 100:.1f} percentage points "
             "of each other", fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    path = Path(figures_dir) / "04_segments_flat.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved", path)


def fig_price_scatter(tables, figures_dir):
    p = pd.read_csv(Path(tables) / "product_conversion.csv").sort_values("price_usd")
    y = p.view_to_cart_rate * 100
    rho = p[["price_usd", "view_to_cart_rate"]].corr(method="spearman").iloc[0, 1]
    trend = y.rolling(61, center=True, min_periods=20).median()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.scatter(p.price_usd, y, s=22, color=BLUE, alpha=0.5, edgecolor="white", linewidth=0.6)
    ax.plot(p.price_usd, trend, color=ORANGE, lw=2.2)
    ax.text(p.price_usd.iloc[0], trend.iloc[0] + 5, "median of the nearest 60 products",
            color=ORANGE, fontsize=9, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 25, 50, 100, 250, 500])
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Product price (USD, log scale)")
    ax.set_ylabel("Views that lead to add-to-cart (%)")
    ax.set_ylim(0, 45)
    headline(ax, "Price sensitivity at product level",
             f"Each dot is one of {len(p):,} products; Spearman rank correlation of price "
             f"with conversion = {rho:.2f}")
    save(fig, figures_dir, "05_price_vs_conversion.png")


def fig_monthly(tables, figures_dir):
    m = pd.read_csv(Path(tables) / "monthly_trend.csv")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(range(len(m)), m.orders, color=BLUE, lw=2)
    ax.axhline(m.orders.mean(), color=ORANGE, lw=1.2, ls="--")
    ax.set_xlim(-1, len(m) + 7)
    ax.text(len(m) + 0.3, m.orders.mean(), f"average\n{m.orders.mean():.0f}", color=ORANGE,
            ha="left", va="center", fontsize=9)
    ticks = [i for i, mo in enumerate(m.month) if mo.endswith("-01")]
    ax.set_xticks(ticks)
    ax.set_xticklabels([m.month[i][:4] for i in ticks])
    ax.set_ylim(0, m.orders.max() * 1.2)
    ax.set_ylabel("Orders per month")
    ax.grid(axis="x", visible=False)
    headline(ax, "Order volume is flat: no growth and no seasonality",
             f"Monthly orders stay between {m.orders.min():.0f} and {m.orders.max():.0f} "
             "(a typical sign of generated data)")
    save(fig, figures_dir, "06_monthly_orders.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=str(TABLES_DIR))
    ap.add_argument("--figures", default=str(FIGURES_DIR))
    a = ap.parse_args()
    Path(a.figures).mkdir(parents=True, exist_ok=True)
    for fn in (fig_funnel, fig_category, fig_price_band, fig_segments,
               fig_price_scatter, fig_monthly):
        fn(a.tables, a.figures)
    print("\nAll figures written to", a.figures)


if __name__ == "__main__":
    main()
