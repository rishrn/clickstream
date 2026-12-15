from pathlib import Path

import pandas as pd
import streamlit as st

from src.app.predictor import Predictor
from src.config import FIGURES_DIR, MODELS_DIR, TABLES_DIR

st.set_page_config(page_title="Product conversion", layout="wide")


@st.cache_resource
def load_predictor():
    return Predictor(MODELS_DIR)


@st.cache_data
def load_table(name):
    path = Path(TABLES_DIR) / name
    return pd.read_csv(path) if path.exists() else None


def show_figure(name):
    path = Path(FIGURES_DIR) / name
    if path.exists():
        st.image(str(path))


st.title("Product conversion analytics")
st.caption("Synthetic e-commerce clickstream, 2020-2025. "
           "Conversion means a viewed product is added to the cart later in the same session.")

predictor = load_predictor()


overview, whatif, model_tab = st.tabs(["Overview", "Price what-if", "Model"])

with overview:
    funnel = load_table("funnel_overall.csv")
    if funnel is not None:
        cols = st.columns(len(funnel))
        for col, (_, row) in zip(cols, funnel.iterrows()):
            col.metric(row["stage"], f"{int(row['sessions']):,}",
                       f"{row['pct_of_all']:.1f}% of sessions")
    left, right = st.columns(2)
    with left:
        show_figure("02_category_conversion.png")
    with right:
        show_figure("03_price_band_conversion.png")


with whatif:
    st.subheader("What happens to the conversion estimate if the price changes?")
    left, right = st.columns([1, 2])
    with left:
        category = st.selectbox("Category", predictor.categories)
        price = st.slider("Current price (USD)", float(predictor.price_min),
                          float(predictor.price_max), 50.0, step=0.5)
        result = predictor.predict(price, category)
        st.metric("Estimated add-to-cart probability", f"{result['probability'] * 100:.1f}%")
        st.caption("Indicative only. Prices in the data were not changed experimentally, "
                   "so this shows an association, not a causal effect.")
    with right:
        changes = list(range(-40, 41, 10))
        table = pd.DataFrame(predictor.what_if(price, category, changes))
        chart = table.set_index("price_change_pct")[["probability"]]
        chart.columns = ["Estimated probability"]
        st.line_chart(chart)
        st.dataframe(table, hide_index=True)


with model_tab:
    metrics = predictor.card["test_metrics"]
    cols = st.columns(4)
    for col, key in zip(cols, ["roc_auc", "pr_auc", "log_loss", "brier"]):
        col.metric(key.replace("_", " ").upper(), f"{metrics[key]:.3f}")
    st.write(f"Selected model: **{predictor.card['selected_model']}** "
             f"({predictor.card['estimator']}), trained on {predictor.card['train_period']}, "
             f"tested on data {predictor.card['test_period']}.")
    left, right = st.columns(2)
    with left:
        show_figure("07_model_comparison.png")
        show_figure("09_calibration.png")
    with right:
        show_figure("08_lift_by_decile.png")
        show_figure("10_feature_importance.png")
