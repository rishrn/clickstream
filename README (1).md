# Product Conversion Analytics on E-commerce Clickstream Data

Big Data and AI business project. A PySpark pipeline turns seven raw clickstream and
order tables into analytics and a machine-learning model that predicts which viewed
products are added to the shopping cart, served through an API and a dashboard.

> **Links (fill in before submission)**
> - Repository: <https://github.com/rishrn/clickstream>
> - Demo video (3-5 min): `<video link>`

## Business problem

An online retailer wants to know which products turn page views into cart additions,
how sensitive conversion is to price, and which products to promote. See the report
for the full problem statement.

## Dataset

E-commerce Transactions + Clickstream (synthetic, 2020-2025), Kaggle:
<https://www.kaggle.com/datasets/wafaaelhusseini/e-commerce-transactions-clickstream>

Seven tables: customers (20,000), products (1,197), sessions (120,000),
events (760,958), orders (33,580), order_items (59,163), reviews (10,780).
Licence: _to be confirmed from the Kaggle page_. The data is synthetic; no real
customers are represented.

## Architecture (medallion layout)

```
data/raw (CSV)  ->  bronze (Parquet, raw strings)  ->  silver (typed, validated)
                ->  gold (features + aggregates)   ->  model  ->  API + dashboard
```

## Project structure

```
src/
  config.py            paths, table names, expected row counts, split dates
  spark_session.py     one SparkSession factory used by every job
  check_env.py         environment and data check
  etl/                 bronze.py, silver.py, quality.py, schemas.py
  features/            gold features, aggregates, EDA figures
  models/              data loading, pipelines, training, evaluation, plots
  app/                 predictor, FastAPI service, Streamlit dashboard
data/                  raw, bronze, silver, gold (git-ignored)
reports/               figures and tables produced by the pipeline
tests/                 pytest unit and API tests
docs/                  diagrams
notebooks/             Colab notebooks 01-04 with explanations and outputs
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# copy the seven Kaggle CSV files into data/raw/

python -m src.check_env            # 1. verify the setup
python -m src.etl.bronze           # 2. raw CSV -> Parquet
python -m src.etl.silver           # 3. typing, cleaning, data-quality report
python -m src.features.build_view_features   # 4. modelling table (gold)
python -m src.features.build_aggregates      # 5. business aggregates (CSV)
python -m src.features.eda_figures           # 6. figures for the report
python -m src.models.train                   # 7. train, compare and save the model
```

Requires Python 3.10+ and a Java 17 JDK (needed by Spark).

### Tests, API and dashboard

```bash
python -m pytest -q                                  # 23 tests
python -m uvicorn src.app.api:app --port 8000        # API, docs at http://127.0.0.1:8000/docs
python -m streamlit run src/app/dashboard.py         # dashboard
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"price_usd": 25, "category": "Books"}'
```

The API and the dashboard need `models/view_to_cart_model.joblib`, `models/model_card.json`
and the files in `reports/` from steps 3 and 2.

## References

See the Reference List in the report (Harvard style).
