import sys

from pyspark.sql import functions as F

from src.config import BRONZE_DIR, SILVER_DIR, TABLES_DIR, TABLE_NAMES
from src.etl import quality
from src.spark_session import get_spark


def to_long(c):

    return F.col(c).cast("double").cast("long")


def to_int(c):
    return F.col(c).cast("double").cast("int")


def to_double(c):
    return F.col(c).cast("double")


def to_ts(c):
    return F.col(c).cast("timestamp")


def clean_text(c, upper=False):
    expr = F.trim(F.col(c))
    return F.upper(expr) if upper else F.lower(expr)


def apply_types(df, casts):
    probes = [
        F.sum(F.when(F.col(c).isNotNull() & expr.isNull(), 1).otherwise(0)).alias(c)
        for c, expr in casts.items()
    ]
    failures = {k: int(v or 0) for k, v in df.agg(*probes).collect()[0].asDict().items()}
    for c, expr in casts.items():
        df = df.withColumn(c, expr)
    return df, failures


def lineage_drop(df):
    return df.drop("_source_file", "_ingested_at")


def silver_customers(df):
    df, fail = apply_types(df, {
        "customer_id": to_long("customer_id"),
        "age": to_int("age"),
        "signup_date": F.col("signup_date").cast("date"),
    })
    df = (
        df.withColumn("marketing_opt_in", F.lower(F.trim(F.col("marketing_opt_in"))) == "true")
        .withColumn("country", clean_text("country", upper=True))
        .drop("name", "email")
    )
    return lineage_drop(df), fail


def silver_products(df):
    df, fail = apply_types(df, {
        "product_id": to_long("product_id"),
        "price_usd": to_double("price_usd"),
        "cost_usd": to_double("cost_usd"),
        "margin_usd": to_double("margin_usd"),
    })
    df = df.withColumn("category", F.trim(F.col("category"))).withColumn(
        "name", F.trim(F.col("name")))
    return lineage_drop(df), fail


def silver_sessions(df):
    df, fail = apply_types(df, {
        "session_id": to_long("session_id"),
        "customer_id": to_long("customer_id"),
        "start_time": to_ts("start_time"),
    })
    df = (
        df.withColumn("device", clean_text("device"))
        .withColumn("source", clean_text("source"))
        .withColumn("country", clean_text("country", upper=True))
    )
    return lineage_drop(df), fail


def silver_events(df):
    df, fail = apply_types(df, {
        "event_id": to_long("event_id"),
        "session_id": to_long("session_id"),
        "timestamp": to_ts("timestamp"),
        "product_id": to_long("product_id"),
        "qty": to_int("qty"),
        "cart_size": to_int("cart_size"),
        "discount_pct": to_int("discount_pct"),
        "amount_usd": to_double("amount_usd"),
    })
    df = (
        df.withColumnRenamed("timestamp", "event_ts")
        .withColumn("event_type", clean_text("event_type"))
        .withColumn("payment", clean_text("payment"))
        .withColumn("event_year", F.year("event_ts"))
    )
    return lineage_drop(df), fail


def silver_orders(df):
    df, fail = apply_types(df, {
        "order_id": to_long("order_id"),
        "customer_id": to_long("customer_id"),
        "order_time": to_ts("order_time"),
        "discount_pct": to_int("discount_pct"),
        "subtotal_usd": to_double("subtotal_usd"),
        "total_usd": to_double("total_usd"),
    })
    df = (
        df.withColumn("payment_method", clean_text("payment_method"))
        .withColumn("device", clean_text("device"))
        .withColumn("source", clean_text("source"))
        .withColumn("country", clean_text("country", upper=True))
    )
    return lineage_drop(df), fail


def silver_order_items(df):
    df, fail = apply_types(df, {
        "order_id": to_long("order_id"),
        "product_id": to_long("product_id"),
        "unit_price_usd": to_double("unit_price_usd"),
        "quantity": to_int("quantity"),
        "line_total_usd": to_double("line_total_usd"),
    })
    return lineage_drop(df), fail


def silver_reviews(df):
    df, fail = apply_types(df, {
        "review_id": to_long("review_id"),
        "order_id": to_long("order_id"),
        "product_id": to_long("product_id"),
        "rating": to_int("rating"),
        "review_time": to_ts("review_time"),
    })
    df = df.withColumn("review_text", F.trim(F.col("review_text")))
    return lineage_drop(df), fail


BUILDERS = {
    "customers": silver_customers,
    "products": silver_products,
    "sessions": silver_sessions,
    "events": silver_events,
    "orders": silver_orders,
    "order_items": silver_order_items,
    "reviews": silver_reviews,
}


def main():
    spark = get_spark("silver")
    silver, cast_failures = {}, {}

    for name in TABLE_NAMES:
        bronze_df = spark.read.parquet((BRONZE_DIR / name).as_posix())
        silver[name], cast_failures[name] = BUILDERS[name](bronze_df)
        silver[name] = silver[name].cache()

    print("\nDATA-QUALITY REPORT (silver)")
    print("=" * 78)
    report = quality.run_all(silver, cast_failures)

    import pandas as pd
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print(report.to_string(index=False))

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(TABLES_DIR / "data_quality_silver.csv", index=False)

    n_fail = int((report.status == "FAIL").sum())
    n_warn = int((report.status == "WARN").sum())
    print("=" * 78)
    print(f"checks: {len(report)}   FAIL: {n_fail}   WARN: {n_warn}")

    if n_fail:
        print("\nCritical checks failed; silver tables were NOT written.")
        spark.stop()
        sys.exit(1)

    print("\nSILVER OUTPUT")
    print("-" * 64)
    for name in TABLE_NAMES:
        out = SILVER_DIR / name
        writer = silver[name].write.mode("overwrite")
        if name == "events":
            writer = writer.partitionBy("event_year")
        writer.parquet(out.as_posix())
        rows = spark.read.parquet(out.as_posix()).count()
        print(f"{name:<14}{rows:>12,} rows   -> {out}")

    print("\nSilver schema of the biggest table (events):")
    spark.read.parquet((SILVER_DIR / "events").as_posix()).printSchema()
    spark.stop()
    print("Silver layer complete.")


if __name__ == "__main__":
    main()
