from pyspark.sql import Window
from pyspark.sql import functions as F

from src.config import GOLD_DIR, REFERENCE_END, SILVER_DIR, TRAIN_END, VALID_END
from src.spark_session import get_spark, to_pandas

SMOOTHING = 20

FEATURE_COLUMNS = [
    "price_usd", "margin_pct", "category",
    "product_hist_views", "product_hist_rate",
    "position_in_session", "prior_views", "prior_cart_adds",
    "prior_views_same_product", "secs_since_prev_event", "secs_since_session_start",
    "device", "source", "session_country", "hour", "day_of_week",
    "age", "marketing_opt_in",
]


def read(spark, name):
    return spark.read.parquet((SILVER_DIR / name).as_posix())


def add_session_counters(events):
    browse = (
        events.filter(F.col("event_type").isin("page_view", "add_to_cart"))
        .select("event_id", "session_id", "event_ts", "event_type", "product_id")
        .withColumn("is_view", (F.col("event_type") == "page_view").cast("int"))
        .withColumn("is_cart", (F.col("event_type") == "add_to_cart").cast("int"))
        .withColumn("ts_sec", F.col("event_ts").cast("long"))
    )
    w_session = Window.partitionBy("session_id").orderBy("event_ts", "event_id")
    w_before = w_session.rowsBetween(Window.unboundedPreceding, -1)
    w_same_product = (
        Window.partitionBy("session_id", "product_id")
        .orderBy("event_ts", "event_id")
        .rowsBetween(Window.unboundedPreceding, -1)
    )
    return (
        browse
        .withColumn("position_in_session", F.row_number().over(w_session))
        .withColumn("prior_views", F.coalesce(F.sum("is_view").over(w_before), F.lit(0)))
        .withColumn("prior_cart_adds", F.coalesce(F.sum("is_cart").over(w_before), F.lit(0)))
        .withColumn("prior_views_same_product",
                    F.coalesce(F.sum("is_view").over(w_same_product), F.lit(0)))
        .withColumn("secs_since_prev_event",
                    F.col("ts_sec") - F.lag("ts_sec").over(w_session))
    )


def label_views(events, browse):
    last_cart = (
        events.filter(F.col("event_type") == "add_to_cart")
        .groupBy("session_id", "product_id")
        .agg(F.max("event_ts").alias("last_cart_ts"))
    )
    return (
        browse.filter(F.col("is_view") == 1)
        .join(last_cart, ["session_id", "product_id"], "left")
        .withColumn("label",
                    F.when(F.col("last_cart_ts") >= F.col("event_ts"), 1).otherwise(0))
    )


def attach_context(views, sessions, customers, products):
    s = sessions.select(
        "session_id", "customer_id", "start_time", "device", "source",
        F.col("country").alias("session_country"))
    c = customers.select("customer_id", "age", "marketing_opt_in")
    p = products.select("product_id", "category", "price_usd", "cost_usd", "margin_usd")
    return (
        views.join(s, "session_id")
        .join(c, "customer_id", "left")
        .join(p, "product_id")
        .withColumn("margin_pct", F.col("margin_usd") / F.col("price_usd"))
        .withColumn("hour", F.hour("event_ts"))
        .withColumn("day_of_week", F.dayofweek("event_ts"))
        .withColumn("secs_since_session_start",
                    F.col("ts_sec") - F.col("start_time").cast("long"))
        .withColumn("marketing_opt_in", F.col("marketing_opt_in").cast("int"))
        .withColumn(
            "split",
            F.when(F.col("start_time") < F.lit(REFERENCE_END).cast("timestamp"), "reference")
            .when(F.col("start_time") < F.lit(TRAIN_END).cast("timestamp"), "train")
            .when(F.col("start_time") < F.lit(VALID_END).cast("timestamp"), "valid")
            .otherwise("test"),
        )
    )


def add_product_history(df):
    reference = df.filter(F.col("split") == "reference")
    global_rate = float(reference.agg(F.avg("label")).first()[0])
    stats = reference.groupBy("product_id").agg(
        F.count("*").alias("product_hist_views"), F.sum("label").alias("p_pos"))

    df = df.join(stats, "product_id", "left").fillna({"product_hist_views": 0, "p_pos": 0})
    df = df.withColumn(
        "product_hist_rate",
        (F.col("p_pos") + SMOOTHING * F.lit(global_rate))
        / (F.col("product_hist_views") + SMOOTHING),
    )
    return df, global_rate


def print_report(spark, out, global_rate):
    result = spark.read.parquet(out.as_posix())
    print("\nGOLD: view_features")
    print("=" * 70)
    print(f"rows (page views): {result.count():,}")
    print(f"reference-period add-to-cart rate used for smoothing: {global_rate:.4f}")

    summary = to_pandas(
        result.groupBy("split").agg(
            F.count("*").alias("rows"),
            F.round(F.avg("label"), 4).alias("label_rate"),
            F.min("event_ts").alias("first_event"),
            F.max("event_ts").alias("last_event"),
        ).orderBy("split")
    )
    print("\nsplit summary:")
    print(summary.to_string(index=False))

    null_counts = result.select(
        *[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in FEATURE_COLUMNS]
    ).first().asDict()
    nulls = {k: int(v) for k, v in null_counts.items() if v}
    print("\ncolumns with NULLs (expected: only secs_since_prev_event):", nulls or "none")
    print("\nschema:")
    result.printSchema()


def main():
    spark = get_spark("gold_view_features")
    events = read(spark, "events")
    sessions = read(spark, "sessions")
    customers = read(spark, "customers")
    products = read(spark, "products")

    browse = add_session_counters(events)
    views = label_views(events, browse)
    df = attach_context(views, sessions, customers, products)
    df, global_rate = add_product_history(df)

    final = df.select(
        "event_id", "session_id", "customer_id", "product_id", "event_ts", "split", "label",
        *FEATURE_COLUMNS,
    )
    out = GOLD_DIR / "view_features"
    final.write.mode("overwrite").parquet(out.as_posix())

    print_report(spark, out, global_rate)
    spark.stop()
    print("view_features written to", out)


if __name__ == "__main__":
    main()
