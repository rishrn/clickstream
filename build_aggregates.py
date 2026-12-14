import pandas as pd
from pyspark.sql import functions as F

from src.config import GOLD_DIR, SILVER_DIR, TABLES_DIR
from src.spark_session import get_spark, to_pandas

PRICE_BANDS = [
    (1, "< 25", 0, 25),
    (2, "25-50", 25, 50),
    (3, "50-100", 50, 100),
    (4, "100-200", 100, 200),
    (5, "200-400", 200, 400),
    (6, "400+", 400, 1_000_000),
]


def read_silver(spark, name):
    return spark.read.parquet((SILVER_DIR / name).as_posix())


def price_band_label(col="price_usd"):
    expr = None
    for _, label, lo, hi in PRICE_BANDS:
        cond = (F.col(col) >= lo) & (F.col(col) < hi)
        expr = F.when(cond, label) if expr is None else expr.when(cond, label)
    return expr


def price_band_order(col="price_usd"):
    expr = None
    for order, _, lo, hi in PRICE_BANDS:
        cond = (F.col(col) >= lo) & (F.col(col) < hi)
        expr = F.when(cond, order) if expr is None else expr.when(cond, order)
    return expr


def session_flags(events, sessions):
    flags = events.groupBy("session_id").agg(
        F.max((F.col("event_type") == "page_view").cast("int")).alias("viewed"),
        F.max((F.col("event_type") == "add_to_cart").cast("int")).alias("carted"),
        F.max((F.col("event_type") == "checkout").cast("int")).alias("checkout"),
        F.max((F.col("event_type") == "purchase").cast("int")).alias("purchased"),
    )
    return sessions.join(flags, "session_id", "left").fillna(
        0, subset=["viewed", "carted", "checkout", "purchased"])


def overall_funnel(sess):
    tot = sess.agg(
        F.count("*").alias("sessions"), F.sum("viewed").alias("viewed"),
        F.sum("carted").alias("carted"), F.sum("checkout").alias("checkout"),
        F.sum("purchased").alias("purchased"),
    ).first()
    funnel = pd.DataFrame({
        "stage": ["Sessions", "Viewed a product", "Added to cart",
                  "Reached checkout", "Purchased"],
        "sessions": [int(tot["sessions"]), int(tot["viewed"]), int(tot["carted"]),
                     int(tot["checkout"]), int(tot["purchased"])],
    })
    funnel["pct_of_all"] = (funnel.sessions / funnel.sessions.iloc[0] * 100).round(2)
    funnel["pct_of_previous"] = (funnel.sessions / funnel.sessions.shift(1) * 100).round(2)
    return funnel


def segment_funnel(sess):
    parts = []
    for dim in ["device", "source", "country"]:
        g = to_pandas(
            sess.groupBy(dim).agg(
                F.count("*").alias("sessions"), F.sum("carted").alias("cart_sessions"),
                F.sum("checkout").alias("checkout_sessions"),
                F.sum("purchased").alias("purchase_sessions"),
            ).withColumnRenamed(dim, "value")
        )
        g.insert(0, "dimension", dim)
        parts.append(g)
    seg = pd.concat(parts, ignore_index=True)
    for c in ["cart_sessions", "checkout_sessions", "purchase_sessions"]:
        seg[c.replace("_sessions", "_rate")] = (seg[c] / seg["sessions"]).round(4)
    return seg.sort_values(["dimension", "value"])


def category_table(vf):
    cat = to_pandas(
        vf.groupBy("category").agg(
            F.count("*").alias("views"), F.sum("label").alias("cart_adds"),
            F.round(F.avg("price_usd"), 2).alias("avg_price_usd"))
    )
    cat["view_to_cart_rate"] = (cat.cart_adds / cat.views).round(4)
    return cat.sort_values("view_to_cart_rate", ascending=False)


def price_band_table(vf):
    band = to_pandas(
        vf.withColumn("price_band", price_band_label())
        .withColumn("band_order", price_band_order())
        .groupBy("band_order", "price_band")
        .agg(F.count("*").alias("views"), F.sum("label").alias("cart_adds"))
    )
    band["view_to_cart_rate"] = (band.cart_adds / band.views).round(4)
    return band.sort_values("band_order")


def product_table(vf, products):
    prod = to_pandas(
        vf.groupBy("product_id").agg(F.count("*").alias("views"),
                                     F.sum("label").alias("cart_adds"))
        .join(products.select("product_id", "name", "category", "price_usd"), "product_id")
    )
    prod["view_to_cart_rate"] = (prod.cart_adds / prod.views).round(4)
    return prod.sort_values("views", ascending=False)


def monthly_table(sessions, orders):
    m_sess = sessions.groupBy(F.date_format("start_time", "yyyy-MM").alias("month")).agg(
        F.count("*").alias("sessions"))
    m_ord = orders.groupBy(F.date_format("order_time", "yyyy-MM").alias("month")).agg(
        F.count("*").alias("orders"), F.round(F.sum("total_usd"), 2).alias("revenue_usd"))
    return to_pandas(m_sess.join(m_ord, "month", "outer").orderBy("month"))


def save(df, name):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES_DIR / name, index=False)
    print(f"\n{name}  ({len(df)} rows)")
    print(df.to_string(index=False, max_rows=12))


def main():
    spark = get_spark("gold_aggregates")
    events = read_silver(spark, "events")
    sessions = read_silver(spark, "sessions")
    orders = read_silver(spark, "orders")
    products = read_silver(spark, "products")
    vf = spark.read.parquet((GOLD_DIR / "view_features").as_posix())

    sess = session_flags(events, sessions)
    save(overall_funnel(sess), "funnel_overall.csv")
    save(segment_funnel(sess), "funnel_by_segment.csv")
    save(category_table(vf), "category_conversion.csv")
    save(price_band_table(vf), "price_band_conversion.csv")
    save(product_table(vf, products), "product_conversion.csv")
    save(monthly_table(sessions, orders), "monthly_trend.csv")

    spark.stop()
    print("\nAggregates complete. CSV files are in", TABLES_DIR)


if __name__ == "__main__":
    main()
