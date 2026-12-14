import pandas as pd
from pyspark.sql import functions as F


def _row(check, table, violations, level="ERROR"):
    return {
        "check": check,
        "table": table,
        "violations": int(violations),
        "level": level,
        "status": "PASS" if violations == 0 else ("FAIL" if level == "ERROR" else "WARN"),
    }


def unique_key(df, table, key):
    total = df.count()
    distinct = df.select(key).distinct().count()
    return _row(f"unique {key}", table, total - distinct)


def not_null(df, table, column):
    return _row(f"not null {column}", table, df.filter(F.col(column).isNull()).count())


def foreign_key(child, child_table, child_col, parent, parent_col):
    parent_keys = parent.select(F.col(parent_col).alias("_k")).distinct()
    orphans = (
        child.filter(F.col(child_col).isNotNull())
        .join(parent_keys, F.col(child_col) == F.col("_k"), "left_anti")
        .count()
    )
    return _row(f"{child_col} exists in parent", child_table, orphans)


def value_rule(df, table, description, bad_condition, level="ERROR"):
    return _row(description, table, df.filter(bad_condition).count(), level)


def run_all(t, cast_failures):
    r = []

    for table, key in [
        ("customers", "customer_id"), ("products", "product_id"),
        ("sessions", "session_id"), ("events", "event_id"),
        ("orders", "order_id"), ("reviews", "review_id"),
    ]:
        r.append(unique_key(t[table], table, key))
        r.append(not_null(t[table], table, key))

    r += [
        foreign_key(t["sessions"], "sessions", "customer_id", t["customers"], "customer_id"),
        foreign_key(t["events"], "events", "session_id", t["sessions"], "session_id"),
        foreign_key(t["events"], "events", "product_id", t["products"], "product_id"),
        foreign_key(t["orders"], "orders", "customer_id", t["customers"], "customer_id"),
        foreign_key(t["order_items"], "order_items", "order_id", t["orders"], "order_id"),
        foreign_key(t["order_items"], "order_items", "product_id", t["products"], "product_id"),
        foreign_key(t["reviews"], "reviews", "order_id", t["orders"], "order_id"),
        foreign_key(t["reviews"], "reviews", "product_id", t["products"], "product_id"),
    ]

    r += [
        value_rule(t["products"], "products", "price > 0 and price >= cost",
                   (F.col("price_usd") <= 0) | (F.col("price_usd") < F.col("cost_usd"))),
        value_rule(t["reviews"], "reviews", "rating between 1 and 5",
                   ~F.col("rating").between(1, 5)),
        value_rule(t["order_items"], "order_items", "quantity > 0 and unit_price > 0",
                   (F.col("quantity") <= 0) | (F.col("unit_price_usd") <= 0)),
        value_rule(t["events"], "events", "event_type in known set",
                   ~F.col("event_type").isin("page_view", "add_to_cart", "checkout", "purchase")),
        value_rule(t["customers"], "customers", "age between 0 and 120",
                   ~F.col("age").between(0, 120), level="WARN"),
        value_rule(t["orders"], "orders", "total_usd <= subtotal_usd",
                   F.col("total_usd") > F.col("subtotal_usd") + 0.01),
    ]

    purchases = t["events"].filter(F.col("event_type") == "purchase").count()
    r.append(_row("purchase events equal orders", "events/orders",
                  abs(purchases - t["orders"].count())))

    ev_s = t["events"].select("session_id", "event_ts").join(
        t["sessions"].select("session_id", "start_time"), "session_id")
    r.append(value_rule(ev_s, "events", "event_ts not before session start",
                        F.col("event_ts") < F.col("start_time"), level="WARN"))

    sc = t["sessions"].select("session_id", "customer_id", "start_time").join(
        t["customers"].select("customer_id", "signup_date"), "customer_id")
    r.append(value_rule(sc, "sessions", "session not before customer signup_date",
                        F.to_date("start_time") < F.col("signup_date"), level="WARN"))

    for table, cols in cast_failures.items():
        for col, n in cols.items():
            r.append(_row(f"cast ok: {col}", table, n))

    return pd.DataFrame(r)
