BRONZE_COLUMNS = {
    "customers": [
        "customer_id", "name", "email", "country", "age", "signup_date", "marketing_opt_in",
    ],
    "products": [
        "product_id", "category", "name", "price_usd", "cost_usd", "margin_usd",
    ],
    "sessions": [
        "session_id", "customer_id", "start_time", "device", "source", "country",
    ],
    "events": [
        "event_id", "session_id", "timestamp", "event_type", "product_id", "qty",
        "cart_size", "payment", "discount_pct", "amount_usd",
    ],
    "orders": [
        "order_id", "customer_id", "order_time", "payment_method", "discount_pct",
        "subtotal_usd", "total_usd", "country", "device", "source",
    ],
    "order_items": [
        "order_id", "product_id", "unit_price_usd", "quantity", "line_total_usd",
    ],
    "reviews": [
        "review_id", "order_id", "product_id", "rating", "review_text", "review_time",
    ],
}
