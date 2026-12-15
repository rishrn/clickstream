import os

from src.config import ROOT


def get_spark(app_name: str = "clickstream"):
    from pyspark.sql import SparkSession

    driver_memory = os.environ.get("SPARK_DRIVER_MEMORY", "4g")

    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.warehouse.dir", (ROOT / "spark-warehouse").as_posix())
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def to_pandas(df):
    import pandas as pd

    rows = df.collect()
    return pd.DataFrame([r.asDict() for r in rows], columns=df.columns)
