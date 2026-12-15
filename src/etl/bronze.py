import csv
import sys

from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from src.config import BRONZE_DIR, EXPECTED_ROWS, RAW_DIR, TABLE_NAMES
from src.etl.schemas import BRONZE_COLUMNS
from src.spark_session import get_spark


def check_header(path, expected):
    with path.open(newline="", encoding="utf-8-sig") as fh:
        header = next(csv.reader(fh))
    header = [h.strip() for h in header]
    if header != expected:
        raise ValueError(
            f"{path.name}: header mismatch.\n  expected: {expected}\n  found:    {header}"
        )


def ingest_table(spark, name):
    src = RAW_DIR / f"{name}.csv"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}. Copy the Kaggle CSV files into data/raw/.")

    columns = BRONZE_COLUMNS[name]
    check_header(src, columns)

    schema = StructType([StructField(c, StringType(), True) for c in columns])
    df = (
        spark.read.option("header", True)
        .option("multiLine", True)
        .option("quote", '"')
        .option("escape", '"')
        .option("encoding", "UTF-8")
        .schema(schema)
        .csv(src.as_posix())
        .withColumn("_source_file", F.lit(src.name))
        .withColumn("_ingested_at", F.current_timestamp())
    )

    out = BRONZE_DIR / name
    df.write.mode("overwrite").parquet(out.as_posix())

    written = spark.read.parquet(out.as_posix()).count()
    return written


def main():
    spark = get_spark("bronze")
    print("\nBRONZE INGESTION")
    print("-" * 64)
    print(f"{'table':<14}{'rows written':>14}{'expected':>12}   status")

    failed = False
    for name in TABLE_NAMES:
        rows = ingest_table(spark, name)
        expected = EXPECTED_ROWS[name]
        ok = rows == expected
        failed = failed or not ok
        print(f"{name:<14}{rows:>14,}{expected:>12,}   {'OK' if ok else 'MISMATCH'}")

    print("-" * 64)
    print(f"Output folder: {BRONZE_DIR}")
    spark.stop()
    if failed:
        print("\nAt least one row count differs from the expected value. "
              "Check that the CSV files are complete and unmodified.")
        sys.exit(1)
    print("\nBronze layer complete.")


if __name__ == "__main__":
    main()
