import importlib
import platform
import shutil
import subprocess
import sys
import tempfile

from src.config import EXPECTED_ROWS, RAW_DIR, TABLE_NAMES

PACKAGES = [
    "pyspark", "pandas", "numpy", "pyarrow", "sklearn", "matplotlib",
    "seaborn", "plotly", "fastapi", "uvicorn", "streamlit", "joblib", "pydantic",
]


def line(label, value, ok=True):
    print(f"  [{'OK' if ok else '!!'}] {label:<22}{value}")
    return ok


def main():
    good = True
    print("\nSYSTEM")
    line("python", sys.version.split()[0])
    line("platform", f"{platform.system()} {platform.release()} ({platform.machine()})")

    print("\nJAVA (needed by Spark)")
    java = shutil.which("java")
    if java:
        res = subprocess.run([java, "-version"], capture_output=True, text=True)
        first = (res.stderr or res.stdout).strip().splitlines()[0]
        line("java", first)
    else:
        good = line("java", "NOT FOUND - install a JDK 17 and reopen the terminal", False)

    print("\nPACKAGES")
    for pkg in PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            line(pkg, getattr(mod, "__version__", "installed"))
        except Exception as exc:
            good = line(pkg, f"MISSING ({type(exc).__name__}) - run: pip install -r requirements.txt", False)

    print("\nDATA FILES in data/raw/")
    for name in TABLE_NAMES:
        path = RAW_DIR / f"{name}.csv"
        if path.exists():
            with path.open("rb") as fh:
                n = sum(1 for _ in fh) - 1
            ok = n >= EXPECTED_ROWS[name] * 0.99
            note = f"{n:,} rows (expected about {EXPECTED_ROWS[name]:,})"
            good = line(f"{name}.csv", note, ok) and good
        else:
            good = line(f"{name}.csv", "NOT FOUND", False)

    print("\nSPARK SMOKE TEST")
    try:
        from src.spark_session import get_spark

        spark = get_spark("check_env")
        line("spark version", spark.version)
        line("count job", f"spark.range(1000).count() = {spark.range(1000).count()}")
        with tempfile.TemporaryDirectory() as tmp:
            target = f"{tmp}/probe"
            spark.range(100).write.mode("overwrite").parquet(target)
            back = spark.read.parquet(target).count()
            line("parquet write/read", f"wrote 100 rows, read back {back}", back == 100)
        spark.stop()
    except Exception as exc:
        good = line("spark", f"FAILED: {type(exc).__name__}: {str(exc)[:300]}", False)
        if platform.system() == "Windows":
            print("      On Windows, Parquet writes often need winutils/HADOOP_HOME,"
                  " or run the project inside WSL2. Paste this output to Claude.")

    print("\nRESULT:", "ALL GOOD - ready for the bronze step" if good else "FIX THE [!!] LINES ABOVE")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
