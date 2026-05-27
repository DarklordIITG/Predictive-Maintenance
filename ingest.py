import argparse
import logging
import sqlite3
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

RAW_COLS = [
    "engine_id", "cycle",
    "op_setting_1", "op_setting_2", "op_setting_3",
    *[f"s{i}" for i in range(1, 22)],
]


def load_raw_split(path):
    df = pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLS)
    df.dropna(axis=1, how="all", inplace=True)
    df[["engine_id", "cycle"]] = df[["engine_id", "cycle"]].astype(int)
    return df


def apply_schema(conn, schema_path):
    conn.executescript(schema_path.read_text(encoding="utf-8"))
    conn.commit()


def ingest_split(conn, df, split):
    (
        df[["engine_id"]]
        .drop_duplicates()
        .assign(dataset_split=split)
        .to_sql("engines", conn, if_exists="append", index=False, method="multi")
    )
    df.assign(dataset_split=split).to_sql(
        "sensor_readings", conn, if_exists="append", index=False, method="multi"
    )
    log.info("sensor_readings [%s] <- %d rows", split, len(df))


def ingest_truth(conn, path, n_engines):
    rul = pd.read_csv(path, sep=r"\s+", header=None, names=["true_rul"])
    if len(rul) != n_engines:
        raise ValueError(f"truth file has {len(rul)} rows; expected {n_engines}")
    pd.DataFrame({
        "engine_id": range(1, n_engines + 1),
        "dataset_split": "test",
        "true_rul": rul["true_rul"].values,
    }).to_sql("truth_data", conn, if_exists="append", index=False, method="multi")
    log.info("truth_data <- %d labels", len(rul))


def run(db_path, raw_dir):
    required = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]
    missing = [f for f in required if not (raw_dir / f).exists()]
    if missing:
        log.error("Missing raw files: %s", missing)
        sys.exit(1)

    schema_path = Path(__file__).parent / "schema.sql"
    if not schema_path.exists():
        log.error("schema.sql not found at %s", schema_path)
        sys.exit(2)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        apply_schema(conn, schema_path)
        log.info("Schema applied -> %s", db_path)

        train_df = load_raw_split(raw_dir / "train_FD001.txt")
        test_df  = load_raw_split(raw_dir / "test_FD001.txt")

        ingest_split(conn, train_df, "train")
        ingest_split(conn, test_df,  "test")
        ingest_truth(conn, raw_dir / "RUL_FD001.txt", test_df["engine_id"].nunique())

        conn.commit()
        log.info("Ingestion complete.")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db",      default="data/cmapss.db")
    parser.add_argument("--raw-dir", default="data/raw")
    args = parser.parse_args()
    run(Path(args.db), Path(args.raw_dir))
