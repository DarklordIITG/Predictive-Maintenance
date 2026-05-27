import sqlite3
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, f1_score, mean_squared_error, r2_score
from xgboost import XGBClassifier, XGBRegressor


FEATURE_COLS = [
    "op_setting_1", "op_setting_2", "op_setting_3",
    "s2",  "s3",  "s4",  "s7",  "s8",
    "s11", "s12", "s13", "s15", "s17",
    "s2_roll5",  "s3_roll5",  "s4_roll5",  "s7_roll5",  "s8_roll5",
    "s11_roll5", "s12_roll5", "s13_roll5", "s15_roll5", "s17_roll5",
    "s2_roll10",  "s3_roll10",  "s4_roll10",  "s7_roll10",  "s8_roll10",
    "s11_roll10", "s12_roll10", "s13_roll10", "s15_roll10", "s17_roll10",
    "s2_delta",  "s3_delta",  "s4_delta",  "s7_delta",  "s8_delta",
    "s11_delta", "s12_delta", "s13_delta", "s15_delta", "s17_delta",
]

REG_TARGET = "rul_capped"
CLF_TARGET = "fail_30"

XGB_REG_PARAMS = {
    "n_estimators": 600,
    "learning_rate": 0.04,
    "max_depth": 6,
    "subsample": 0.80,
    "colsample_bytree": 0.75,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.5,
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}

XGB_CLF_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 5,
    "subsample": 0.80,
    "colsample_bytree": 0.70,
    "min_child_weight": 3,
    "scale_pos_weight": 3.2,
    "reg_alpha": 0.05,
    "reg_lambda": 1.2,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}

RF_REG_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 4,
    "n_jobs": -1,
    "random_state": 42,
}

RF_CLF_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 2,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": 42,
}


def load_features(conn):
    cols = ", ".join(FEATURE_COLS)
    query = (
        f"SELECT engine_id, dataset_split, cycle, {cols}, "
        f"{REG_TARGET}, {CLF_TARGET} "
        f"FROM v_features ORDER BY engine_id, dataset_split, cycle"
    )
    df = pd.read_sql_query(query, conn)

    before = len(df)
    df.dropna(subset=FEATURE_COLS, inplace=True)
    dropped = before - len(df)
    if dropped > 0:
        print(f"  Dropped {dropped} rows with NaN values (rolling window warmup)")

    return df


def split_train_test(df):
    train_df = df[df["dataset_split"] == "train"].copy()
    test_df  = df[df["dataset_split"] == "test"].copy()
    return train_df, test_df


def get_arrays(train_df, test_df, target):
    X_train = train_df[FEATURE_COLS].values
    y_train = train_df[target].values
    X_test  = test_df[FEATURE_COLS].values
    y_test  = test_df[target].values
    return X_train, y_train, X_test, y_test


def run_regressors(X_train, y_train, X_test, y_test):
    print("\n" + "-" * 65)
    print("  REGRESSION  |  Target: rul_capped (remaining useful life in cycles)")
    print("-" * 65)

    models = [
        ("Random Forest Regressor", RandomForestRegressor(**RF_REG_PARAMS)),
        ("XGBoost Regressor",       XGBRegressor(**XGB_REG_PARAMS)),
    ]

    results = []
    for name, model in models:
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start

        preds = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae  = float(np.mean(np.abs(y_test - preds)))
        r2   = r2_score(y_test, preds)

        print(f"  {name}")
        print(f"    RMSE = {rmse:.2f}  |  MAE = {mae:.2f}  |  R2 = {r2:.4f}  ({elapsed:.1f}s)")

        results.append({"model": name, "rmse": rmse, "mae": mae, "r2": r2})

    return results


def run_classifiers(X_train, y_train, X_test, y_test):
    print("\n" + "-" * 65)
    print("  CLASSIFICATION  |  Target: fail_30 (failure within 30 cycles)")
    print("-" * 65)

    models = [
        ("Random Forest Classifier", RandomForestClassifier(**RF_CLF_PARAMS)),
        ("XGBoost Classifier",       XGBClassifier(**XGB_CLF_PARAMS)),
    ]

    results = []
    for name, model in models:
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start

        preds = model.predict(X_test)
        f1    = f1_score(y_test, preds, average="binary")
        report = classification_report(
            y_test, preds,
            target_names=["no-fail", "fail"],
            digits=4,
            zero_division=0
        )

        print(f"\n  {name}  ({elapsed:.1f}s)")
        for line in report.splitlines():
            print(f"    {line}")

        results.append({"model": name, "f1": f1})

    return results


def print_summary(reg_results, clf_results):
    print("\n" + "=" * 65)
    print("  SUMMARY: Random Forest vs XGBoost")
    print("=" * 65)

    print("\n  Regression Results:")
    print(f"  {'Model':<30}  {'RMSE':>8}  {'MAE':>8}  {'R2':>8}")
    print(f"  {'-'*30}  {'-'*8}  {'-'*8}  {'-'*8}")

    best_rmse = min(reg_results, key=lambda x: x["rmse"])
    for r in reg_results:
        tag = "  <- best" if r is best_rmse else ""
        print(f"  {r['model']:<30}  {r['rmse']:>8.2f}  {r['mae']:>8.2f}  {r['r2']:>8.4f}{tag}")

    print("\n  Classification Results:")
    print(f"  {'Model':<30}  {'F1 Score':>10}")
    print(f"  {'-'*30}  {'-'*10}")

    best_f1 = max(clf_results, key=lambda x: x["f1"])
    for r in clf_results:
        tag = "  <- best" if r is best_f1 else ""
        print(f"  {r['model']:<30}  {r['f1']:>10.4f}{tag}")

    rmse_diff = reg_results[0]["rmse"] - reg_results[1]["rmse"]
    f1_diff   = clf_results[1]["f1"]   - clf_results[0]["f1"]
    print(f"\n  XGBoost vs RF  |  RMSE improvement: {rmse_diff:+.2f} cycles  |  F1 improvement: {f1_diff:+.4f}")
    print("=" * 65 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Train RF and XGBoost on CMAPSS FD001")
    parser.add_argument("--db", default="data/cmapss.db", help="Path to SQLite database")
    parser.add_argument("--apply-views", action="store_true", help="Re-register SQL views before training")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"Error: Database not found at {db_path}. Please run ingest.py first.")
        return

    conn = sqlite3.connect(db_path)

    try:
        if args.apply_views:
            sql_file = Path(__file__).parent / "features.sql"
            conn.executescript(sql_file.read_text(encoding="utf-8"))
            print("  SQL views registered from features.sql")

        print("\n  Loading features from v_features ...")
        df = load_features(conn)
        print(f"  Loaded {len(df)} rows  x  {len(FEATURE_COLS)} features  ({df['engine_id'].nunique()} engines)")

        train_df, test_df = split_train_test(df)
        print(f"  Train: {len(train_df)} rows ({train_df['engine_id'].nunique()} engines)")
        print(f"  Test:  {len(test_df)} rows ({test_df['engine_id'].nunique()} engines)")

        reg_results = run_regressors(*get_arrays(train_df, test_df, REG_TARGET))
        clf_results = run_classifiers(*get_arrays(train_df, test_df, CLF_TARGET))

        print_summary(reg_results, clf_results)

    finally:
        conn.close()


if __name__ == "__main__":
    main()
