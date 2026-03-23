#!/usr/bin/env python3
import logging
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import spearmanr, pearsonr
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import PartialDependenceDisplay

from xgboost import XGBRegressor
import shap


# =========================
# CONFIG
# =========================
RANDOM_STATE = 42
BASE_DIR = Path(".")
MARKET_PATH = BASE_DIR / "market_features.xlsx"
GREENWASHING_PATH = BASE_DIR / "greenwashing_results_excel/sustainability_reports_greenwashing.xlsx"
OUTPUT_DIR = BASE_DIR / "xgboost_greenwashing_outputs_iqr"
OUTPUT_DIR.mkdir(exist_ok=True)


# =========================
# LOGGING
# =========================
def setup_logger():
    logger = logging.getLogger("greenwashing_xgb")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)

    fh = logging.FileHandler(OUTPUT_DIR / "run.log", mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


# =========================
# LOAD + MERGE
# =========================
def load_and_merge(logger):
    logger.info("Loading source files")
    df = pd.read_excel(MARKET_PATH, sheet_name="Combined Data")
    gw = pd.read_excel(GREENWASHING_PATH)

    selected_columns = [
        "Company Name", "Ticker Symbol", "Current ISO Country Code - Headquarters",
        "State/Province", "City", "International, Domestic, Both Indicator",
        "Data Year - Fiscal", "Monthly Market Capitalization", "Employees",
        "Assets - Total", "Revenue - Total", "Earnings Before Interest (EBITDA)",
        "Earnings Before Interest and Taxes (EBIT)", "Net Income (Loss)",
        "Total Debt Including Current", "Stockholders Equity - Parent (SEQ)",
        "Return on Equity (ROE)", "Debt to Equity Ratio"
    ]

    features_mappings = {
        "Ticker Symbol": "symbol",
        "Current ISO Country Code - Headquarters": "country",
        "State/Province": "state",
        "City": "city",
        "International, Domestic, Both Indicator": "international",
        "Data Year - Fiscal": "year",
        "Monthly Market Capitalization": "market_cap",
        "Employees": "employees",
        "Assets - Total": "assets",
        "Revenue - Total": "revenue",
        "Earnings Before Interest (EBITDA)": "ebitda",
        "Earnings Before Interest and Taxes (EBIT)": "ebit",
        "Net Income (Loss)": "income",
        "Total Debt Including Current": "debt",
        "Stockholders Equity - Parent (SEQ)": "seq",
        "Return on Equity (ROE)": "roe",
        "Debt to Equity Ratio": "der",
    }

    df = df[selected_columns].rename(columns=features_mappings)
    df["symbol"] = df["symbol"].astype(str).str.lower()
    df = df[df["symbol"].notnull() & df["year"].notnull()].copy()

    gw["symbol"] = gw["symbol"].astype(str).str.lower()

    merged = pd.merge(df, gw, on=["symbol", "year"], how="inner")
    merged["greenwashing"] = merged.apply(
        lambda x: x["num_claims"] / (x["num_claims"] + x["num_actions"])
        if (x["num_claims"] + x["num_actions"]) > 0 else np.nan,
        axis=1
    )
    merged = merged.dropna(subset=["greenwashing"]).reset_index(drop=True)
    merged = merged[merged["symbol"] != "nan"].copy()

    logger.info("Merged rows: %d | firms: %d", len(merged), merged["symbol"].nunique())
    return merged

'''
# =========================
# CLEANING / NOISE REMOVAL
# =========================
def remove_outliers(df, logger):
    logger.info("Removing noise using 1st-99th percentile trimming on raw numeric market features")

    num_raw = [
        "market_cap", "employees", "assets", "revenue",
        "ebitda", "ebit", "income", "debt", "seq", "roe", "der"
    ]

    mask = pd.Series(False, index=df.index)
    bounds = {}
    removed_counts = {}

    for col in num_raw:
        lo = df[col].quantile(0.01)
        hi = df[col].quantile(0.99)
        bounds[col] = (lo, hi)
        removed_counts[col] = int(((df[col] < lo) | (df[col] > hi)).sum())
        mask |= (df[col] < lo) | (df[col] > hi)

    cleaned = df.loc[~mask].copy().reset_index(drop=True)

    lines = [
        "Noise / outlier removal method",
        "- Build greenwashing = num_claims / (num_claims + num_actions)",
        "- For each raw numeric market feature, compute 1st and 99th percentiles",
        "- Drop rows outside that range on any feature",
        f"- Original rows: {len(df)}",
        f"- Removed rows: {int(mask.sum())}",
        f"- Remaining rows: {len(cleaned)}",
        f"- Remaining firms: {cleaned['symbol'].nunique()}",
        "",
        "Per-feature outlier counts:"
    ]

    for k, v in removed_counts.items():
        lo, hi = bounds[k]
        lines.append(f"- {k}: {v} outside [{lo:.6g}, {hi:.6g}]")

    (OUTPUT_DIR / "cleaning_method.txt").write_text("\n".join(lines), encoding="utf-8")

    cleaned.to_csv(OUTPUT_DIR / "greenwashing_cleaned_dataset.csv", index=False)
    cleaned.to_excel(OUTPUT_DIR / "greenwashing_cleaned_dataset.xlsx", index=False)

    logger.info("Cleaned rows: %d | firms: %d", len(cleaned), cleaned["symbol"].nunique())
    return cleaned


'''


# =========================
# CLEANING / NOISE REMOVAL
# =========================
def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def remove_outliers(df, logger, k=3.0, use_signed_log=True):
    logger.info(
        "Removing noise using IQR-based outlier detection "
        "(k=%.2f, signed_log=%s) on numeric market features",
        k, use_signed_log
    )

    num_raw = [
        "market_cap", "employees", "assets", "revenue",
        "ebitda", "ebit", "income", "debt", "seq", "roe", "der"
    ]

    mask = pd.Series(False, index=df.index)
    bounds = {}
    removed_counts = {}

    for col in num_raw:
        s = pd.to_numeric(df[col], errors="coerce")

        if use_signed_log:
            s_work = signed_log1p(s)
        else:
            s_work = s.copy()

        q1 = s_work.quantile(0.25)
        q3 = s_work.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - k * iqr
        upper = q3 + k * iqr

        col_mask = (s_work < lower) | (s_work > upper)
        col_mask = col_mask.fillna(False)

        mask |= col_mask

        bounds[col] = {
            "lower": lower,
            "upper": upper,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
        }
        removed_counts[col] = int(col_mask.sum())

    cleaned = df.loc[~mask].copy().reset_index(drop=True)

    lines = [
        "Noise / outlier removal method",
        "- Build greenwashing = num_claims / (num_claims + num_actions)",
        f"- For each numeric market feature, detect outliers using the IQR rule with k = {k:.2f}",
        "- Outlier bounds are defined as [Q1 - k*IQR, Q3 + k*IQR]",
        f"- Signed log transform applied before IQR: {use_signed_log}",
        "- Rows flagged as outliers on any selected feature are removed",
        f"- Original rows: {len(df)}",
        f"- Removed rows: {int(mask.sum())}",
        f"- Remaining rows: {len(cleaned)}",
        f"- Remaining firms: {cleaned['symbol'].nunique()}",
        "",
        "Per-feature outlier counts and IQR bounds:"
    ]

    for col in num_raw:
        b = bounds[col]
        lines.append(
            f"- {col}: {removed_counts[col]} outliers | "
            f"Q1={b['q1']:.6g}, Q3={b['q3']:.6g}, IQR={b['iqr']:.6g}, "
            f"lower={b['lower']:.6g}, upper={b['upper']:.6g}"
        )

    (OUTPUT_DIR / "cleaning_method.txt").write_text("\n".join(lines), encoding="utf-8")

    cleaned.to_csv(OUTPUT_DIR / "greenwashing_cleaned_dataset.csv", index=False)
    cleaned.to_excel(OUTPUT_DIR / "greenwashing_cleaned_dataset.xlsx", index=False)

    logger.info("Cleaned rows: %d | firms: %d", len(cleaned), cleaned["symbol"].nunique())
    return cleaned




# =========================
# CORRELATIONS + P-VALUES
# =========================
def compute_correlations(df, logger):
    logger.info("Computing feature correlations and p-values")

    numeric_features = [
        "market_cap", "employees", "assets", "revenue",
        "ebitda", "ebit", "income", "debt", "seq", "roe", "der", "year"
    ]

    rows = []
    for col in numeric_features:
        tmp = df[[col, "greenwashing"]].copy()
        tmp[col] = pd.to_numeric(tmp[col], errors="coerce")
        tmp["greenwashing"] = pd.to_numeric(tmp["greenwashing"], errors="coerce")
        tmp = tmp.dropna()

        sr, sp = spearmanr(tmp[col], tmp["greenwashing"])
        pr, pp = pearsonr(tmp[col], tmp["greenwashing"])

        rows.append({
            "feature": col,
            "n": len(tmp),
            "spearman_rho": sr,
            "spearman_p": sp,
            "pearson_r": pr,
            "pearson_p": pp,
        })

    corr_df = pd.DataFrame(rows).sort_values(
        "spearman_rho", key=lambda s: s.abs(), ascending=False
    )
    corr_df.to_csv(OUTPUT_DIR / "feature_correlations.csv", index=False)

    logger.info("Saved feature_correlations.csv")
    logger.info("\nTop correlations:\n%s", corr_df.head(10).to_string(index=False))
    return corr_df


# =========================
# PREPROCESS
# =========================
def preprocess(df, logger):
    categorical_features = ["country", "state", "city", "international"]
    numerical_features = [
        "market_cap", "employees", "assets", "revenue",
        "ebitda", "ebit", "income", "debt", "seq", "roe", "der", "year"
    ]

    logger.info("Preprocessing: MinMax scale numeric, label-encode categorical")
    data = df.copy()

    scaler = MinMaxScaler()
    data[numerical_features] = scaler.fit_transform(data[numerical_features])

    label_encoders = {}
    for col in categorical_features:
        data[col] = data[col].astype(str).str.lower().fillna("not_available")
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        label_encoders[col] = le

    feature_cols = categorical_features + numerical_features
    X = data[feature_cols].copy()
    y = data["greenwashing"].copy()

    for col in numerical_features:
        X[col] = X[col].fillna(X[col].mean())

    logger.info("X shape: %s | y length: %d", X.shape, len(y))
    return X, y, feature_cols, categorical_features, numerical_features


# =========================
# TRAIN XGBOOST
# =========================
def train_xgb(X_train, X_test, y_train, y_test, logger):
    logger.info("Training XGBoost model")

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=1,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_lambda=1.0,
        gamma=0.0,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric=["rmse", "mae"],
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False,
    )

    logger.info("Training finished")
    return model


# =========================
# LOSSES
# =========================
def plot_losses(model, logger):
    logger.info("Plotting train/validation losses")

    results = model.evals_result()

    train_rmse = results["validation_0"]["rmse"]
    valid_rmse = results["validation_1"]["rmse"]
    train_mae = results["validation_0"]["mae"]
    valid_mae = results["validation_1"]["mae"]

    plt.figure(figsize=(10, 6))
    plt.plot(train_rmse, label="Train RMSE")
    plt.plot(valid_rmse, label="Validation RMSE")
    plt.xlabel("Boosting round")
    plt.ylabel("RMSE")
    plt.title("XGBoost RMSE across boosting rounds")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "xgb_rmse_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(train_mae, label="Train MAE")
    plt.plot(valid_mae, label="Validation MAE")
    plt.xlabel("Boosting round")
    plt.ylabel("MAE")
    plt.title("XGBoost MAE across boosting rounds")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "xgb_mae_curve.png", dpi=180)
    plt.close()


# =========================
# METRICS
# =========================
def compute_metrics(model, X_train, X_test, y_train, y_test, logger):
    logger.info("Computing train/test metrics")

    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    metrics = {
        "train": {
            "R2": float(r2_score(y_train, pred_train)),
            "MSE": float(mean_squared_error(y_train, pred_train)),
            "RMSE": float(mean_squared_error(y_train, pred_train) ** 0.5),
            "MAE": float(mean_absolute_error(y_train, pred_train)),
        },
        "test": {
            "R2": float(r2_score(y_test, pred_test)),
            "MSE": float(mean_squared_error(y_test, pred_test)),
            "RMSE": float(mean_squared_error(y_test, pred_test) ** 0.5),
            "MAE": float(mean_absolute_error(y_test, pred_test)),
        },
    }

    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Train metrics: %s", metrics["train"])
    logger.info("Test metrics: %s", metrics["test"])
    return metrics


# =========================
# SHAP
# =========================
def plot_shap(model, X_test, logger):
    logger.info("Computing SHAP values")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_summary_beeswarm.png", dpi=180, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_summary_bar.png", dpi=180, bbox_inches="tight")
    plt.close()

    logger.info("Saved SHAP summary plots")


# =========================
# PDP
# =========================
def plot_pdp(model, X_train, numerical_features, logger):
    logger.info("Plotting PDPs")

    importances = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    top_numeric = [f for f in importances.index if f in numerical_features][:4]

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    PartialDependenceDisplay.from_estimator(
        model,
        X_train,
        features=top_numeric,
        ax=ax,
        kind="average",
    )
    plt.suptitle("Partial dependence plots (top numeric features)", y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pdp_top_numeric_features.png", dpi=180, bbox_inches="tight")
    plt.close()

    logger.info("Saved PDP plot for features: %s", top_numeric)


# =========================
# MAIN
# =========================
def main():
    logger = setup_logger()
    logger.info("=== Starting cleaned-dataset XGBoost pipeline ===")

    merged = load_and_merge(logger)
    cleaned = remove_outliers(merged, logger)
    corr_df = compute_correlations(cleaned, logger)

    X, y, feature_cols, categorical_features, numerical_features = preprocess(cleaned, logger)

    logger.info("Train/test split")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    model = train_xgb(X_train, X_test, y_train, y_test, logger)
    plot_losses(model, logger)
    metrics = compute_metrics(model, X_train, X_test, y_train, y_test, logger)

    # Save feature importances
    importances = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importances.to_csv(OUTPUT_DIR / "xgb_feature_importances.csv", index=False)
    logger.info("\nTop feature importances:\n%s", importances.head(10).to_string(index=False))

    plot_shap(model, X_test, logger)
    plot_pdp(model, X_train, numerical_features, logger)

    logger.info("=== Pipeline complete ===")
    logger.info("Outputs saved to: %s", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()

