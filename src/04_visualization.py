"""
Этап 4: Визуализации и отчёт (графики -> object storage/reports).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parent))

from utils import get_spark_session, load_config, resolve

sns.set_style("whitegrid")

CATEGORICAL = ["make", "model", "colour", "fuel_type",
               "test_type", "test_class_id", "postcode_area"]
NUMERIC = ["vehicle_age", "vehicle_age2", "first_use_year",
           "test_year", "engine_cc", "log_engine_cc",
           "mileage", "log_mileage", "engine_known", "mileage_known"]


def main() -> None:
    cfg = load_config()
    reports = resolve(cfg, "reports")
    reports.mkdir(parents=True, exist_ok=True)

    spark = get_spark_session(cfg)
    df = spark.read.parquet(str(resolve(cfg, "features")))
    n = df.count()
    frac = min(1.0, 500_000 / n)
    pdf = (df.sample(fraction=frac, seed=42) if frac < 1 else df).toPandas()
    spark.stop()
    print(f"[PLOTS] sampled {len(pdf)} rows for plots")

    model_dir = resolve(cfg, "models")
    metrics = json.loads((model_dir / "model_metrics.json").read_text())

    # 1. Проходимость по регионам (postcode area) и маркам ------------------
    area = pdf.groupby("postcode_area").agg(
        n=("passed", "count"), pass_rate=("passed", "mean")) \
        .sort_values("n", ascending=False).head(20)
    make = pdf.groupby("make").agg(
        n=("passed", "count"), pass_rate=("passed", "mean")) \
        .sort_values("n", ascending=False).head(15)

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    area["pass_rate"].plot.bar(ax=axes[0], color="#4C72B0")
    axes[0].axhline(pdf["passed"].mean(), color="r", ls="--",
                    label=f"overall {pdf['passed'].mean():.2f}")
    axes[0].set_title("MOT pass rate by postcode area (top 20)")
    axes[0].tick_params(axis="x", rotation=45); axes[0].legend()
    make["pass_rate"].plot.bar(ax=axes[1], color="#55A868")
    axes[1].set_title("MOT pass rate by make (top 15)")
    axes[1].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(reports / "01_pass_rate_by_area_make.png", dpi=120)
    plt.close(fig)

    # 2. Распределения: возраст, пробег, объём двигателя, топливо -----------
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes[0][0].hist(pdf["vehicle_age"].dropna(), bins=40, color="#4C72B0")
    axes[0][0].set_title("Vehicle age distribution (years)")
    axes[0][1].hist(np.log1p(pdf["mileage"].dropna()), bins=60, color="#DD8452")
    axes[0][1].set_title("log(1 + mileage), miles")
    axes[1][0].hist(pdf["engine_cc"].dropna(), bins=60, color="#8172B3")
    axes[1][0].set_title("Engine capacity (cc)")
    fuel = pdf["fuel_type"].value_counts().head(10)
    fuel.plot.bar(ax=axes[1][1], color="#55A868")
    axes[1][1].set_title("Fuel type (top 10)")
    axes[1][1].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(reports / "02_distributions.png", dpi=120)
    plt.close(fig)

    # 3. Feature importance -------------------------------------------------
    fi = pd.Series(metrics["feature_importance"]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    fi.plot.barh(ax=ax, color="#4C72B0")
    ax.set_title("LightGBM feature importance")
    fig.tight_layout()
    fig.savefig(reports / "03_feature_importance.png", dpi=120)
    plt.close(fig)

    # 4. ROC-кривая на hold-out ---------------------------------------------
    import lightgbm as lgb
    from sklearn.metrics import roc_curve, roc_auc_score
    from sklearn.model_selection import train_test_split

    booster = lgb.Booster(model_file=str(model_dir / "model.lgbm"))

    X = pdf.dropna(subset=["passed"]).copy()
    for c in CATEGORICAL:
        X[c] = X[c].fillna("unknown").astype("str")
    for c in ["engine_cc", "log_engine_cc", "mileage", "log_mileage"]:
        X[c] = X[c].fillna(0.0)
    X["first_use_year"] = X["first_use_year"].fillna(0)
    X["test_year"] = X["test_year"].fillna(0)
    X["vehicle_age2"] = X["vehicle_age"] ** 2

    Xf = X[CATEGORICAL + NUMERIC].copy()
    for c in CATEGORICAL:
        Xf[c] = Xf[c].astype("category")
    yf = X["passed"].astype(int)
    _, Xte, _, yte = train_test_split(
        Xf, yf, test_size=0.2, random_state=42, stratify=yf)

    prob = booster.predict(Xte)
    fpr, tpr, _ = roc_curve(yte, prob)
    auc = roc_auc_score(yte, prob)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, label=f"LightGBM (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve (hold-out test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports / "04_roc_curve.png", dpi=120)
    plt.close(fig)

    print(f"[PLOTS] saved to {reports}")
    for f in sorted(reports.glob("*.png")):
        print("  -", f.name)


if __name__ == "__main__":
    main()
