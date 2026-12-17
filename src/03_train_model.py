"""
Этап 3: Обучение модели (LightGBM) + evaluation.

Задача: бинарная классификация — пройдёт автомобиль MOT-тест
(passed = 1, если test_result в {P, PRS}; 0 — F).

Артефакты (в "object storage"):
  - model.lgbm               — обученная модель
  - model_metrics.json       — метрики и feature importance
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, log_loss, roc_auc_score,
)
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parent))

from utils import get_spark_session, load_config, resolve

CATEGORICAL = ["make", "model", "colour", "fuel_type",
               "test_type", "test_class_id", "postcode_area"]
NUMERIC = ["vehicle_age", "vehicle_age2", "first_use_year",
           "test_year", "engine_cc", "log_engine_cc",
           "mileage", "log_mileage", "engine_known", "mileage_known"]


def load_pandas(cfg) -> pd.DataFrame:
    """Читаем Parquet через Spark; при большом объёме берём рандомную выборку."""
    spark = get_spark_session(cfg)
    df = spark.read.parquet(str(resolve(cfg, "features")))
    limit = cfg["model"].get("sample_limit")
    n = df.count()
    if limit and n > limit:
        print(f"[TRAIN] dataset size {n} > sample_limit {limit} — random sample")
        df = df.sample(fraction=limit / n, seed=cfg["model"]["random_seed"])
    pdf = df.toPandas()
    spark.stop()
    return pdf


def prepare(pdf: pd.DataFrame):
    for c in CATEGORICAL:
        pdf[c] = pdf[c].fillna("unknown").astype("str")
    for c in ["engine_cc", "log_engine_cc", "mileage", "log_mileage"]:
        pdf[c] = pdf[c].fillna(0.0)
    pdf["first_use_year"] = pdf["first_use_year"].fillna(0)
    pdf["test_year"] = pdf["test_year"].fillna(0)

    X = pdf[CATEGORICAL + NUMERIC].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    y = pdf["passed"].astype(int)
    return X, y


def main() -> None:
    cfg = load_config()
    pdf = load_pandas(cfg)
    pdf = pdf.dropna(subset=["passed"])

    out_dir = resolve(cfg, "models")
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = cfg["model"]["random_seed"]
    X, y = prepare(pdf)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg["model"]["test_size"],
        random_state=seed, stratify=y,
    )
    print(f"[TRAIN] train: {X_tr.shape}, test: {X_te.shape}, "
          f"pass rate train: {y_tr.mean():.3f} / test: {y_te.mean():.3f}")

    params = dict(cfg["model"]["params"])
    t0 = time.time()
    model = LGBMClassifier(**params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_te, y_te)],
        eval_metric="auc",
    )
    train_time = time.time() - t0

    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    metrics = {
        "train_time_sec": round(train_time, 2),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "auc_roc": round(float(roc_auc_score(y_te, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "f1": round(float(f1_score(y_te, y_pred)), 4),
        "log_loss": round(float(log_loss(y_te, y_prob)), 4),
        "pass_rate_test": round(float(y_te.mean()), 4),
        "confusion_matrix": confusion_matrix(y_te, y_pred).tolist(),
        "classification_report": classification_report(
            y_te, y_pred, output_dict=True),
        "feature_importance": {
            k: int(v) for k, v in sorted(
                zip(model.feature_names_in_, model.feature_importances_),
                key=lambda x: -x[1])
        },
    }

    # гарантированно JSON-сериализуемые значения (numpy int/float)
    def _json_default(o):
        if hasattr(o, "item"):      # numpy scalar
            return o.item()
        if isinstance(o, (set, tuple)):
            return list(o)
        return str(o)

    model.booster_.save_model(str(out_dir / "model.lgbm"))
    with open(out_dir / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2, default=_json_default)

    print(f"[TRAIN] AUC: {metrics['auc_roc']}, ACC: {metrics['accuracy']}, "
          f"F1: {metrics['f1']}, time: {train_time:.1f}s")
    print("[TRAIN] top features:", list(metrics["feature_importance"])[:8])
    print(f"[TRAIN] artifacts -> {out_dir}")


if __name__ == "__main__":
    main()
