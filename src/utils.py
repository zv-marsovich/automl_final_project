"""Вспомогательные функции: конфиг и Spark-сессия."""
import os
from pathlib import Path

import yaml
from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str = None) -> dict:
    """Загружает YAML-конфигуцию проекта."""
    cfg_path = Path(path) if path else ROOT / "config" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_spark_session(cfg: dict) -> SparkSession:
    """
    Создаёт Spark-сессию.
    Для локального запуска используется один узел вычислений (local[*]).
    """
    sc_cfg = cfg.get("spark", {})
    builder = (
        SparkSession.builder
        .appName(sc_cfg.get("app_name", "automl_final_project"))
        .master(sc_cfg.get("master", "local[*]"))
    )
    for k, v in sc_cfg.get("config", {}).items():
        builder = builder.config(k, v)
    return builder.getOrCreate()


def resolve(cfg: dict, key: str) -> Path:
    """Возвращает абсолютный путь по ключу paths из конфига."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p
