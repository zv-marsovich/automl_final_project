"""
Утилита: поднимает Spark-сессию и держит её N минут, чтобы открыть
Spark UI (http://localhost:4040) и сделать скриншоты.

Spark UI в local-режиме живёт только пока работает сессия:
при каждом этапе пайплайна он открывается и закрывается вместе с
spark.stop(). Эта утилита держит сессию отдельно, чтобы спокойно
навести браузер и сфотографировать Jobs / SQL / Storage / DAG.

Использование:
    python scripts/spark_ui.py            # держать сессию 10 минут
    python scripts/spark_ui.py 20         # держать 20 минут

Что фоткать в UI:
    - вкладка "SQL"     -> любой query -> "DAG Visualization"  (DAG!)
    - вкладка "Jobs"    -> любой job  -> "DAG Visualization"
    - вкладка "Storage" -> кэшированные датафреймы (persist)
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from utils import ROOT, get_spark_session, load_config, resolve


def main() -> None:
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    cfg = load_config()
    spark = get_spark_session(cfg)

    print(f"\nSpark UI:  http://localhost:4040")
    print(f"Сессия будет жить {minutes:.0f} минут — открывайте браузер "
          "и делайте скриншоты (SQL -> DAG Visualization).\n")

    # лёгкий запрос, чтобы в UI было что показать
    try:
        feat = spark.read.parquet(str(resolve(cfg, "features")))
        feat.printSchema()
        n = feat.count()
        print(f"[UI] features dataset: {n} rows — запрос виден во вкладке SQL")
    except Exception as e:
        print(f"[UI] features не найдены ({e}) — UI всё равно доступен")

    try:
        time.sleep(minutes * 60)
    except KeyboardInterrupt:
        pass
    finally:
        spark.stop()
        print("[UI] сессия остановлена")


if __name__ == "__main__":
    main()
