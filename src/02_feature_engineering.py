"""
Этап 2: Feature engineering — формирование табличного датасета для модели.

Вход:  Parquet (partition by postcode_area) из object storage
Выход: Parquet-датасет признаков для бинарной классификации
       (passed = 1, если test_result в {P, PRS}; 0 — F)

Признаки:
  - make / model / colour / fuel_type (категориальные)
  - vehicle_age (возраст = год теста - год первой регистрации)
  - test_year, first_use_year
  - engine_cc (объём двигателя), log_engine_cc
  - mileage (пробег), log_mileage
  - postcode_area (почтовый район — регион)
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from pyspark.sql import functions as F

from utils import get_spark_session, load_config, resolve


def build_features(df) -> "DataFrame":
    return df \
        .withColumn("vehicle_age2",
                    F.col("vehicle_age") * F.col("vehicle_age")) \
        .withColumn("log_engine_cc",
                    F.log1p(F.coalesce(F.col("engine_cc"), F.lit(0.0)))) \
        .withColumn("engine_known",
                    F.col("engine_cc").isNotNull().cast("double")) \
        .withColumn("mileage_known",
                    F.col("mileage").isNotNull().cast("double")) \
        .withColumn("log_mileage",
                    F.log1p(F.coalesce(F.col("mileage"), F.lit(0.0))))


def main() -> None:
    cfg = load_config()
    spark = get_spark_session(cfg)

    src = resolve(cfg, "parquet")
    out = resolve(cfg, "features")

    df = spark.read.parquet(str(src))

    # кеширование: датафрейм читается несколько раз (count, статистика, write)
    df = build_features(df).persist()

    n = df.count()
    pass_rate = df.agg(F.mean("passed").alias("pr")).first()["pr"]
    print(f"[FE] total rows: {n}, pass rate: {pass_rate:.4f}")
    print("[FE] age distribution (top 15):")
    df.groupBy("vehicle_age").count() \
      .orderBy("vehicle_age").limit(15).show()
    print("[FE] fuel types:")
    df.groupBy("fuel_type").count().orderBy(F.desc("count")).show(15)

    if out.exists():
        import shutil
        shutil.rmtree(out)
    df.write \
        .partitionBy(cfg["storage"]["partition_by"]) \
        .mode("overwrite") \
        .option("compression", cfg["storage"]["compression"]) \
        .parquet(str(out))

    df.unpersist()
    spark.stop()
    print("[FE] done.")


if __name__ == "__main__":
    main()
