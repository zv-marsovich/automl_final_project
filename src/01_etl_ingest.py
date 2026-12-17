"""
Этап 1: ETL — инжест сырых MOT-данных и запись в "object storage".

Источник: UK Vehicle Inspection (MOT) Dataset (Kaggle) —
миллионы записей о технических осмотрах автомобилей Великобритании.
Файл: data/mot_tests.csv, разделитель '|', колонки:
  test_id, vehicle_id, test_date, test_class_id, test_type,
  test_result (P / F / PRS), test_mileage (миль), postcode_area
  (почтовый район — регион), make, model, colour, fuel_type,
  cylinder_capacity (см3), first_use_date (первая регистрация)

Пайплайн:
  CSV (сырой источник)
    -> Spark: чтение с явной схемой, валидация, очистка
    -> смена формата: CSV -> Parquet (columnar)
    -> сжатие: Snappy
    -> партиционирование: по postcode_area (регион прохождения ТО)
    -> запись в локальное object storage (эмуляция S3-бакета)

Локальная машина = 1 узел вычислений (spark.master = local[*]).
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType, StringType, IntegerType,
    StructField, StructType,
)

from utils import get_spark_session, load_config, resolve


# ---------------------------------------------------------------------------
# 1. Определение схемы (schema on read)
# ---------------------------------------------------------------------------
def build_schema() -> StructType:
    """Явная схема датасета MOT. Определяем схему до загрузки."""
    return StructType(
        [
            StructField("test_id", StringType(), True),
            StructField("vehicle_id", StringType(), True),
            StructField("test_date", StringType(), True),        # YYYY-MM-DD
            StructField("test_class_id", StringType(), True),
            StructField("test_type", StringType(), True),
            StructField("test_result", StringType(), True),      # P / F / PRS
            StructField("test_mileage", StringType(), True),     # пробег, мили
            StructField("postcode_area", StringType(), True),    # почтовый район
            StructField("make", StringType(), True),             # марка
            StructField("model", StringType(), True),            # модель
            StructField("colour", StringType(), True),           # цвет
            StructField("fuel_type", StringType(), True),        # P/D/E/HY...
            StructField("cylinder_capacity", StringType(), True),  # см3
            StructField("first_use_date", StringType(), True),   # первая рег.
        ]
    )


# ---------------------------------------------------------------------------
# 2. Преобразования
# ---------------------------------------------------------------------------
def to_int(col: str) -> F.Column:
    return F.when(F.col(col).rlike(r"^\d+$"),
                  F.col(col).cast("int")).otherwise(None)


def to_float(col: str) -> F.Column:
    cleaned = F.regexp_replace(F.col(col), "[^0-9.]", "")
    return F.when(cleaned.rlike(r"^\d+(\.\d+)?$"),
                 cleaned.cast("double")).otherwise(None)


def transform(raw) -> "DataFrame":
    """Типизация, даты, производные признаки."""
    test_ts = F.to_timestamp(F.col("test_date"), "yyyy-MM-dd")
    first_use_ts = F.to_timestamp(F.col("first_use_date"), "yyyy-MM-dd")
    return raw \
        .withColumn("test_ts", test_ts) \
        .withColumn("test_year", F.year(test_ts)) \
        .withColumn("first_use_year", F.year(first_use_ts)) \
        .withColumn("mileage", to_int("test_mileage")) \
        .withColumn("engine_cc", to_int("cylinder_capacity")) \
        .withColumn(
            "vehicle_age",
            F.when(F.col("test_year").isNotNull()
                   & F.col("first_use_year").isNotNull(),
                   F.col("test_year") - F.col("first_use_year"))
    )


# ---------------------------------------------------------------------------
# 3. Main
# ---------------------------------------------------------------------------
def main() -> None:
    cfg = load_config()
    spark = get_spark_session(cfg)

    raw_path = resolve(cfg, "raw_csv")
    out_path = resolve(cfg, "parquet")
    if not raw_path.exists():
        raise SystemExit(f"Сырой файл не найден: {raw_path}")

    schema = build_schema()
    pass_labels = cfg["data_quality"]["pass_labels"]
    fail_labels = cfg["data_quality"]["fail_labels"]
    lo, hi = cfg["data_quality"]["vehicle_age_range"]

    # --- Extract (pipe-разделитель, header) ---------------------------------
    raw = spark.read.option("header", "true") \
        .option("sep", "|") \
        .option("inferSchema", "false") \
        .schema(schema) \
        .csv(str(raw_path))

    n_raw = raw.count()

    # --- Transform ----------------------------------------------------------
    df = transform(raw)

    # бинарная метка: pass (P, PRS) vs fail (F)
    df = df.withColumn(
        "passed",
        F.when(F.col("test_result").isin(pass_labels), 1)
         .when(F.col("test_result").isin(fail_labels), 0)
         .otherwise(None)
    )

    # валидация и очистка
    df = df.filter(
        (F.col("passed").isNotNull())
        & (F.col("vehicle_age").isNotNull())
        & (F.col("vehicle_age") >= lo)
        & (F.col("vehicle_age") <= hi)
        & (F.col("make").isNotNull())
        & (F.trim(F.col("make")) != "")
        & (F.col("postcode_area").isNotNull())
    ).dropDuplicates(["test_id"])  # дедупликация по ID теста

    # финальный набор колонок
    cols = ["test_id", "vehicle_id", "test_date", "test_year",
            "first_use_year", "vehicle_age", "test_type",
            "test_class_id", "make", "model", "colour", "fuel_type",
            "engine_cc", "mileage", "postcode_area",
            "test_result", "passed"]
    df = df.select(*cols).persist()  # кеширование: будет переиспользован

    n_clean = df.count()
    print(f"[ETL] raw rows: {n_raw}, clean rows: {n_clean}, "
          f"dropped: {n_raw - n_clean}")
    print("[ETL] test result values:")
    df.groupBy("test_result").count().orderBy(F.desc("count")).show()
    print("[ETL] pass rate by postcode area (top 15):")
    df.groupBy("postcode_area") \
      .agg(F.count("*").alias("n"),
           F.mean("passed").alias("pass_rate")) \
      .orderBy(F.desc("n")).show(15)
    print("[ETL] pass rate by make (top 15):")
    df.groupBy("make") \
      .agg(F.count("*").alias("n"),
           F.mean("passed").alias("pass_rate")) \
      .orderBy(F.desc("n")).show(15)

    # --- Load: Parquet + Snappy + partitioning ------------------------------
    if out_path.exists():
        import shutil
        shutil.rmtree(out_path)

    df.write \
        .partitionBy(cfg["storage"]["partition_by"]) \
        .mode("overwrite") \
        .option("compression", cfg["storage"]["compression"]) \
        .parquet(str(out_path))

    df.unpersist()

    # проверка чтения обратно (partition pruning)
    check = spark.read.parquet(str(out_path))
    print(f"[ETL] written OK, rows back: {check.count()}")

    spark.stop()
    print("[ETL] done.")


if __name__ == "__main__":
    main()
