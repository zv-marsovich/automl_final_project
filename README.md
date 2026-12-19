# Итоговый проект MLOps: пройдёт ли автомобиль UK MOT-тест

**Тема:** UK MOT Testing Data (Великобритания, Ministry of Transport).
**Задача:** бинарная классификация — `P`/`PRS` → **pass**, `F` → **fail**.
**Форма выполнения:** локальная машина (1 узел вычислений), код — GitHub.

## 1. Описание исследовательской/бизнес-задачи

Каждый автомобиль в Великобритании старше 3 лет обязан проходить ежегодное
техническое освидетельствование (MOT — Ministry of Transport test). Станции
ТО (MOT stations), страховые компании и автоклубы хотят заранее оценивать
**вероятность того, что конкретный автомобиль пройдёт тест**, чтобы:

- рекомендовать владельцу, какие узлы проверить/заменить до теста;
- прогнозировать загрузку и расход запчастей на станции;
- скорировать риск при страховании/аренде подержанных авто.

Формально: предсказать `passed = 1` (test_result ∈ {P, PRS — «прошёл»,
включая «прошёл после мелкого ремонта на месте»}) vs `passed = 0`
(F — «провалил») по метаданным автомобиля и места ТО:
марка, модель, возраст/год выпуска, пробег, тип топлива, объём двигателя,
цвет, регион (почтовый район) прохождения ТО, дата теста.

## 2. Данные

- **Источник:** UK Vehicle Inspection (MOT) Dataset — данные о технических
  осмотрах автомобилей Великобритании (публичный датасет Kaggle, основанный
  на данных Министерства транспорта UK).
- **Тип данных:** структурированные табличные записи о проведённых тестах;
  pipe-разделитель (`|`), **все 14 полей приходят строками** (без типов).
- **Объём:** **миллионы строк** × 14 полей.
- **Способ получения:** скачивание из открытого датасета → `data/mot_tests.csv`.
- **Ключевые признаки:**

| Колонка | Тип | Описание |
|---|---|---|
| test_id / vehicle_id | string | ID теста / ID автомобиля |
| test_date | date (ISO) | дата проведения теста |
| test_result | string | **исходная переменная**: P — прошёл, F — провалил, PRS — прошёл после мелкого ремонта на месте |
| test_mileage | int | пробег на момент теста, мили |
| postcode_area | string | почтовый район — **регион** прохождения ТО |
| make / model | string | марка и модель |
| colour | string | цвет |
| fuel_type | string | тип топлива (P — бензин, D — дизель, E — электричество, HY — гибрид…) |
| cylinder_capacity | int | объём двигателя, см³ |
| first_use_date | date (ISO) | дата первой регистрации (≈ год выпуска) |
| test_type / test_class_id | string | тип и класс теста |

- **Проблемы данных:** все поля приходят строками (числа и даты требуют
  типизации), пропуски в пробеге/объёме/датах, несколько значений
  test_result → сведение к бинарной метке, выбросы по возрасту авто,
  возможные дубликаты записей.

Все проблемы закрываются на стадии ETL (типизация, валидация,
дедупликация по `test_id`).

### Обоснование использования фреймворка больших данных (PySpark)

1. **Масштаб:** миллионы строк — pandas держит в памяти с трудом,
   а Spark обрабатывает данные распределённо, по колонкам, с ленивыми
   вычислениями; `local[4]` использует 4 ядра с управляемой памятью JVM.
2. **Единый ETL-пайплайн:** чтение, валидация, типизация, партиционирование
   — один DataFrame API; перенос на кластер = смена `spark.master`.
3. **Columnar + сжатие:** Parquet/Snappy-артефакт на порядок меньше CSV,
   чтение только нужных колонок; в исходнике все 14 полей — строки,
   типизация и сжатие дают существенную экономию памяти и диска.
4. **Data quality как стадия:** фильтрации/дедупликация — декларативные
   Column-выражения, воспроизводимые и расширяемые.

> Проект выполняется **на локальной машине, один узел вычислений**:
> `spark.master = local[4]` (4 параллельные задачи, JVM-дривер 8 ГБ),
> 8 shuffle-партиций (см. `config/config.yaml`).

## 3. Схема архитектуры обработки данных

Один узел (локальный): Spark Driver + Executor в одном процессе.
«Object storage» — локальная директория `data/object_storage/`
с S3-совместимым layout (Parquet-файлы по партициям postcode_area).

```mermaid
flowchart TD
  subgraph Source
    CSV["mot_tests.csv<br/>UK MOT, pipe-CSV, ~M rows"]
  end
  subgraph Node1["Spark node 1 (local[4], 8GB heap) — Driver + Executor"]
    ETL["ETL: явная схема,<br/>типы, даты, метка pass/fail"]
    FE["Feature Engineering:<br/>возраст, пробег, объём"]
    ML["LightGBM training + eval"]
    VIZ["Visualization"]
  end
  subgraph OBJ["Object Storage (локальная эмуляция S3)"]
    P1[("datasets/mot/<br/>Parquet+Snappy,<br/>partition by postcode_area")]
    P2[("datasets/mot_features/")]
    ART[("artifacts/models/<br/>model.lgbm, metrics.json")]
    RPT[("reports/*.png")]
  end
  CSV --> ETL --> P1 --> FE --> P2 --> ML --> ART
  ML --> VIZ --> RPT
```

Перенос на кластер: узел заменяется N executors, локальная директория —
реальным S3/GCS-бакетом; код не меняется.

## 4. Хранение данных

**Выбрано:** объектное хранилище, **Parquet + Snappy**, партиционирование
по `postcode_area` (почтовый район — регион), layout
`datasets/`, `artifacts/`, `reports/`.

1. **Почему object storage, а не БД:** ML-поток — batch-чтение целых
   колонок/партиций; Parquet даёт columnar-доступ, метаданные в footers
   и сжатие без накладных расходов OLTP-БД (ClickHouse был бы оправдан
   при интерактивных запросах, здесь их нет).
2. **Стратегия оптимизации:**
   - columnar Parquet — читаем только нужные колонки;
   - Snappy — быстрое сжатие, файлы в разы меньше CSV;
   - partitioning по postcode_area — partition pruning для региональных срезов;
   - типизация/дедупликация/фильтрация аномалий **до** записи —
     меньше байтов на диске.
3. **Схема ETL-пайплайна:**

```mermaid
flowchart TD
  A["CSV source (pipe-разделитель)"] -->|Extract| B["Spark DataFrame<br/>explicit schema, 14 str-полей"]
  B -->|Transform| C["типы int/float, даты ISO в годы,<br/>vehicle_age, метка pass/fail, дедупликация"]
  C -->|Load| D[("Parquet, Snappy,<br/>partition by postcode_area")]
  D --> E["FE: возраст в квадрате, log объёма,<br/>log пробега, fuel, регион"]
  E --> F[("Parquet features")]
  F --> G["LightGBM"]
  G --> H[("model.lgbm + metrics.json")]
```

## 5. Обработка данных (стратегия big data)

| Элемент | Реализация |
|---|---|
| 1. Изменение типа файлов | CSV → **Parquet** (columnar, self-describing) |
| 2. Определение схемы | явный `StructType` (14 полей), schema-on-read в `01_etl_ingest.py`; после ETL — типизированная матрица признаков |
| 3. Сжатие | **Snappy** (`option("compression", "snappy")`) |
| 4. Партиционирование | `write.partitionBy("postcode_area")` — подкаталог на почтовый район |
| 5. Кеширование | `persist()` очищенного датафрейма до повторных count/groupBy/write; при обучении — рандомная выборка `df.sample(fraction=…)` до выгрузки в pandas |
| 6. DAG | ниже; интерактивно — Spark UI на `http://localhost:4040` |

**DAG стадий ETL+FE:**

```mermaid
flowchart TD
  S["read.csv pipe-разделитель + явная схема 14 str-полей"] --> P1["типизация mileage, engine_cc<br/>int или null"]
  P1 --> P2["даты: test_year, first_use_year,<br/>vehicle_age = test_year минус first_use_year"]
  P2 --> LBL["passed: 1 если P/PRS, 0 если F, иначе отброс"]
  LBL --> F1["валидация: возраст 0-40,<br/>make/postcode_area не пустые,<br/>dropDuplicates test_id"]
  F1 --> SEL["select 17 cols"] --> CACHE[("persist")]
  CACHE --> W1[("write Parquet: snappy,<br/>partitionBy postcode_area")]
  CACHE --> FE["FE: vehicle_age2, log_engine_cc,<br/>log_mileage, engine/mileage_known"]
  FE --> W2[("write Parquet features")]
```

## 6. Модель

**Алгоритм:** LightGBM — бинарная классификация, метрика AUC.
Причины: быстрые на табличных данных, умеют с категориальными признаками
без one-hot, устойчивы к пропускам, дают feature importance.

**Пайплайн анализа:** `run_all.py` запускает 4 автоматизированных этапа
(ETL → FE → Train → Plots); все параметры — `config/config.yaml`;
Spark-сессия создаётся в `src/utils.py` (appName, master, Kryo-сериализатор,
shuffle.partitions). При объёме данных выше `model.sample_limit`
(по умолчанию 1M строк) для выгрузки в pandas берётся рандомная выборка.

**Архитектура:** ensemble из 300 деревьев; `learning_rate=0.05`,
`num_leaves=63`, `subsample=0.8` (freq=1), `colsample_bytree=0.8`,
`min_child_samples=100`. Категориальные признаки: make, model, colour,
fuel_type, test_type, test_class_id, postcode_area. Числовые: age,
age², first_use_year, test_year, engine_cc, log(engine_cc), mileage,
log(mileage), engine_known, mileage_known.

**Стратегия выборки и разделения (42 млн строк):**
1. ETL/FE — по **всем 41 912 303 строкам** (эта стадия и есть big data,
   Spark без выгрузки в память Python);
2. обучение — на **рандомной выборке 1M строк** (`model.sample_limit`):
   качеству градиентного бустинга сверх 0.5–1M строк почти не растёт,
   а память и время растут линейно;
3. сплит 80/20 стратифицированный внутри выборки: тестовые 199 727
   строк модель при обучении не видела (использовались только как
   eval_set для AUC, early stopping отключён — утечки нет);
4. визуализации — выборка ≤ 500K строк.

**Результаты обучения (фактические)** — в
`data/object_storage/artifacts/models/model_metrics.json`:

| Метрика | Значение |
|---|---|
| AUC-ROC | **0.7614** |
| Accuracy | 0.8123 (базовая «всегда pass» — 0.8115) |
| F1 (класс pass) | 0.8949 (recall 0.985) |
| F1 (класс fail) | 0.1207 при пороге 0.5 (recall 0.068, precision 0.516) |
| LogLoss | 0.4114 |
| Время обучения | **5.6 с** (выборка 1M, 300 деревьев) |

Feature importance (gain): **model** (7391) > **postcode_area** (6439) >
make (1189) > mileage (1173) > vehicle_age (645) > colour (559) >
engine_cc (484).

**Интерпретация:** AUC 0.76 — модель реально ранжирует машины по
вероятности провала (0.5 — случайность). При стандартном пороге 0.5
модель смещена в сторону большинства (recall fail-класса лишь 0.07) —
ожидаемо при соотношении классов 81/19. Для бизнеса порог
вероятности подбирается под задачу (например, 0.1–0.2 — «отметить
авто, которые, скорее всего, провалят», — при этом precision
fail-класса ≈ 0.52 вдвое выше случайного). Развитие: выбор порога по
PR-кривой, `scale_pos_weight`, временной сплит (обучение на тестах
до года X, тест — после) для проверки дрейфа.

## 7. Структура проекта

```
automl_final_project/
├── README.md                    # данный отчёт
├── run_all.py                   # запуск полного пайплайна
├── requirements.txt
├── config/config.yaml           # все настройки проекта
├── data/
│   ├── mot_tests.csv            # сырые данные (UK MOT, pipe-CSV, git-ignored)
│   └── object_storage/          # локальная эмуляция object storage (git-ignored)
│       ├── datasets/mot/                # Parquet, Snappy, partition by postcode_area
│       ├── datasets/mot_features/
│       ├── artifacts/models/            # model.lgbm, model_metrics.json
│       └── reports/                     # *.png
├── src/
│   ├── utils.py                 # конфиг, Spark-сессия
│   ├── 01_etl_ingest.py
│   ├── 02_feature_engineering.py
│   ├── 03_train_model.py
│   └── 04_visualization.py
├── report/ОТЧЕТ.md              # развёрнутый отчёт (→ Word, PDF из DOCX при необходимости)
└── presentation/slides.md       # презентация 5–7 слайдов
```

## 8. Как воспроизвести

```bash
# данные: data/mot_tests.csv (UK Vehicle Inspection (MOT) Dataset)
git clone <repo> && cd automl_final_project
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
```

Результаты: `data/object_storage/artifacts/models/` (модель + метрики)
и `data/object_storage/reports/` (визуализации). DAG — Spark UI
`http://localhost:4040`.

**Отчёт Word** генерируется автоматически последним шагом
(`scripts/make_report.py`) через **pypandoc** (обёртка над pandoc, ставится
через pip: `pip install pypandoc-binary` — бинарник pandoc уже входит в
wheel): создаётся `report/ОТЧЕТ.docx`. PDF при необходимости делается из
DOCX: `libreoffice --headless --convert-to pdf report/ОТЧЕТ.docx`
(или «Сохранить как PDF» в Word). Если ни pypandoc, ни системный pandoc
не установлены — шаг пропускается без ошибки. mermaid-схемы в DOCX/PDF не рендерятся —
вставь их скриншоты (из GitHub/VS Code или mermaid.live) в готовые
документы.

Ссылка на яндекс диск https://disk.yandex.ru/d/5wCBZE-vRuKj1Q , там лежат отчет, графики и презентация

## 9. Затраты и ресурсы

Проект выполнялся **локально, без облачных ресурсов**: кластеры, ВМ и
облачные сервисы не создавались — затраты 0. Spark-сессия останавливается
явно после каждого этапа (`spark.stop()`), артефакты — только в каталоге
проекта.
