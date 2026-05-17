# День 40: Auto Loader — incremental ingestion + checkpointing + schema evolution

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 39, Unity Catalog):** 3-level namespace UC — приклад з нашого проєкту? Що дає auto-lineage для PhD reproducibility?
2. **З 2 днів тому (Day 38, Delta Lake):** що таке schema evolution у Delta? Як `mergeSchema=true` рятує pipeline?
3. **З 3 днів тому (Day 37, Medallion):** які таблиці у Bronze schema? Який принцип Bronze (mutable/immutable, append/replace)?

<details>
<summary>Відповіді</summary>
1. `phd_imdb.silver.labeled_pool`. Auto-lineage даєвт column-level "звідки прийшла кожна цифра у Gold" через `system.access.column_lineage` — захист від reviewer-critique "де докази".
2. Schema evolution = автоматичне додавання нових колонок у Delta-таблицю без поломки pipeline. `mergeSchema=true` дає write з новим полем → Delta додає колонку, старі рядки `NULL`.
3. Bronze tables: `raw_reviews`, `raw_movies`, `raw_ratings`, `quarantine`. Принцип: raw, immutable, append-only (жодних трансформацій, жодних видалень).
</details>

> 🎯 **TL;DR:** Auto Loader — це Spark streaming source `cloudFiles`, що **інкрементально** підбирає **нові** файли з cloud storage (S3/ADLS/GCS/DBFS), використовуючи **checkpointing** (зберігає, які файли вже оброблені) і **schema inference + evolution**. Для AL це означає: Bronze автоматично росте, якщо з'явились нові IMDb-рецензії — `unlabeled_pool` тоді може теж рости між AL-ітераціями **без перебудови pipeline**. Idempotent на retry; cloud-native через file notification events (S3 SNS, ADLS Event Grid).

## ✨ Aha-moment
Auto Loader checkpointing зберігає, **які файли вже оброблені** — як **git-style versioning для file ingestion**. Якщо у `/dbfs/raw/imdb/reviews/` з'явився новий файл `part-00099.parquet` **після** твого попереднього AL run-у, його буде підхоплено в наступну ітерацію автоматично — без ризику "обробити двічі" (idempotency) і без необхідності `ls + diff` вручну. **Це робить AL pipeline "self-updating"**: дані можуть з'являтися повільно, AL з ними працює incrementally, без батч-перебудов.

## 🧒 Пояснення «як для 10-річного»

Уяви: ти **листоноша**, що щоранку розносить пошту в один будинок. У підвалі — **мішок з листами** від різних відправників. Кожного ранку:

**Простий підхід:** виливаєш мішок цілком, сортуєш всі листи (старі і нові), розносиш. Завтра — той самий мішок, ті самі листи + кілька нових. Ти **знову обробляєш всі** — марна робота.

**Auto Loader підхід:** у тебе є **записничок** (checkpoint). У ньому: "вчора я обробив листи 001-500". Сьогодні дивишся в мішок: листи 001-520. Записничок каже: 001-500 вже зроблено → обробляєш **тільки 501-520**. Записничок оновлюєш: "обробив 001-520". Завтра ще новіші листи додаються — підхоплюєш тільки нові.

**Schema evolution:** якщо у новому листі **новий тип адресанта** (зворотня адреса з QR-кодом замість тексту), Auto Loader каже: "ок, я бачу нове поле — додаю його в свій реєстр, старі листи отримують `NULL` у цьому полі". **Pipeline не падає**.

**Idempotency:** якщо тебе перервали посеред розноски і ти запустився знову — записничок каже, що вже зроблено, перепустиш повторну обробку.

**Для AL:** мішок = `unlabeled_pool`. Нові листи = нові рецензії IMDb. AL читає актуальний пул на кожній ітерації; нові рецензії з'являються — AL автоматично їх включає у наступний query batch.

> 💡 **Аналогія:** Auto Loader = листоноша з записничком (checkpoint), що ніколи не обробляє один лист двічі і не падає на новому форматі конверту.

## 📚 Розгортаємо тему

### Чому це важливо
Без Auto Loader Bronze layer **статичний**: ти один раз завантажив датасет, далі — manual re-ingestion при кожному оновленні. У production-grade pipeline це **не масштабується**:
- Якщо датасет розширюється (нові рецензії з'являються щодня) — manual ingestion створює помилки (двічі додати, пропустити файл).
- Streaming inference вимагає live data flow — Auto Loader це забезпечує.
- Reproducibility страждає, якщо ingestion — ручний процес з людським фактором.

Auto Loader — **Databricks-native incremental ingestion**, заміна старим `sc.textFile()` або periodic batch scripts. Працює як **structured streaming source**.

### Як працює Auto Loader

```python
df = (
  spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "json")
    .option("cloudFiles.schemaLocation", "/dbfs/checkpoints/bronze_reviews/schema/")
    .option("cloudFiles.schemaEvolutionMode", "addNewColumns")
    .load("/dbfs/raw/imdb/reviews/")
)
```

**5 рядків** — і ти маєш streaming source, що **інкрементально** підбирає нові файли.

Запис у Bronze Delta:

```python
(df.writeStream
  .format("delta")
  .option("checkpointLocation", "/dbfs/checkpoints/bronze_reviews/write/")
  .option("mergeSchema", "true")
  .trigger(availableNow=True)   # обробити доступні файли і зупинитися
  .toTable("phd_imdb.bronze.raw_reviews"))
```

**Тригери:**
- `trigger(availableNow=True)` — обробити всі готові файли, зупинитися (для batch run-ів).
- `trigger(processingTime="10 minutes")` — кожні 10 хв (для continuous streaming).
- `trigger(once=True)` — deprecated, замінено на `availableNow`.

### Два механізми detection нових файлів

**1. Directory listing (default):**
- Періодично `ls` у source directory.
- Простий, працює всюди (DBFS, S3, ADLS).
- **Дорого** на дуже великих директоріях (>10K файлів).

**2. File notification (cloud events):**
- AWS S3: SNS topic + SQS queue.
- Azure ADLS: Event Grid + Queue Storage.
- GCS: Pub/Sub.
- **Scale до мільйонів файлів** без `ls`.
- Потребує IAM permissions setup.

**Для PhD на ~500K файлів:** directory listing OK. Для enterprise-scale (мільйони рядків стримінгуються щодня) — file notification.

### Checkpointing — як працює

У `cloudFiles.schemaLocation` (або `checkpointLocation` для write):

```
/dbfs/checkpoints/bronze_reviews/
├── schema/
│   ├── _schemas/
│   │   ├── 0/                ← initial schema version
│   │   └── 1/                ← evolved schema (added column)
│   └── _commits/
│       ├── 0
│       └── 1
└── write/
    ├── commits/
    │   ├── 0                 ← write batch 0 metadata
    │   └── 1
    ├── offsets/
    │   ├── 0
    │   └── 1
    └── sources/
        └── 0/                ← оброблені файли
            └── ...
```

**Кожен файл, що оброблено**, записаний у checkpoint. Якщо retry — Auto Loader читає checkpoint і **пропускає** вже-оброблені файли. **Idempotency by design**.

**КРИТИЧНО:** якщо ти видалиш checkpoint директорію — Auto Loader втратить пам'ять і **обробить всі файли заново**. Це може створити duplicates у Bronze (якщо `WHEN MATCHED` не налаштовано). Для PhD: **ніколи не видаляй checkpoint під час експерименту**.

### Schema inference і evolution

**Schema inference:** Auto Loader читає кілька перших файлів (sample) і infersує schema. Зберігає у `_schemas/0/`.

**Schema evolution modes** (`cloudFiles.schemaEvolutionMode`):

| Mode | Поведінка |
|---|---|
| `addNewColumns` (default) | Нові поля додаються; pipeline restart triggered. |
| `failOnNewColumns` | Падає, якщо новий файл має нове поле (для strict schema). |
| `rescue` | Нові поля йдуть у спеціальну колонку `_rescued_data` (JSON). |
| `none` | Schema повністю fixed; нові поля ігноруються. |

**Для PhD Bronze:** `addNewColumns` — гнучко. Якщо у новому датасеті з'явилось `language` поле — Bronze автоматично додає колонку, старі рядки = `NULL`.

**Rescued data column** — `_rescued_data`:
- Якщо рядок має поле, що не вписується у schema, воно йде у `_rescued_data` як JSON.
- Не втрачаєш дані, не падаєш.
- Auto Loader best practice — завжди мати `_rescued_data` для audit.

### Підтримувані формати

| Формат | Use case |
|---|---|
| `json` | Найгнучкіший; semi-structured data |
| `csv` | Tabular; потребує `header`, `inferSchema` options |
| `parquet` | Columnar; швидкий read |
| `avro` | Schema-with-data; rare для IMDb |
| `orc` | Подібно до parquet |
| `binaryFile` | Зображення, PDF, ... |
| `text` | Plain text, line-by-line |

**Для нашого проєкту:** Stanford IMDb (txt-файли по 1 рецензії), Kaggle (csv або json) — обидва підтримуються.

### Idempotent on retry — як це працює

**Scenario:** під час write Spark-кластер падає (OOM, network issue).

**Без idempotency:** restart може записати ті ж рядки повторно → duplicates.

**Auto Loader idempotency:**
1. Checkpoint містить offsets (які файли скільки прочитано) і commits (які batch-і записані).
2. Restart: Auto Loader читає last successful commit, перепусткає вже-записаний batch.
3. Продовжує з наступного offset.
4. Якщо batch був in-flight, але не закомічений — пере-обробляє цей batch.

**Delta side (MERGE INTO):** атомарність гарантує, що "пере-обробка" не створить duplicates (через `ON review_id WHEN NOT MATCHED`).

### Quarantine pattern

З `databricks-final/02_architecture.md`:

> "Quarantine table — рядки, що не відповідають schema, не блокують pipeline; вони йдуть в окрему таблицю `bronze.quarantine`"

Реалізація:

```python
@dlt.expect_or_drop("valid_rating", "rating BETWEEN 1 AND 10")
@dlt.expect_or_drop("valid_text", "review_text IS NOT NULL")
def bronze_raw_reviews():
    return (
        spark.readStream
          .format("cloudFiles")
          .option("cloudFiles.format", "json")
          .load("/dbfs/raw/imdb/reviews/")
    )
```

Або через явне split:

```python
df = read_via_auto_loader(...)
clean_df = df.filter("rating BETWEEN 1 AND 10 AND review_text IS NOT NULL")
quarantine_df = df.filter("NOT (rating BETWEEN 1 AND 10) OR review_text IS NULL")

clean_df.writeStream...toTable("phd_imdb.bronze.raw_reviews")
quarantine_df.writeStream...toTable("phd_imdb.bronze.quarantine")
```

### Auto Loader і AL — як взаємодіють

**Сценарій:** новий файл `part-00099.parquet` з 1000 нових рецензій з'являється у `/dbfs/raw/imdb/reviews/`.

**Pipeline reactions:**
1. Auto Loader job (scheduled или on-demand) бачить новий файл через checkpoint.
2. Записує нові рядки у `phd_imdb.bronze.raw_reviews`.
3. Silver pipeline (cleanup + embeddings) детектує нові рядки у Bronze через CDC або `MERGE INTO`.
4. `silver.cleaned_reviews` отримує нові очищені рядки.
5. **AL pipeline на наступній ітерації:** `silver.unlabeled_pool` includes нові рецензії (через `MERGE INTO ... WHEN NOT MATCHED INSERT`).
6. BADGE рахує gradient embeddings для всіх unlabeled — нові тут же беруть участь у `query()`.

**Питання:** "Чи trigger перетренування?" — **Ні автоматично**. AL ітерації запускаються по batch-у (наприклад, після 20 нових лейблів) — нові unlabeled з'являться у наступному `query()`, але саме `train()` тригериться іншим scheduler-ом (Databricks Workflows, Day 7 у `databricks-final`).

### Pitfalls Auto Loader

- **Видалення checkpoint директорії = re-process всіх файлів.** Може створити duplicates. Backup checkpoint перед будь-якою cleanup.
- **Schema evolution `failOnNewColumns` на dev → падіння pipeline.** Для PhD prototype краще `addNewColumns` + monitor через `_rescued_data`.
- **`cloudFiles.maxFilesPerTrigger` default = 1000.** Якщо у тебе багато великих файлів — налаштовуй явно для memory management.
- **Не використовувати idempotent sink.** Якщо Bronze не Delta — duplicates неминучі при retry. Завжди sink → Delta.
- **Mixing `availableNow` і `processingTime` тригерами.** Спричиняє checkpoint conflict. Один тригер на pipeline.
- **Forget `mergeSchema=true` при write.** Schema evolution працює на read, але write треба явно дозволити.
- **File notification без IAM permissions.** AWS SNS/SQS вимагає policy on bucket → Auto Loader падає при setup.

## 🔑 Ключові факти
- 📌 **Auto Loader = Spark structured streaming source `cloudFiles`** для incremental file ingestion.
- 📌 **Detection mode:** directory listing (default) або file notification (cloud events).
- 📌 **Checkpointing** зберігає оброблені файли у `cloudFiles.schemaLocation` + `checkpointLocation`.
- 📌 **Idempotent on retry:** restart пропускає вже-оброблені файли через checkpoint.
- 📌 **Schema inference:** sample кілька перших файлів → infersує structure.
- 📌 **Schema evolution modes:** `addNewColumns` (default), `failOnNewColumns`, `rescue`, `none`.
- 📌 **Підтримує формати:** JSON, CSV, Parquet, Avro, ORC, binary, text.
- 📌 **Тригери:** `availableNow=True` (batch), `processingTime="..."` (continuous).
- 📌 **`_rescued_data` колонка** — для рядків з неочікуваними полями (audit без втрат).
- 📌 **Quarantine pattern** — інvalid рядки → `bronze.quarantine`, не блокують pipeline.

## 💻 Покажи в коді

**Файл-першоджерело:** `databricks-final/01_data-acquisition.md` (рядки 200-216) + `02_architecture.md` (рядок 60: "Auto Loader — відстежує нові файли в S3/DBFS автоматично").

**Канонічний Auto Loader read** (~5 рядків):

```python
df = (
  spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "json")
    .option("cloudFiles.schemaLocation", "/dbfs/checkpoints/bronze_reviews/schema/")
    .option("cloudFiles.schemaEvolutionMode", "addNewColumns")
    .option("cloudFiles.includeExistingFiles", "true")  # перший run підхопить existing
    .load("/dbfs/raw/imdb/reviews/")
)
```

**Запис у Bronze Delta (UC):**

```python
(df
  .withColumn("_ingestion_timestamp", current_timestamp())
  .withColumn("_source_file", input_file_name())
  .withColumn("_batch_id", lit(uuid.uuid4().hex))
  .writeStream
    .format("delta")
    .option("checkpointLocation", "/dbfs/checkpoints/bronze_reviews/write/")
    .option("mergeSchema", "true")
    .trigger(availableNow=True)
    .toTable("phd_imdb.bronze.raw_reviews"))
```

**Quality expectations** (через Delta Live Tables):

```python
import dlt
from pyspark.sql.functions import expr

@dlt.table(
  name="phd_imdb.bronze.raw_reviews",
  comment="Raw IMDb reviews ingested via Auto Loader"
)
@dlt.expect_or_drop("valid_rating", "rating BETWEEN 1 AND 10")
@dlt.expect_or_drop("valid_text", "review_text IS NOT NULL AND length(review_text) >= 10")
def bronze_raw_reviews():
    return (
      spark.readStream
        .format("cloudFiles")
        .option("cloudFiles.format", "json")
        .option("cloudFiles.schemaLocation", "/dbfs/checkpoints/bronze_reviews/schema/")
        .load("/dbfs/raw/imdb/reviews/")
    )
```

**File notification setup (AWS S3):**

```python
df = (
  spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "json")
    .option("cloudFiles.useNotifications", "true")  # SNS/SQS
    .option("cloudFiles.region", "us-east-1")
    .option("cloudFiles.queueUrl", "https://sqs.us-east-1.amazonaws.com/123/imdb-q")
    .load("s3://my-bucket/imdb/reviews/")
)
```

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Поясни, чому `cloudFiles.schemaLocation` — обов'язковий параметр. Що відбудеться, якщо його не вказати?
2. **Завдання 2.** Тебе перервало посеред Auto Loader run-у. Запускаєш знову. Які файли будуть оброблені?
3. **Завдання 3.** У новому файлі `part-99.json` з'явилось поле `language`. Поведінка Auto Loader для трьох modes: `addNewColumns`, `failOnNewColumns`, `rescue`?
4. **Завдання 4.** Якщо Auto Loader job запускається раз на день, а нові IMDb-рецензії з'являються щогодини — як це впливає на твій AL run? Чи треба перезапускати AL?

<details>
<summary>Відповіді</summary>
1. `cloudFiles.schemaLocation` — це **persistent storage** для infersованого schema. Без нього: (а) schema infersується щоразу заново (slow); (б) schema evolution неможлива (нема персистентної версії); (в) у Databricks Runtime 9.1+ це **mandatory** для production use. Без нього — warning або error.
2. Тільки файли, що **не були закомічені** у попередній run. Checkpoint memory: `commits` директорія містить вже-записані batch-і; restart пропускає commit-нуті, продовжує з наступного offset. **Жодних duplicates** (якщо sink = Delta + ON review_id).
3. `addNewColumns`: pipeline restart triggered; нова колонка `language` додана у Delta; старі рядки = `NULL`. `failOnNewColumns`: stream падає з error; ти явно вручну fix-аєш schema. `rescue`: значення йде у `_rescued_data` як JSON; основна schema не міняється.
4. AL не треба перезапускати. Auto Loader і AL — **decoupled**: Auto Loader пише у Bronze → Silver pipeline cleanup; AL на наступній ітерації читає актуальний `silver.unlabeled_pool` (через MERGE INTO Silver додає нові рядки). Якщо AL уже у середині train-step — нові unlabeled включаться у **наступний** query(); поточна ітерація не tournotrue.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному **data engineer-у** (~3 хв):
- Що таке Auto Loader і чому він кращий за `sc.textFile()`.
- Як працює checkpointing — основа idempotency.
- Що таке schema evolution і чому `addNewColumns` — default для PhD.
- Як Auto Loader взаємодіє з AL — нові файли = нові unlabeled.
- Чому `mergeSchema=true` обов'язковий при write.

Критерій успіху: пишеш 5-рядковий `spark.readStream.format("cloudFiles")...` з пам'яті, наводиш приклад idempotency scenario, і конкретно описуєш `_rescued_data` як audit mechanism.

## ❓ Самоперевірка
1. Які два механізми detection нових файлів у Auto Loader?
2. Що містить checkpoint директорія? Чому не можна її видаляти посеред run-у?
3. Перерахуй 4 schema evolution modes.
4. У чому різниця тригерів `availableNow=True` і `processingTime`?
5. Як новий файл у raw/ автоматично потрапляє в `unlabeled_pool` AL?

<details>
<summary>Відповіді</summary>
1. **Directory listing** (періодичний `ls`, default) і **file notification** (cloud events: S3 SNS/SQS, ADLS Event Grid, GCS Pub/Sub).
2. Checkpoint: `commits/` (які batch-і успішно записано), `offsets/` (які файли скільки прочитано), `sources/` (всі побачені файли), `_schemas/` (історія schema). **Видалення = pipeline втрачає пам'ять → re-process всіх файлів → duplicates у Bronze**.
3. `addNewColumns` (default — додає нові поля), `failOnNewColumns` (падає при evolution — strict), `rescue` (нові поля у `_rescued_data` JSON), `none` (повний schema lock).
4. `availableNow=True` — батч режим: обробити всі ready files, зупинитися. `processingTime="10 minutes"` — continuous: кожні 10 хв checkpoint + write нові файли. Перший — для batch jobs (Workflows), другий — для streaming live.
5. **Ланцюжок:** (1) новий файл → `bronze.raw_reviews` через Auto Loader; (2) Silver pipeline (CDC або scheduled) cleanup → `silver.cleaned_reviews`; (3) при підготовці AL ітерації `silver.unlabeled_pool` оновлюється через `MERGE INTO ... WHEN NOT MATCHED INSERT` з cleaned_reviews \ labeled_pool \ test_set; (4) BADGE.query() на наступній ітерації включає нові рядки.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке Auto Loader? | Databricks-native streaming source `cloudFiles` для incremental file ingestion. |
| 5-рядковий приклад? | `spark.readStream.format("cloudFiles").option("cloudFiles.format","json").option("cloudFiles.schemaLocation","...").load("/path")`. |
| 2 механізми detection? | Directory listing (default) + file notification (S3 SNS/SQS, ADLS Event Grid, GCS Pub/Sub). |
| Що містить checkpoint? | `commits/`, `offsets/`, `sources/`, `_schemas/` — все потрібне для resuming і idempotency. |
| Idempotency mechanism? | Checkpoint пропускає вже-оброблені файли при restart; Delta `MERGE INTO ON id` додатково гарантує no duplicates. |
| 4 schema evolution modes? | `addNewColumns`, `failOnNewColumns`, `rescue`, `none`. |
| Default schema evolution? | `addNewColumns`. |
| `_rescued_data` — навіщо? | Колонка JSON для значень з полями, що не вписуються у schema (audit без втрати). |
| Підтримувані формати? | JSON, CSV, Parquet, Avro, ORC, binaryFile, text. |
| Тригер для batch run? | `trigger(availableNow=True)`. |
| Тригер для continuous? | `trigger(processingTime="X minutes")`. |
| `mergeSchema=true` — навіщо? | Дозволити Delta write додавати нові колонки при schema evolution. |
| Що відбувається, якщо видалити checkpoint? | Auto Loader re-process всіх файлів → можливі duplicates. |
| Quality expectations — як? | `@dlt.expect_or_drop("rule", "condition")` у DLT або filter + 2 writes (clean / quarantine). |
| Файл-першоджерело? | `databricks-final/01_data-acquisition.md` + `02_architecture.md`. |

## 📖 Ключова література
- **Databricks (2024)** "Auto Loader Documentation" — `https://docs.databricks.com/en/ingestion/auto-loader/index.html`. Технічний reference.
- **Damji, J. et al. (2020)** "Learning Spark, 2nd Edition" — O'Reilly. Глава 8 (Structured Streaming), фундамент Auto Loader.
- **Databricks (2023)** "Delta Live Tables Documentation" — `https://docs.databricks.com/en/delta-live-tables/index.html`. DLT — managed Auto Loader pipelines з expectations.
- **Schema Registry pattern (Confluent, 2018)** — `https://docs.confluent.io/platform/current/schema-registry/index.html`. Концептуальний фон schema evolution.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Як Auto Loader реагує на новий файл під час AL run-у? Чи trigger перетренування моделі?"
   **Як відповідати:** "Auto Loader і AL — **decoupled processes**, обидва оперують над спільною Delta-табицею (`bronze.raw_reviews` → `silver.cleaned_reviews` → `silver.unlabeled_pool`). Конкретний flow: **(1)** Новий файл з'являється у `/dbfs/raw/imdb/reviews/`. **(2)** Scheduled Auto Loader job (Databricks Workflows) детектує його через checkpoint → records з'являються у `phd_imdb.bronze.raw_reviews`. **(3)** Silver pipeline (теж scheduled, в окремому Workflow) cleanup → `silver.cleaned_reviews`. **(4)** Перед наступною AL ітерацією окремий task `update_unlabeled_pool` робить `MERGE INTO silver.unlabeled_pool USING (cleaned_reviews \ labeled_pool \ test_set) WHEN NOT MATCHED INSERT`. **(5)** BADGE.query() на ітерації N+1 бачить новий рядок як кандидата і може його вибрати (якщо gradient embedding info-високий). **Перетренування** не тригериться автоматично новим файлом — це б ламало sequential AL invariant. Перетренування відбувається тільки після нового batch лейблів від oracle (стандартний AL loop), і новий рядок вступить у train set тільки якщо AL обере його у `query()`. У PhD-paper це **expected behaviour**: AL pool dynamicо росте, але train/test invariants залишаються."

2. **Питання комісії:** "Чому Auto Loader, а не `spark.read.parquet()` у batch script-і? Чи це не over-engineering для PhD?"
   **Як відповідати:** "`spark.read.parquet(...)` — це **stateless batch read**: щоразу читаємо ВСІ файли, без знання що вже оброблено. Для PhD з 50K Stanford-файлів це працює. Але: **(1) Idempotency** — якщо script-у перервали посеред write, retry створить duplicates. **(2) Scale** — Kaggle варіант — 500K файлів, кожен read дорогий; Auto Loader incrementally читає тільки нові ~1000 за batch. **(3) Schema evolution** — якщо датасет оновиться з новим полем, batch script падає; Auto Loader додає колонку автоматично. **(4) Reproducibility audit** — checkpoint показує точно, які файли оброблено на яку дату; reviewer може спростувати ваші числа без auto-tracking. **(5) Production-grade pipeline statement у paper'і**: "ingestion through Auto Loader with file notification triggers on cloud storage events" — це credibility-signal для reviewer-ів. **Над-engineering** — це коли додаєш фічі без потреби; у нашому випадку Auto Loader — **базовий ingestion pattern Databricks Lakehouse**, не optional component. На малому датасеті він не повільніший за `spark.read`, але дає 4 додаткові benefit-и."

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 37 (`37_medallion_architecture.md`) — Auto Loader живиh Bronze layer; Day 38 (`38_delta_lake.md`) — Auto Loader sink = Delta + idempotency через MERGE INTO; Day 39 (`39_unity_catalog.md`) — Auto Loader пише у UC tables через 3-level namespace.
- 🔜 **Розвивається у:** Day 41 (`41_project_uc_schema.md`) — конкретні Bronze tables і їхні Auto Loader configs; Day 42 (`42_review_stats_databricks.md`) — review Phase 5a.
- 🎓 **PhD-зв'язок:** Auto Loader — **слайд "Ingestion Architecture"** у Methods section. Defense-positioning: "incremental ingestion enables pipeline to scale beyond initial dataset size without re-engineering" — це credibility-signal vs naive batch scripts. **Reproducibility hook:** "Auto Loader checkpoint зберігає, що було оброблено — точно reproducible через `system.access.checkpoint_metadata`". Без Auto Loader Bronze — статичний, AL не може динамічно рости.
