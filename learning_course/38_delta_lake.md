# День 38: Delta Lake — ACID + Time Travel як основа reproducibility

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 37, Medallion):** які 4 шари Medallion і де живе AL? Які silver-таблиці mutable?
2. **З тижня тому (Day 32, AULC):** як ти гарантуєш, що BADGE і Random звітують AULC на ОДНАКОВОМУ test set?
3. **З 5 тижнів тому (Day 13, AL loop):** які 4 кроки AL loop? Що відбувається з `L` і `U` між ітераціями?

<details>
<summary>Відповіді</summary>
1. Bronze → Silver → ML → Gold. AL живе у Silver-ML interface. Mutable Silver: `labeled_pool`, `unlabeled_pool`, `al_query_batch`, `al_iteration_log`.
2. `silver.test_set` зафіксовано стратифіковано одразу при створенні Silver і **не змінюється** протягом усього дослідження. Усі стратегії читають той самий test_set → fair comparison.
3. (1) train на `L`, (2) query batch `Q ⊂ U` за стратегією, (3) oracle labels `Q`, (4) `L ← L ∪ Q`, `U ← U \ Q`. Між ітераціями `L` росте, `U` зменшується; обидва — Delta-таблиці у нашому pipeline.
</details>

> 🎯 **TL;DR:** Delta Lake — це **ACID-транзакції поверх parquet**. Це не просто "кращий parquet": це гарантована atomicity (MERGE INTO не лишає таблицю у частково-оновленому стані), consistency (constraints не порушаться), isolation (concurrent reads не бачать "напівзаписи"), durability (transaction log у `_delta_log/`). **Time Travel** (`VERSION AS OF n` або `TIMESTAMP AS OF ts`) дозволяє читати будь-яку попередню версію — це **страховка PhD-reproducibility через 6 місяців після paper'у**.

## ✨ Aha-moment
**Time Travel scenario:** через 5 місяців після defense reviewer пише: "ваші AULC числа не відтворюються — я запустив код, але дані вже інші". Ти відкриваєш notebook і пишеш `spark.sql("SELECT * FROM silver.labeled_pool VERSION AS OF 14")` — отримуєш **точно той labeled set**, який BADGE мав на ітерації 14 з seed 42. Reviewer не може спростувати — у нього той самий датасет. **Без Time Travel "reproducibility через 6 місяців після paper'у" — фікція.**

## 🧒 Пояснення «як для 10-річного»

Уяви: ти ведеш **щоденник** у школі. Щоденник можна писати по-різному:

**Звичайний parquet:** ти пишеш на дошці крейдою. Хтось підходить і стирає. Ти знову пишеш. Через тиждень не пам'ятаєш, що було у понеділок. Якщо вчителька питає: "що ти писав на математиці 5 числа?" — ти знизуєш плечима.

**Delta Lake:** ти пишеш у **зошиті** з нумерованими сторінками. Кожен запис — нова сторінка з датою. Стара сторінка ніколи не видаляється (тільки через спеціальну команду VACUUM). Якщо хтось питає "що було 5 числа?" — гортаєш до сторінки з тією датою (`VERSION AS OF 5`).

**ACID транзакції — це правило класу:** "не починай нову сторінку, поки не дописав попередню". Якщо ти посеред речення тебе перервали — або речення дописано, або сторінку викинуто; **не залишається наполовину-написана сторінка**, яку прочитає однокласник.

**Чому це важливо для PhD?** Через 6 місяців ти захищаєш роботу. Reviewer 2 каже: "не вірю". Ти показуєш сторінку з датою захисту — там точно ті дані, з якими ти працював. Дискусія закінчена.

> 💡 **Аналогія:** Parquet = крейда на дошці; Delta Lake = нумерований зошит з історією. Time Travel = повернутися до будь-якої сторінки. ACID = правило "не залишай напівзаписів".

## 📚 Розгортаємо тему

### Чому це важливо
**Без Delta Lake твій Medallion-pipeline технічно неможливий для PhD-rigor**. Конкретні причини:

1. **Concurrent reads/writes:** під час AL-ітерації BADGE пише у `labeled_pool` (MERGE) одночасно з batch inference, що читає `cleaned_reviews`. Plain parquet → conflicts, partial reads, corrupt files.
2. **MERGE INTO без duplicates:** додаємо 20 нових лейблів. Plain parquet — потрібно read + dedup + write. Delta — одна атомарна операція `MERGE INTO ... WHEN NOT MATCHED INSERT`.
3. **Reproducibility через 6 місяців:** reviewer хоче той самий датасет, що був на ітерації 14. Plain parquet — overwritten, dataset втрачено. Delta — `VERSION AS OF 14`.
4. **Schema evolution:** новий файл має додаткове поле. Plain parquet — pipeline падає. Delta — Auto Loader додає поле автоматично (`mergeSchema=true`).

### ACID — що це означає для AL pipeline

| Властивість | Plain parquet | Delta Lake | Чому важливо для AL |
|---|---|---|---|
| **Atomicity** | Запис кількох файлів = не атомарний | Один transaction log entry = atomic | MERGE 20 лейблів — або всі, або жоден |
| **Consistency** | Constraints вручну | Built-in check constraints | `rating BETWEEN 1 AND 10` enforced |
| **Isolation** | Read бачить partial writes | Snapshot isolation | Inference читає consistent версію |
| **Durability** | Файли на S3/DBFS | + transaction log + checkpoints | Crash recovery з останньої версії |

### Transaction log `_delta_log/`

Кожна Delta-таблиця має директорію `_delta_log/` поряд з parquet-файлами:

```
silver/labeled_pool/
├── _delta_log/
│   ├── 00000000000000000000.json       ← версія 0 (initial)
│   ├── 00000000000000000001.json       ← версія 1 (+ 20 нових labels)
│   ├── 00000000000000000002.json       ← версія 2 (+ 20)
│   ├── ...
│   ├── 00000000000000000014.json       ← версія 14
│   └── 00000000000000000010.checkpoint.parquet  ← періодичний checkpoint
├── part-00000-{uuid}.snappy.parquet
├── part-00001-{uuid}.snappy.parquet
└── ...
```

Кожен `.json` — список **дій**:
- `add`: новий файл доданий
- `remove`: файл логічно видалений (фізично залишається до VACUUM)
- `metaData`: schema або partitioning change
- `commitInfo`: хто, коли, яка операція (MERGE/INSERT/UPDATE)

Це log — **єдине джерело істини**: parquet-файли можна додавати/видаляти, але правдивий стан таблиці — це лог.

### Time Travel — головна PhD-фіча

Два способи звернутися до старої версії:

**1. By version:**
```sql
SELECT * FROM silver.labeled_pool VERSION AS OF 14
```

**2. By timestamp:**
```sql
SELECT * FROM silver.labeled_pool TIMESTAMP AS OF '2026-05-15 10:30:00'
```

**Use cases для PhD:**

| Сценарій | Команда | Чому критично |
|---|---|---|
| Reviewer 2 каже "не відтворюється" | `VERSION AS OF 14` | Точний labeled set ітерації 14 |
| Bug у Silver knockдав AL run | `RESTORE TABLE ... TO VERSION 13` | Rollback без re-ingestion |
| Compare версії "до" і "після" фіксу | `DESCRIBE HISTORY silver.labeled_pool` | Аудит-трейл |
| Defense: "як виглядав unlabeled_pool на старті?" | `VERSION AS OF 0` | Initial state |

### VACUUM — і чому це небезпечно

VACUUM фізично видаляє файли, на які більше нема посилань у log. **За замовчуванням retention = 7 днів** — старші файли видаляються.

**КРИТИЧНО для PhD:**
```sql
-- НЕ запускати під час активного експерименту!
VACUUM silver.labeled_pool RETAIN 168 HOURS  -- 7 days default
```

Якщо запустив VACUUM, а потім хочеш `VERSION AS OF 1` (місяць назад) — файли видалені, Time Travel **не працює**. Це **defense-killer**: "ваш Time Travel — fiction, ви VACUUM-нули".

**Best practice PhD:**
- Збільши retention до 365 днів: `VACUUM RETAIN 8760 HOURS`
- Або повністю відключи: `ALTER TABLE ... SET TBLPROPERTIES ('delta.deletedFileRetentionDuration' = 'interval 365 days')`
- Для критичних таблиць (`labeled_pool`, `al_iteration_log`) — **ніколи** не запускай VACUUM протягом експерименту.

### OPTIMIZE — і коли запускати

З часом Delta-таблиця може мати багато маленьких файлів (small files problem). `OPTIMIZE` об'єднує:

```sql
OPTIMIZE silver.review_embeddings ZORDER BY (review_id)
```

- **OPTIMIZE** — bin-packing маленьких parquet-ів у більші.
- **ZORDER** — multi-dimensional clustering для швидкого filter.
- **Liquid Clustering** (новіший варіант, DBR 13.3+): автоматичний clustering без перерахунку.

**Для AL pipeline:** `OPTIMIZE` запускається після кожних 50 ітерацій або раз на тиждень — не критично для коректності, важливо для performance.

### MERGE INTO — атомарне додавання лейблів

Канонічна операція AL:

```sql
MERGE INTO silver.labeled_pool target
USING silver.al_query_batch source
ON target.review_id = source.review_id
WHEN NOT MATCHED THEN
  INSERT (review_id, sentiment_label, al_iteration, strategy, _labeled_timestamp)
  VALUES (source.review_id, source.sentiment_label_from_oracle,
          source.iteration, source.strategy, current_timestamp())
```

**Гарантії:**
- Атомарність: або всі 20 лейблів додано, або жоден (не залишиться half-merged стан).
- Idempotency: якщо запустити двічі — другий раз `WHEN NOT MATCHED` нічого не зробить.
- Snapshot read: concurrent inference query побачить consistent snapshot.

### Change Data Feed (CDF)

Увімкнено для `labeled_pool`:

```sql
ALTER TABLE silver.labeled_pool SET TBLPROPERTIES (delta.enableChangeDataFeed = true)
```

Дозволяє читати **тільки зміни** між версіями:

```sql
SELECT * FROM table_changes('silver.labeled_pool', 13, 14)
-- → рівно ті 20 рядків, що додані на ітерації 14
```

**Для AL:** дозволяє audit "хто доданий BADGE-ом vs Random-ом" без читання повної таблиці.

### Schema evolution

Auto Loader (Day 40) автоматично додає нові колонки:

```python
spark.readStream.format("cloudFiles") \
  .option("cloudFiles.schemaEvolutionMode", "addNewColumns") \
  .load(...)
```

Якщо у новому файлі IMDb рецензій з'явилось поле `language` — Delta додає колонку, старі рядки отримують `NULL`. Pipeline не падає.

### Delta Lake vs Iceberg vs Hudi

**Delta Lake** — Databricks-native, найкраще інтегровано з Spark/MLflow/Unity Catalog. Open-source.
**Iceberg** (Netflix) — конкурент, нативно у Snowflake/Trino.
**Hudi** (Uber) — фокус на streaming/upserts.

Для PhD на Databricks — **завжди Delta** (зекономиш тижні інтеграції).

### Pitfalls Delta Lake

- **VACUUM знищує Time Travel.** Якщо плануєш reproducibility 6+ місяців — встанови retention 365 днів **до** першого VACUUM.
- **MERGE без `ON` clause — full table rewrite.** Завжди вказуй унікальний ключ (`review_id`).
- **Forget `mergeSchema=true` при schema change.** Без нього новий файл з додатковим полем падає.
- **`_delta_log/` видаленo вручну.** Таблиця **мертва** — лог = єдине джерело істини.
- **VERSION AS OF на щойно VACUUM-нутій таблиці.** Помилка `FileNotFoundException` — файли вже видалено.
- **Concurrent MERGE без OPTIMISTIC concurrency.** Default — OK, але при дуже high-throughput може падати з `ConcurrentAppendException`. Лікується через partition-aware writes.

## 🔑 Ключові факти
- 📌 **Delta Lake = parquet + transaction log + ACID + Time Travel.**
- 📌 **Transaction log у `_delta_log/`:** JSON-файли з діями (`add`, `remove`, `metaData`, `commitInfo`).
- 📌 **ACID:** Atomicity (MERGE all-or-nothing), Consistency (constraints), Isolation (snapshot read), Durability (log + checkpoints).
- 📌 **Time Travel:** `VERSION AS OF n` або `TIMESTAMP AS OF ts` — читати будь-яку попередню версію.
- 📌 **MERGE INTO:** атомарне додавання нових рядків з check-by-key (`ON`).
- 📌 **VACUUM:** фізично видаляє файли, default retention 7 днів. **Для PhD — підвищити до 365 днів.**
- 📌 **OPTIMIZE + ZORDER:** bin-packing + multi-dim clustering для performance.
- 📌 **Change Data Feed:** читати тільки зміни між версіями через `table_changes()`.
- 📌 **Schema evolution:** Auto Loader додає нові колонки автоматично (`mergeSchema=true`).
- 📌 **Без Time Travel reproducibility через 6 місяців — фікція.**

## 💻 Покажи в коді

**Файл-першоджерело:** `databricks-final/02_architecture.md` (рядки 224-233) — таблиця Delta-фіч у нашому проєкті.

**Приклад MERGE INTO** (з логіки `labeled_pool` ingestion після oracle query):

```sql
MERGE INTO silver.labeled_pool AS target
USING silver.al_query_batch AS source
  ON target.review_id = source.review_id
WHEN NOT MATCHED THEN INSERT (
  review_id,
  sentiment_label,
  al_iteration,
  strategy,
  _labeled_timestamp
) VALUES (
  source.review_id,
  source.label_from_oracle,
  source.iteration,
  source.strategy,
  current_timestamp()
);
```

**Time Travel — основна PhD-команда:**

```sql
-- Стан labeled_pool на ітерації 14 (точно, як було при BADGE seed=42 у 2026-05-15)
SELECT count(*) AS num_labels,
       strategy,
       sentiment_label,
       count(*) AS per_class
FROM silver.labeled_pool VERSION AS OF 14
GROUP BY strategy, sentiment_label;

-- Або через timestamp:
SELECT *
FROM silver.labeled_pool TIMESTAMP AS OF '2026-05-15 10:30:00'
WHERE strategy = 'badge';
```

**Audit history:**

```sql
DESCRIBE HISTORY silver.labeled_pool;
-- Показує всі операції: timestamp, operation (MERGE/INSERT), userId, operationParameters
```

**Schema evolution + Auto Loader** (preview Day 40):

```python
(spark.readStream.format("cloudFiles")
  .option("cloudFiles.format", "json")
  .option("cloudFiles.schemaLocation", "/dbfs/checkpoints/bronze_reviews/")
  .option("cloudFiles.schemaEvolutionMode", "addNewColumns")  # автододавання
  .load("/dbfs/raw/imdb/reviews/"))
```

**PhD-safe retention** (set одразу після створення таблиці):

```sql
ALTER TABLE silver.labeled_pool
  SET TBLPROPERTIES (
    'delta.deletedFileRetentionDuration' = 'interval 365 days',
    'delta.logRetentionDuration' = 'interval 365 days'
  );
```

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Чим відрізняється `VERSION AS OF n` від `TIMESTAMP AS OF ts`? Коли який use case?
2. **Завдання 2.** Ти запустив `VACUUM silver.labeled_pool RETAIN 0 HOURS` випадково. Що сталося з Time Travel? Як diagnose і чи можна fix?
3. **Завдання 3.** Напиши MERGE INTO для додавання лейблів з batch — який `ON` ключ обираєш? Чому?
4. **Завдання 4.** Plain parquet vs Delta — у якому з них AL-pipeline може **корумптуватися** через concurrent write? Наведи конкретний сценарій.

<details>
<summary>Відповіді</summary>
1. `VERSION AS OF n` — детермінований integer-номер (0, 1, 2, ...). Use case: reproducibility ("ітерація 14"). `TIMESTAMP AS OF ts` — за часом. Use case: "стан таблиці на момент defense". Version stable; timestamp залежить від коли ти останній раз модифікував таблицю до того часу.
2. `RETAIN 0 HOURS` — миттєво видалив усі старі файли. Time Travel **не працює** для попередніх версій (FileNotFoundException). Diagnose: `DESCRIBE HISTORY` покаже версії, але `SELECT ... VERSION AS OF n` падає. Fix: жодного — файли фізично видалені. Урок: завжди `RETAIN >= 168 HOURS` (default), для PhD — 8760 HOURS (365 днів).
3. `ON target.review_id = source.review_id` — `review_id` як PK гарантує: жоден приклад не додається двічі (idempotency). Інші ключі (наприклад `movie_id` + `rating`) — не унікальні, призведуть до дублікатів.
4. Plain parquet: BADGE пише новий файл `part-00007.parquet`, одночасно inference читає каталог. Inference бачить файл, що ще не дописаний → `EOFException` або partial read → corrupt. Delta: інференс читає snapshot v13 з `_delta_log/`, навіть якщо BADGE пише v14 паралельно. Жодного партіал read.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному **PhD-supervisor-у з database background** (~3 хв):
- Що таке ACID і чому без нього AL pipeline ламається.
- Як Time Travel рятує reproducibility через 6 місяців.
- Чому MERGE INTO критично для AL (vs INSERT + dedup).
- Що таке `_delta_log/` і чому видаляти його — `dataset death`.
- Чому VACUUM треба налаштовувати **до** першого запуску.

Критерій успіху: ти пишеш формулу `MERGE INTO ... ON review_id WHEN NOT MATCHED INSERT` з пам'яті, наводиш `VERSION AS OF 14` як reproducibility-приклад, і конкретно описуєш scenario "reviewer 2 через 6 місяців".

## ❓ Самоперевірка
1. Які 4 властивості ACID? Поясни кожну на прикладі AL pipeline.
2. Що зберігається у `_delta_log/`?
3. Дві команди Time Travel — у чому різниця?
4. Чому MERGE INTO кращий за INSERT для додавання лейблів?
5. Чому VACUUM з default retention може зруйнувати твою PhD reproducibility?

<details>
<summary>Відповіді</summary>
1. **Atomicity**: MERGE 20 лейблів — все або нічого. **Consistency**: constraint `rating BETWEEN 1 AND 10` enforced. **Isolation**: inference query бачить snapshot, не "напівзаписану" таблицю. **Durability**: crash під час MERGE — після restart лог проіграється і таблиця відновиться у consistent state.
2. JSON-файли з історією операцій (`00000.json`, `00001.json`, ...) + періодичні checkpoint-файли. Кожен JSON — список дій (`add`, `remove`, `metaData`, `commitInfo`).
3. `VERSION AS OF n` — integer-індекс ітерації; стабільний, reproducible. `TIMESTAMP AS OF ts` — за часом; зручно для "як було тоді-то", але залежить від комiта. Для PhD — використовуй version.
4. INSERT без dedup створює duplicates при retry. MERGE INTO з `ON review_id WHEN NOT MATCHED` — idempotent (можна запустити двічі без поломки) і атомарний.
5. Default `RETAIN 168 HOURS` (7 днів). Через 6 місяців `VERSION AS OF 0` падає з `FileNotFoundException` — старі файли VACUUM-нуті. Fix: одразу при створенні таблиці SET `delta.deletedFileRetentionDuration = interval 365 days`.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке Delta Lake? | ACID-транзакції поверх parquet через transaction log у `_delta_log/`. |
| 4 властивості ACID? | Atomicity, Consistency, Isolation, Durability. |
| Де зберігається transaction log? | У директорії `_delta_log/` поряд з parquet-файлами таблиці. |
| Формат файлів логу? | JSON: `00000000000000000000.json`, `00000000000000000001.json`, ... + checkpoint parquet кожні ~10 версій. |
| 4 типи дій у логу? | `add`, `remove`, `metaData`, `commitInfo`. |
| Time Travel — синтаксис? | `SELECT * FROM table VERSION AS OF n` або `TIMESTAMP AS OF ts`. |
| Default VACUUM retention? | 7 днів (168 годин). |
| Безпечний retention для PhD? | 365 днів = 8760 годин. |
| Команда зміни retention? | `ALTER TABLE ... SET TBLPROPERTIES ('delta.deletedFileRetentionDuration' = 'interval 365 days')`. |
| Команда audit history? | `DESCRIBE HISTORY table_name`. |
| MERGE INTO — навіщо у AL? | Атомарне додавання лейблів з idempotency через `ON review_id WHEN NOT MATCHED INSERT`. |
| Change Data Feed — навіщо? | Читати **тільки зміни** між версіями через `table_changes(table, v1, v2)`. |
| OPTIMIZE — що робить? | Bin-packing маленьких parquet-ів у більші для performance. |
| ZORDER BY — що це? | Multi-dimensional clustering для швидкого filter (replaced by Liquid Clustering у DBR 13.3+). |
| Schema evolution — як увімкнути? | `option("cloudFiles.schemaEvolutionMode", "addNewColumns")` у Auto Loader. |
| Файл архітектури з Delta-фічами? | `databricks-final/02_architecture.md` — секція "Delta Lake — Ключові можливості". |

## 📖 Ключова література
- **Armbrust, M., Das, T., Sun, L., Yavuz, B., Zhu, S., Murthy, M., Torres, J., et al. (2020)** "Delta Lake: High-Performance ACID Table Storage Over Cloud Object Stores" — VLDB 2020. **Першоджерело Delta Lake**.
- **Databricks (2024)** "Delta Lake documentation" — `https://docs.delta.io/latest/index.html`. Технічний reference.
- **Armbrust, M. et al. (2022)** "Photon: A Fast Query Engine for Lakehouse Systems" — SIGMOD. Як Photon engine оптимізує Delta queries.
- **Lakehouse paper** — Zaharia et al. (2021) "Lakehouse: A New Generation of Open Platforms..." — CIDR. Контекстне обґрунтування.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Як Delta Lake гарантує reproducibility вашого AL-експерименту? Що буде, якщо `VACUUM` видалить версію 0?"
   **Як відповідати:** "Reproducibility будується на трьох рівнях. **(1) Bronze immutable + Delta append-only:** raw дані ніколи не змінюються, `VERSION AS OF 0` завжди дасть initial state. **(2) Silver test_set + cleaned_reviews — immutable Delta:** усі стратегії читають той самий test_set. **(3) `silver.labeled_pool` — mutable Delta з повним versioning:** на ітерації 14 BADGE дає labeled set, який можна точно відтворити через `VERSION AS OF 14`. Якщо VACUUM видалить версію 0 — Time Travel зламається. Тому: **(a)** ми встановлюємо `delta.deletedFileRetentionDuration = 365 days` одразу при створенні таблиць; **(b)** під час експерименту VACUUM **не запускається**; **(c)** для критичних таблиць (`labeled_pool`, `al_iteration_log`) — explicit `RETAIN 8760 HOURS` у будь-якій admin-операції. У worst case фіксу нема — файли видалені; це і є причина, чому Delta Lake config для PhD має бути explicit, не за замовчуванням."

2. **Питання комісії:** "Чому Delta Lake, а не plain parquet або CSV? Покажіть, де саме у вашому pipeline plain parquet корумптує дані."
   **Як відповідати:** "**Концретний сценарій corruption у plain parquet:** під час ітерації 14 BADGE викликає `MERGE INTO labeled_pool` — пише новий файл `part-00014.parquet`. Одночасно batch inference (попередня champion модель) читає `cleaned_reviews` через `spark.read.parquet(...)` — це **list files + read**. Plain parquet: якщо BADGE-write і inference-read крутяться паралельно, inference може побачити `part-00014.parquet` у листингу, але **ще не дописаний** — отримуємо EOFException або silent corrupt rows. Delta: inference читає **snapshot version 13** з `_delta_log/`, BADGE пише version 14 — concurrent read бачить consistent v13, дочекається v14 explicit. **Це не теоретичний edge case** — це expected behaviour Spark під load. У PhD-pipeline без ACID кожна 1000-та інференс-команда буде падати або давати corrupt prediction. **Delta Lake — обов'язкова інфраструктура**, не оптимізація."

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 37 (`37_medallion_architecture.md`) — Medallion як архітектура; Delta = технічна основа. Day 1 (`01_intro_sentiment_imdb.md`) — IMDb датасет, що рухається через Delta. Day 13 (`13_pool_based_al_loop.md`) — AL loop, що працює над Delta-таблицями.
- 🔜 **Розвивається у:** Day 39 (`39_unity_catalog.md`) — governance над Delta-таблицями; Day 40 (`40_auto_loader.md`) — incremental ingestion у Bronze Delta; Day 41 (`41_project_uc_schema.md`) — конкретні Delta-схеми кожної таблиці нашого проєкту.
- 🎓 **PhD-зв'язок:** Delta Lake — **технічна основа reproducibility**. У paper'і у Methods → Data Engineering: "All tables stored as Delta Lake with `VERSION AS OF` enabling exact dataset reproduction". У defense — конкретні приклади Time Travel command. **Без Time Travel reproducibility "через 6 місяців після paper" — фікція**, не аргумент. Це **критичний слайд "Reproducibility Infrastructure"** твоєї презентації.
