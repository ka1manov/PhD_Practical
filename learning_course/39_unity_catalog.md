# День 39: Unity Catalog — governance + 3-level namespace + lineage

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 38, Delta Lake):** як працює `VERSION AS OF`? Чому VACUUM з default retention руйнує PhD reproducibility?
2. **З 2 днів тому (Day 37, Medallion):** які 4 шари Medallion? Де у Medallion живе AL?
3. **З 5 тижнів тому (Day 1, IMDb):** яка задача (binary/3-class) і де лежать raw дані у Stanford варіанті?

<details>
<summary>Відповіді</summary>
1. `VERSION AS OF n` читає стан таблиці з transaction log (`_delta_log/`). VACUUM фізично видаляє файли, default retention 7 днів → старі версії стають недосяжні. PhD-fix: `delta.deletedFileRetentionDuration = interval 365 days` одразу.
2. Bronze → Silver → ML → Gold. AL у Silver-ML interface (мутує `labeled_pool`/`unlabeled_pool`).
3. 3-class (Kaggle) або binary (Stanford). У Stanford варіанті raw файли = `{id}_{rating}.txt` у HuggingFace `stanfordnlp/imdb` або з ai.stanford.edu. У DBFS: `/dbfs/raw/imdb/reviews/`.
</details>

> 🎯 **TL;DR:** Unity Catalog (UC) — це **centralized governance** для Databricks: всі таблиці, доступи, lineage у єдиному реєстрі через **3-level namespace** `catalog.schema.table` (наприклад `phd_imdb.silver.labeled_pool`). UC дає чотири речі, без яких production AL-pipeline на Databricks **архітектурно неможливий**: (1) 3-level namespace замість плоских БД, (2) fine-grained ACLs (READ/WRITE/USAGE), (3) автоматичний **lineage** (звідки прийшли дані), (4) secrets через secret scopes (для Kaggle API key, наприклад).

## ✨ Aha-moment
3-level namespace **не примха**: він дозволяє паралельно запускати **dev/prod/research** catalog-и без конфліктів. У тебе можуть бути `phd_imdb_dev` (sandbox для нових AL-стратегій), `phd_imdb_prod` (фінальний run для paper), `phd_imdb_research` (експерименти співавтора). У кожного — окремий Bronze/Silver/Gold, без cross-talk. **Це і є основна різниця UC vs Hive Metastore** (старий 2-level плоский namespace, де у тебе один `default.labeled_pool` на всю систему — паралелити неможливо). Lineage Graph (автоматичний у UC) — графовий доказ "звідки кожна модель отримала дані"; це **критичний слайд defense**.

## 🧒 Пояснення «як для 10-річного»

Уяви: у тебе **велика бібліотека університету**. У ній мільйони книг. Без системи каталогізації — це **хаос**:
- Як знайти потрібну книгу?
- Хто може брати які книги?
- Звідки взялася ця книга (хто автор? переклад? видавництво?)?

**Hive Metastore** (старе рішення) — це **одна полиця**: усі книги стоять в один ряд, ім'я книги має бути унікальним. Якщо ти і твій сусід обидва пишуть книгу "Сирий датасет" — конфлікт.

**Unity Catalog** — це **триярусна полиця**:
1. **Catalog** — поверх (наприклад "лабораторія_PhD")
2. **Schema** — шафа на поверсі ("сирі_дані", "очищені_дані", "результати")
3. **Table** — книга на полиці ("raw_reviews", "labeled_pool", "al_learning_curve")

Адреса книги: `лабораторія_PhD.очищені_дані.labeled_pool` — **унікальна** у всій системі. Твій сусід має `лабораторія_сусіда.очищені_дані.labeled_pool` — не конфлікт.

**ACL (доступ):** бібліотекар каже "студенти можуть читати, але не вирізати сторінки" — у UC це `GRANT SELECT ON TABLE ...`. Дисертант може писати у свій catalog, але data analyst — тільки читати з `gold`.

**Lineage:** на кожній книзі є **штамп історії**: "цей розділ — переклад з англ. книги X, що базується на статтях Y і Z". У UC це автоматичний lineage graph: `gold.al_learning_curve` ← `silver.al_iteration_log` ← `silver.labeled_pool` ← `silver.cleaned_reviews` ← `bronze.raw_reviews`.

> 💡 **Аналогія:** UC = триярусна бібліотека з ACL + штампами історії. Hive Metastore = одна полиця без правил.

## 📚 Розгортаємо тему

### Чому це важливо
Без Unity Catalog твій PhD-pipeline працюватиме **тільки на одному workspace**, без можливості:
- Запускати dev і prod версії pipeline паралельно.
- Контролювати доступ (data analyst має бачити `gold.*`, але не raw).
- Доводити reviewer-у lineage ("звідки прийшла ця цифра").
- Зберігати Kaggle API key безпечно (Secret Scope замість hard-coded).

UC — **обов'язкова інфраструктура** для production-grade AL pipeline (зазначено у `databricks-final/00_README.md`: "Community Edition НЕ підходить — відсутні Unity Catalog, GPU кластери та Workflows").

### 3-level namespace

```
phd_imdb                        ← CATALOG
├── bronze                      ← SCHEMA
│   ├── raw_reviews            ← TABLE
│   ├── raw_movies
│   ├── raw_ratings
│   └── quarantine
├── silver                      ← SCHEMA
│   ├── cleaned_reviews
│   ├── review_embeddings      ← (Feature Store)
│   ├── test_set
│   ├── labeled_pool
│   ├── unlabeled_pool
│   ├── al_query_batch
│   └── al_iteration_log
├── ml                          ← SCHEMA (managed by MLflow)
│   └── (registered models)
└── gold                        ← SCHEMA
    ├── review_sentiment
    ├── movie_sentiment_profile
    ├── genre_sentiment_matrix
    ├── al_learning_curve
    └── al_efficiency_summary
```

**Full path до таблиці:** `phd_imdb.silver.labeled_pool`. Завжди 3 рівні. Завжди унікально.

### Чому 3-level а не 2-level (Hive)?

| Hive Metastore (legacy) | Unity Catalog |
|---|---|
| `database.table` (2 рівні) | `catalog.schema.table` (3 рівні) |
| Workspace-scoped | Account-scoped (cross-workspace) |
| ACL на рівні database (грубо) | ACL на рівні катаlogу, схеми, таблиці, колонки |
| Без auto-lineage | Auto-lineage (column-level) |
| Без secret scopes | Secret scopes integrated |
| Без shared catalog | Delta Sharing для зовнішніх дослідників |

**Для PhD-research:** UC дозволяє створити `phd_imdb_v2` коли експериментуєш з новою AL-стратегією — original `phd_imdb` залишається стабільним для defense.

### ACL — Access Control Lists

З `databricks-final/03_unity-catalog-design.md` (рядки 269-277) — наш план доступів:

| Principal | Bronze | Silver | Gold |
|---|---|---|---|
| `pipeline_service_principal` | READ, WRITE | READ, WRITE | READ, WRITE |
| `ml_engineer` | READ | READ, WRITE | READ, WRITE |
| `data_analyst` | — | — | READ |
| `phd_researcher` | READ | READ | READ, WRITE |

**SQL команди:**

```sql
GRANT USE CATALOG ON CATALOG phd_imdb TO `phd_researcher`;
GRANT USE SCHEMA ON SCHEMA phd_imdb.silver TO `phd_researcher`;
GRANT SELECT ON TABLE phd_imdb.silver.labeled_pool TO `phd_researcher`;
GRANT MODIFY ON TABLE phd_imdb.gold.al_learning_curve TO `phd_researcher`;
```

**Три рівні privilege:**
- `USAGE` (на catalog/schema) — "знаю, що існує, можу заходити".
- `SELECT` — читати.
- `MODIFY` — INSERT/UPDATE/DELETE/MERGE.

**Для PhD-defense:** ACL — це **audit-trail хто і коли торкався даних**. Reviewer не запитає "хто змінив `labeled_pool`?" — UC покаже.

### Table types: Managed vs External

**Managed:**
- UC керує і metadata, і фізичним storage (під `metastore/<uc-id>/...`).
- DROP TABLE видаляє і файли.
- Default — для PhD рекомендовано.

**External:**
- UC керує metadata, файли — у вказаному location (наприклад `/dbfs/external/imdb/`).
- DROP TABLE видаляє тільки metadata, файли залишаються.
- Для shared data (декілька catalog-ів читають той самий S3 bucket).

**Для нашого pipeline:** Bronze/Silver/Gold — **managed**. Якщо хочеш зберегти raw IMDb на DBFS отдельно — external table з `LOCATION '/dbfs/raw/imdb/'`.

### Auto-lineage — графовий доказ reproducibility

UC автоматично треком column-level lineage. Запит:

```sql
SELECT * FROM system.access.column_lineage
WHERE source_table_name = 'phd_imdb.bronze.raw_reviews'
  AND target_table_name = 'phd_imdb.gold.al_learning_curve';
```

Покаже: яка колонка `bronze.raw_reviews.rating` → `silver.cleaned_reviews.sentiment_label` → `silver.labeled_pool.sentiment_label` → MLflow Model artifact → `gold.review_sentiment.predicted_sentiment` → агрегати у `gold.al_learning_curve.accuracy`.

**Lineage Graph view у Databricks UI:** клік на таблицю → "Lineage" tab → візуальний граф.

**Це і є "графовий доказ" з PhD-reproducibility hook.**

### Secret scopes — безпечне зберігання API keys

Замість hard-coded:

```python
# НЕ РОБИТИ:
kaggle_key = "abcd1234..."
```

Через Secret Scope:

```python
# Робити так:
kaggle_key = dbutils.secrets.get(scope="phd_secrets", key="kaggle_key")
```

**Створення scope:**

```bash
databricks secrets create-scope --scope phd_secrets
databricks secrets put-secret phd_secrets kaggle_key
```

**Для PhD:** Kaggle API key, HuggingFace token, AWS S3 credentials — все у scope. Notebook у git не має secrets.

### Feature Store integration

`silver.review_embeddings` реєструється як Feature Store table з PK `review_id`:

```python
from databricks.feature_store import FeatureStoreClient

fs = FeatureStoreClient()
fs.create_table(
    name="phd_imdb.silver.review_embeddings",
    primary_keys=["review_id"],
    df=embeddings_df,
    description="SBERT embeddings for IMDb reviews (768-dim)"
)
```

**Перевага:** інші notebooks/models можуть `fs.read_table()` без перерахунку 768-dim ембедінгів (2-3 години на GPU economically значущо).

### Delta Sharing — для зовнішніх співавторів

Якщо співавтор з іншого університету хоче працювати з твоїми даними — Delta Sharing:

```sql
CREATE SHARE phd_imdb_collab;
ALTER SHARE phd_imdb_collab ADD TABLE phd_imdb.gold.al_learning_curve;
CREATE RECIPIENT colleague_uoft
  USING ID 'aws:us-east-1:<their-uc-id>';
GRANT SELECT ON SHARE phd_imdb_collab TO RECIPIENT colleague_uoft;
```

Співавтор з Торонто читає твою таблицю **без копіювання даних**. Для PhD reproducibility (paper supplementary) — gold-standard.

### Pitfalls Unity Catalog

- **Не вистачає UC у Community Edition.** Free Databricks не має UC; для PhD — Trial (14 днів) або Premium.
- **Hard-coded `database.table` у notebook-ах.** Без `catalog.schema.table` notebook працює тільки у default catalog → не переносимий.
- **GRANT-и забуті при transition dev → prod.** Best practice: define ACLs у Terraform/script, not click-ops.
- **Secret у print або logged.** `dbutils.secrets.get()` повертає `[REDACTED]` у logs, але якщо ти явно print-ает значення — leak.
- **Lineage не tracks Python operations поза Spark.** Якщо ти робиш `df.to_csv()` а потім читаєш CSV — lineage breaking. Залишайся у Spark/SQL для full lineage.
- **DROP CATALOG `CASCADE` — катастрофа.** Видалить усі schemas, tables, models. Без `CASCADE` — error. Не використовувати на prod catalog.

### Чи можна без UC (free Databricks)?

**Технічно:** так, через Hive Metastore (2-level `database.table`).
**Практично для PhD:** ні, бо:
1. Нема auto-lineage → reviewer питає "як ви знаєте, звідки прийшла ця цифра?" → ручний слайд, не credible.
2. Нема ACL → не зрозуміло хто може писати у `labeled_pool`.
3. Нема Secret Scope → API keys в notebook → git history → security violation у published paper.
4. Нема cross-workspace catalog → не можна dev/prod паралельно.

**Висновок:** для прототипу (Days 1-30 у `weak-al/`) — free OK. Для production-grade `databricks-final/` — UC обов'язкова.

## 🔑 Ключові факти
- 📌 **Unity Catalog (UC) — centralized governance** для Databricks: tables + ACL + lineage + secrets.
- 📌 **3-level namespace:** `catalog.schema.table` (наприклад `phd_imdb.silver.labeled_pool`).
- 📌 **Hive Metastore (legacy):** 2-level, workspace-scoped, без auto-lineage.
- 📌 **UC privileges:** `USAGE` (заходити), `SELECT` (читати), `MODIFY` (писати).
- 📌 **Managed vs External tables:** UC керує файлами (managed) або тільки metadata (external).
- 📌 **Auto-lineage column-level:** `system.access.column_lineage` показує всі downstream/upstream залежності.
- 📌 **Secret scopes:** `dbutils.secrets.get(scope, key)` замість hard-coded credentials.
- 📌 **Feature Store integration:** `silver.review_embeddings` як registered feature table з PK.
- 📌 **Delta Sharing:** share таблицю з зовнішнім recipient без копіювання даних.
- 📌 **Community Edition НЕ має UC** — для PhD потрібен Trial/Premium план.

## 💻 Покажи в коді

**Файл-першоджерело:** `databricks-final/03_unity-catalog-design.md` — повний schema нашого catalogу.

**Створення catalog + schemas:**

```sql
-- 1. Create catalog
CREATE CATALOG IF NOT EXISTS phd_imdb
  COMMENT 'PhD Active Learning IMDb sentiment classification pipeline';

-- 2. Create 4 schemas (Medallion layers)
CREATE SCHEMA IF NOT EXISTS phd_imdb.bronze;
CREATE SCHEMA IF NOT EXISTS phd_imdb.silver;
CREATE SCHEMA IF NOT EXISTS phd_imdb.ml;
CREATE SCHEMA IF NOT EXISTS phd_imdb.gold;
```

**Створення managed Delta table з constraints + properties** (з `03_unity-catalog-design.md`, схема Bronze):

```sql
CREATE TABLE phd_imdb.bronze.raw_reviews (
  review_id              STRING NOT NULL,
  movie_id               STRING,
  review_text            STRING NOT NULL,
  rating                 INT,
  review_date            DATE,
  helpful_votes          INT,
  total_votes            INT,
  _ingestion_timestamp   TIMESTAMP,
  _source_file           STRING,
  _batch_id              STRING
)
USING DELTA
PARTITIONED BY (review_date)
TBLPROPERTIES (
  'delta.enableChangeDataFeed' = 'true',
  'delta.deletedFileRetentionDuration' = 'interval 365 days'
)
COMMENT 'Raw IMDb reviews — immutable Bronze layer';

-- Constraints
ALTER TABLE phd_imdb.bronze.raw_reviews
  ADD CONSTRAINT rating_range CHECK (rating BETWEEN 1 AND 10);
```

**ACL setup:**

```sql
GRANT USE CATALOG ON CATALOG phd_imdb TO `phd_researcher`;
GRANT USE SCHEMA ON SCHEMA phd_imdb.silver TO `phd_researcher`;
GRANT SELECT ON ALL TABLES IN SCHEMA phd_imdb.silver TO `phd_researcher`;
GRANT MODIFY ON TABLE phd_imdb.silver.labeled_pool TO `phd_researcher`;

-- Data analyst: тільки Gold
GRANT USE CATALOG ON CATALOG phd_imdb TO `data_analyst`;
GRANT USE SCHEMA ON SCHEMA phd_imdb.gold TO `data_analyst`;
GRANT SELECT ON ALL TABLES IN SCHEMA phd_imdb.gold TO `data_analyst`;
```

**Lineage query:**

```sql
-- Які upstream таблиці живлять gold.al_learning_curve?
SELECT source_table_full_name, source_column_name,
       target_table_full_name, target_column_name
FROM system.access.column_lineage
WHERE target_table_full_name = 'phd_imdb.gold.al_learning_curve'
  AND event_date > current_date() - INTERVAL 30 DAYS;
```

**Secret scope для Kaggle API:**

```python
# У notebook
kaggle_username = dbutils.secrets.get(scope="phd_secrets", key="kaggle_username")
kaggle_key = dbutils.secrets.get(scope="phd_secrets", key="kaggle_key")

import os
os.environ["KAGGLE_USERNAME"] = kaggle_username
os.environ["KAGGLE_KEY"] = kaggle_key

# Тепер kaggle datasets download працює
```

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Напиши full path до таблиці `labeled_pool` у нашому проєкті. Чому 3 рівні, а не 2?
2. **Завдання 2.** `data_analyst` має лише READ на `gold.*`. Може цей principal зробити `SELECT * FROM phd_imdb.silver.labeled_pool`? Чому?
3. **Завдання 3.** Через 6 місяців reviewer питає "звідки `gold.al_learning_curve.accuracy = 0.847`?". Яку команду UC ти запускаєш для відповіді?
4. **Завдання 4.** Поясни, чому Hive Metastore (free Databricks) не годиться для PhD reproducibility paper.

<details>
<summary>Відповіді</summary>
1. `phd_imdb.silver.labeled_pool`. 3 рівні (catalog.schema.table) — дозволяють паралельно мати `phd_imdb_dev.silver.labeled_pool` і `phd_imdb_prod.silver.labeled_pool` без конфліктів. Hive Metastore — тільки 2 рівні, конфлікт неминучий.
2. **Ні.** `data_analyst` не має ні `USE SCHEMA` на `silver`, ні `SELECT` на таблиці. Query поверне `[INSUFFICIENT_PERMISSIONS]`.
3. (1) Column-level lineage: `SELECT * FROM system.access.column_lineage WHERE target_column_name = 'accuracy' AND target_table_full_name = 'phd_imdb.gold.al_learning_curve'`. Покаже upstream tables/columns. (2) Можна також `DESCRIBE HISTORY phd_imdb.gold.al_learning_curve` — побачити коли і ким записано. (3) Time Travel: `SELECT * FROM phd_imdb.silver.labeled_pool VERSION AS OF 14` — той labeled set, на якому модель тренована.
4. Hive Metastore: (a) нема auto-lineage → "звідки число" — ручний слайд; (b) нема ACL рівня колонки → менш контроль; (c) нема Secret Scope → credentials у notebook → git leak; (d) workspace-scoped → не можна dev/prod паралельно. PhD reproducibility вимагає auto-lineage + explicit ACL + secret scope — без UC ці три речі вручну, помилки неминучі.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному **data engineer-у** (~3 хв):
- Що таке Unity Catalog і чим відрізняється від Hive Metastore.
- 3-level namespace — для чого.
- Як ACL працює (3 privilege levels).
- Що таке auto-lineage і чому це **defense-критично**.
- Чому UC обов'язкова для PhD, а не "nice to have".

Критерій успіху: пишеш `phd_imdb.silver.labeled_pool` з пам'яті, наводиш приклад `GRANT SELECT ON TABLE ... TO ...`, і конкретно описуєш scenario "reviewer питає звідки число".

## ❓ Самоперевірка
1. Які 3 рівні namespace UC? Наведи приклад з нашого проєкту для кожного рівня.
2. Які 3 типи privilege у UC?
3. Managed vs External table — у чому різниця?
4. Як знайти всі downstream таблиці `bronze.raw_reviews`?
5. Чому Secret Scope critical для PhD-paper з public git?

<details>
<summary>Відповіді</summary>
1. **Catalog:** `phd_imdb`. **Schema:** `phd_imdb.bronze`, `phd_imdb.silver`, `phd_imdb.ml`, `phd_imdb.gold`. **Table:** `phd_imdb.silver.labeled_pool`, `phd_imdb.gold.al_learning_curve`.
2. `USAGE` (на catalog/schema — "знати, що існує"), `SELECT` (читати), `MODIFY` (INSERT/UPDATE/DELETE/MERGE).
3. **Managed:** UC керує і metadata, і storage. DROP видаляє все. **External:** UC керує тільки metadata, файли у вказаному location (`LOCATION 's3://...'`). DROP видаляє тільки metadata.
4. Query `system.access.column_lineage` (або `table_lineage`) з `source_table_full_name = 'phd_imdb.bronze.raw_reviews'`. Або у UI: клік на таблицю → "Lineage" tab → downstream tree.
5. Якщо credentials у notebook, а notebook у git — `git log` назавжди має API key (rotate треба). Secret Scope тримає credentials поза кодом → notebook у git safe.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке Unity Catalog? | Centralized governance для Databricks: tables + ACL + lineage + secrets через 3-level namespace. |
| 3-level namespace UC? | `catalog.schema.table`, e.g. `phd_imdb.silver.labeled_pool`. |
| 2-level namespace (legacy)? | Hive Metastore: `database.table`. Workspace-scoped, без auto-lineage. |
| 3 privilege levels у UC? | `USAGE` (знати/заходити), `SELECT` (читати), `MODIFY` (писати). |
| Managed table? | UC керує metadata + storage; DROP видаляє все. |
| External table? | UC керує metadata; storage у вказаному `LOCATION`. DROP видаляє тільки metadata. |
| Як отримати column-level lineage? | `SELECT * FROM system.access.column_lineage WHERE target_table_full_name = '...';` |
| Secret scope створення? | `databricks secrets create-scope --scope phd_secrets; databricks secrets put-secret phd_secrets <key>`. |
| Secret read у notebook? | `dbutils.secrets.get(scope="phd_secrets", key="kaggle_key")`. |
| Feature Store registration? | `FeatureStoreClient().create_table(name='...', primary_keys=['review_id'], df=...)`. |
| Delta Sharing — навіщо? | Share таблицю з зовнішнім recipient (інший університет) без копіювання. |
| Чи має Community Edition UC? | НІ — потрібен Trial або Premium план. |
| Файл UC design? | `databricks-final/03_unity-catalog-design.md`. |
| Catalog нашого проєкту? | `phd_imdb`. |
| 4 schemas нашого проєкту? | `bronze`, `silver`, `ml`, `gold`. |

## 📖 Ключова література
- **Databricks (2024)** "Unity Catalog Documentation" — `https://docs.databricks.com/en/data-governance/unity-catalog/index.html`. Технічний reference.
- **Armbrust, M. et al. (2023)** "Building the Lakehouse Architecture with Databricks" — Databricks whitepaper. Контекст UC у lakehouse.
- **Data Mesh principles (Dehghani, 2022)** "Data Mesh: Delivering Data-Driven Value at Scale" — O'Reilly. Concept domain-oriented decentralisation; UC дозволяє реалізувати через окремі catalog-и на domain.
- **Inmon, B. (1992)** "Building the Data Warehouse" — Wiley. Класична таксономія governance принципів (audit, lineage, ACL).

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Як Unity Catalog допомагає reproducibility вашої роботи? Що би ви робили без неї (на free Databricks)?"
   **Як відповідати:** "UC дає 4 reproducibility-критичні речі: **(1) 3-level namespace** — я можу мати окремі `phd_imdb_dev` і `phd_imdb_prod` catalog-и, дисертація захищає `prod` версію (фіксована, з артефактами); подальші експерименти йдуть у `dev` без поломки defense-снапшота. **(2) Auto-lineage column-level** — для будь-якої цифри у `gold.al_learning_curve.accuracy` я можу простежити шлях до `bronze.raw_reviews.rating` через одну SQL query (`system.access.column_lineage`). **(3) Explicit ACL** — у audit trail видно, хто і коли торкався `labeled_pool` (важливо для multi-author paper-ів). **(4) Secret Scope** — Kaggle API key, HF token не лізуть у git, notebook reproducible без credential leak. **Без UC (Hive Metastore):** lineage будую вручну → slide, який reviewer може спростувати; ACL — на рівні database, не table → менше контроль; credentials у notebook → git leak → security violation у published paper. Free Databricks технічно можна, але кожна з 4 reproducibility-фіч стає manual workaround — і кожна — failure point."

2. **Питання комісії:** "Чи можна без Unity Catalog? Скільки коштує її використання?"
   **Як відповідати:** "Технічно — так, через Hive Metastore. Практично для PhD — ні: 4 ключові фічі (lineage, ACL, secrets, cross-workspace catalog) недоступні. **Вартість:** UC сама — безкоштовна component Databricks. Що коштує — це plan: Community Edition (free) **не має** UC. Trial (14 днів) — free, з UC. Premium — pay-per-DBU. У `databricks-final/10_cost-and-reproducibility.md` оцінка повного pipeline — ~$100 за весь PhD-cycle. Це не значущий budget vs ROI: UC економить 50+ годин ручного lineage слайдінгу для defense + знижує security ризик credential leak. **Тривалий PhD-проект на free Databricks без UC — false economy**: ти втратиш більше часу на ручні workarounds, ніж заощадиш на subscription."

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 37 (`37_medallion_architecture.md`) — UC organizes Medallion layers як schemas; Day 38 (`38_delta_lake.md`) — UC керує Delta tables; Day 1 (`01_intro_sentiment_imdb.md`) — IMDb датасет, що організовується через UC catalog.
- 🔜 **Розвивається у:** Day 40 (`40_auto_loader.md`) — Auto Loader пише у UC tables; Day 41 (`41_project_uc_schema.md`) — **deep dive у схеми всіх UC таблиць** проєкту; Day 42 (`42_review_stats_databricks.md`) — review усього Phase 5a.
- 🎓 **PhD-зв'язок:** UC — **інфраструктурний слайд "Data Governance"** твоєї презентації. У paper'і у Methods → Data Engineering: "All tables registered in Unity Catalog with auto-tracked column-level lineage, enabling exact reproducibility audit". Без UC твоя reproducibility claims — слабкі. З UC — захищені від reviewer-critique. **PhD reproducibility hook:** "Lineage track = графовий доказ 'звідки кожна модель отримала дані'".
