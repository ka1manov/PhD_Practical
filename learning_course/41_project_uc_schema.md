# День 41 [🛠 ПРОЄКТНИЙ]: Unity Catalog Schema Deep Dive — ERD усіх таблиць

## 🧠 Recall warmup (5 хв)
1. **Medallion (Day 37):** перерахуй 4 шари + 1 таблицю-приклад з кожного. Які 4 silver-таблиці mutable, які 3 immutable?
2. **Delta Lake (Day 38):** як працює `VERSION AS OF`? Що зберігається у `_delta_log/`?
3. **Unity Catalog (Day 39):** 3-level namespace — приклад? Як отримати column-level lineage?
4. **Auto Loader (Day 40):** які 4 schema evolution modes? Що містить checkpoint директорія?
5. **PhD-зв'язок:** яка з реалізованих PhD-таблиць — головна для defense ("money table")?

<details>
<summary>Відповіді</summary>
1. Bronze (`raw_reviews`), Silver (`cleaned_reviews`), ML (MLflow registered models), Gold (`al_learning_curve`). Mutable Silver: `labeled_pool`, `unlabeled_pool`, `al_query_batch`, `al_iteration_log`. Immutable: `cleaned_reviews`, `review_embeddings`, `test_set`.
2. `SELECT * FROM table VERSION AS OF n` читає стан таблиці з transaction log (`_delta_log/00000...n.json`). У логу: дії (`add`, `remove`, `metaData`, `commitInfo`) + checkpoint files.
3. `phd_imdb.silver.labeled_pool`. Column lineage: `SELECT * FROM system.access.column_lineage WHERE target_table_full_name='phd_imdb.gold.al_learning_curve'`.
4. `addNewColumns` (default), `failOnNewColumns`, `rescue`, `none`. Checkpoint: `commits/`, `offsets/`, `sources/`, `_schemas/`.
5. `gold.al_efficiency_summary` — money table з `labels_to_85pct`, `labels_to_90pct`, `efficiency_vs_random`.
</details>

## 🎯 Ціль дня
Розібрати **кожну таблицю** з `databricks-final/03_unity-catalog-design.md`: схему (типи, PK, constraints), partitioning, **scale** (rows expected), і **що пишеться у неї під час AL run-у**. Збудувати ERD (Entity Relationship Diagram) на папері/Mermaid. Аналіз mutability: де AL пише, які таблиці immutable.

## ⏱ Час
~3-4 години (читання UC design ~30 хв, ERD draft ~60 хв, scale analysis ~30 хв, AL-write mapping ~45 хв, summary ~30 хв, journal ~15 хв).

## 📋 Передумови
- Days 37-40 пройдені (Medallion, Delta, UC, Auto Loader).
- Доступ до `databricks-final/03_unity-catalog-design.md` і `02_architecture.md`.
- Папір/Excalidraw/Mermaid для ERD.
- Базове розуміння SQL (PRIMARY KEY, FOREIGN KEY, partitioning).

## 🛠 План дій

### Крок 1: Відкрий `databricks-final/03_unity-catalog-design.md` і прочитай повністю (~30 хв)

- [ ] Прочитай повністю — від Bronze schema до Lineage section (рядки 1-293).
- [ ] Запиши кожну таблицю у workbook у форматі:

```
phd_imdb.bronze.raw_reviews
  PK: review_id
  FK: movie_id → bronze.raw_movies.movie_id
  Partitioning: review_date (monthly)
  Format: Delta, APPEND ONLY
  Scale: 50K (Stanford) / 500K (Kaggle) / 8.7M (enterprise)
  Constraints: rating BETWEEN 1 AND 10, review_text IS NOT NULL
  AL-write? НІ (Bronze immutable)
```

- [ ] Контрольне питання: скільки **всього таблиць** у нашому UC catalog `phd_imdb`?

<details>
<summary>Відповідь (з 03_unity-catalog-design.md)</summary>

**4 schemas × N таблиць = 15 таблиць:**

- **bronze (4):** `raw_reviews`, `raw_movies`, `raw_ratings`, `quarantine`
- **silver (7):** `cleaned_reviews`, `review_embeddings`, `test_set`, `labeled_pool`, `unlabeled_pool`, `al_query_batch`, `al_iteration_log`
- **ml (managed by MLflow):** MLflow Experiments + Model Registry — не SQL tables, але живуть у UC
- **gold (5):** `review_sentiment`, `movie_sentiment_profile`, `genre_sentiment_matrix`, `al_learning_curve`, `al_efficiency_summary`

**Підсумок:** 4 (bronze) + 7 (silver) + 0 (ml — managed) + 5 (gold) = **16 SQL-таблиць** + MLflow ressources у ml schema.

</details>

### Крок 2: Намалюй ERD усіх таблиць (~60 хв)

ERD = Entity Relationship Diagram. Для кожної таблиці малюєш box з полями, лінії між boxes — foreign keys.

**Інструмент:** папір (швидко), Excalidraw (вебcanvas), або Mermaid (текстова версія).

**Mermaid template:**

```mermaid
erDiagram
    BRONZE_RAW_REVIEWS ||--o{ BRONZE_RAW_MOVIES : "movie_id"
    BRONZE_RAW_REVIEWS {
        STRING review_id PK
        STRING movie_id FK
        STRING review_text
        INT rating
        DATE review_date
        INT helpful_votes
        INT total_votes
        TIMESTAMP _ingestion_timestamp
        STRING _source_file
        STRING _batch_id
    }
    BRONZE_RAW_MOVIES {
        STRING movie_id PK
        STRING title
        INT year
        ARRAY genres
        INT runtime_minutes
        STRING country
    }
    BRONZE_RAW_REVIEWS ||--|| SILVER_CLEANED_REVIEWS : "1:1 cleaning"
    SILVER_CLEANED_REVIEWS {
        STRING review_id PK
        STRING movie_id FK
        STRING review_text_clean
        INT word_count
        INT rating
        STRING sentiment_label "ground truth (hidden)"
        TIMESTAMP _cleaned_timestamp
    }
    SILVER_CLEANED_REVIEWS ||--|| SILVER_REVIEW_EMBEDDINGS : "1:1 features"
    SILVER_REVIEW_EMBEDDINGS {
        STRING review_id PK
        ARRAY embedding "768-dim SBERT"
        STRING model_version
        TIMESTAMP _generated_timestamp
    }
    SILVER_CLEANED_REVIEWS ||--|| SILVER_TEST_SET : "20% stratified"
    SILVER_TEST_SET {
        STRING review_id PK
        STRING sentiment_label
        TIMESTAMP _fixed_timestamp
    }
    SILVER_CLEANED_REVIEWS ||--|| SILVER_LABELED_POOL : "AL writes here"
    SILVER_LABELED_POOL {
        STRING review_id PK
        STRING sentiment_label "from oracle"
        INT al_iteration
        STRING strategy
        TIMESTAMP _labeled_timestamp
    }
    SILVER_CLEANED_REVIEWS ||--|| SILVER_UNLABELED_POOL : "remaining"
    SILVER_UNLABELED_POOL {
        STRING review_id PK
        TIMESTAMP _added_timestamp
    }
    SILVER_UNLABELED_POOL ||--o{ SILVER_AL_QUERY_BATCH : "batch picked"
    SILVER_AL_QUERY_BATCH {
        STRING review_id
        DOUBLE query_score
        INT iteration
        STRING strategy
    }
    SILVER_LABELED_POOL ||--o{ SILVER_AL_ITERATION_LOG : "per iter"
    SILVER_AL_ITERATION_LOG {
        STRING log_id PK
        STRING strategy
        INT iteration
        INT labels_used
        DOUBLE accuracy
        DOUBLE f1_macro
        STRING mlflow_run_id
        DOUBLE duration_minutes
        TIMESTAMP _logged_timestamp
    }
    SILVER_AL_ITERATION_LOG ||--o{ GOLD_AL_LEARNING_CURVE : "materialised"
    GOLD_AL_LEARNING_CURVE {
        STRING strategy
        INT iteration
        INT labels_used
        DOUBLE accuracy
        DOUBLE f1_macro
        DOUBLE delta_accuracy
        STRING mlflow_run_id
    }
    GOLD_AL_LEARNING_CURVE ||--|| GOLD_AL_EFFICIENCY_SUMMARY : "aggregated"
    GOLD_AL_EFFICIENCY_SUMMARY {
        STRING strategy PK
        INT labels_to_85pct
        INT labels_to_90pct
        INT labels_to_92pct
        DOUBLE final_accuracy
        INT total_iterations
        DOUBLE label_efficiency_vs_random
    }
```

- [ ] Намалюй на папері або Excalidraw з boxes для кожної таблиці.
- [ ] Покажи **напрямок даних:** Bronze → Silver → ML → Gold (вниз).
- [ ] Виділи кольором (або підкреслі) **mutable** vs **immutable** таблиці.
- [ ] Виділи **PhD-таблиці** (Gold `al_learning_curve`, `al_efficiency_summary`).

**Контрольні питання:**
- Скільки FK-зв'язків Bronze ↔ Silver?
- Куди saуbject silver.review_embeddings (Bronze або Silver source)?
- Чи має `gold.al_efficiency_summary` FK на `silver.al_iteration_log`?

<details>
<summary>Відповіді</summary>
- FK Bronze ↔ Silver: `cleaned_reviews.movie_id → raw_movies.movie_id`, `cleaned_reviews.review_id` 1:1 з `raw_reviews.review_id`. Логічно — 2 зв'язки.
- `review_embeddings` будується з `cleaned_reviews` (Silver source), не з Bronze. Це Silver feature-engineering.
- Логічний FK так (на `strategy`), але **фізично** Gold-таблиці materialised aggregates, не enforced FK на Silver. Lineage через UC tracks the dependency.
</details>

### Крок 3: Для кожної таблиці запиши: PK, partitioning, scale (~30 хв)

Заповни таблицю:

| Таблиця | PK | Partitioning | Scale (rows) | Format |
|---|---|---|---|---|
| `bronze.raw_reviews` | `review_id` | `review_date` (monthly) | 50K → 500K → 8.7M | Delta APPEND |
| `bronze.raw_movies` | `movie_id` | — | ~500K | Delta |
| `bronze.raw_ratings` | `movie_id` | — | ~30M | Delta |
| `bronze.quarantine` | — | — | <1% input | Delta |
| `silver.cleaned_reviews` | `review_id` | — | ~50K → 500K | Delta |
| `silver.review_embeddings` | `review_id` | Liquid Clustering by `review_id` | ~50K → 500K | Delta + Feature Store |
| `silver.test_set` | `review_id` | — | 20% (~10K → 100K) | Delta (frozen) |
| `silver.labeled_pool` | `review_id` | — | 500 → 5000 | Delta + CDF |
| `silver.unlabeled_pool` | `review_id` | — | 80% − seed (~39K → 350K+) | Delta |
| `silver.al_query_batch` | — | — | 20 (batch size) | Delta OVERWRITE |
| `silver.al_iteration_log` | `log_id` (UUID) | — | n_iter × n_strategies (~225) | Delta APPEND |
| `gold.review_sentiment` | `review_id` | `movie_id` (bucket) | ~50K → 500K | Delta |
| `gold.movie_sentiment_profile` | `movie_id` | — | ~500K | Delta |
| `gold.genre_sentiment_matrix` | `genre, sentiment` | — | n_genres × 3 (~60) | Delta |
| `gold.al_learning_curve` | (`strategy, iteration`) | — | ~225 | Delta |
| `gold.al_efficiency_summary` | `strategy` | — | ~9 (per strategy) | Delta |

**Найбільша:** `bronze.raw_ratings` ~30M рядків (метадані всіх фільмів). Якщо беремо тільки IMDb-рецензії — `bronze.raw_reviews` 500K (Kaggle).

**Найменша:** `gold.al_efficiency_summary` — 1 рядок на стратегію (~9 рядків). Money table з малою кардинальністю.

- [ ] Контрольне питання: чому `bronze.raw_reviews` партиційно по `review_date` (monthly), а `gold.review_sentiment` — по `movie_id` (bucket)?

<details>
<summary>Відповідь</summary>
**`bronze.raw_reviews` by `review_date`:** ingestion incremental по часу — нові файли підбираються по даті. Time-based partitioning ефективний для Auto Loader incremental writes (один партиційний фолдер на місяць). Query patterns: "дай рецензії за травень 2024" — partition pruning.

**`gold.review_sentiment` by `movie_id` (bucket):** аналітика часто по фільмах — "як sentiment рецензій для фільму X?". Bucket partitioning (на ~256 buckets) розподіляє по `movie_id` без створення дуже багатьох партицій (бо ~500K фільмів — занадто багато партицій). Bucket = hash-based.
</details>

### Крок 4: Аналіз — де AL пише, які таблиці immutable (~45 хв)

Для кожної таблиці запиши:
- **Mutable:** AL змінює (mutable=YES).
- **Operation:** який тип запису (APPEND / MERGE / OVERWRITE / DELETE).
- **Trigger:** коли тригериться (per-iteration / one-time / scheduled).

| Таблиця | Mutable? | Operation | Trigger |
|---|---|---|---|
| `bronze.*` | НЕ AL (Auto Loader) | APPEND | New files |
| `silver.cleaned_reviews` | Один раз | INSERT (Silver pipeline) | After Bronze update |
| `silver.review_embeddings` | Один раз | INSERT (feature gen) | One-time (idempotent) |
| `silver.test_set` | **IMMUTABLE** | INSERT once | At Silver init |
| `silver.labeled_pool` | **YES** | **MERGE INTO** | Per AL iteration |
| `silver.unlabeled_pool` | **YES** | **DELETE WHERE** | Per AL iteration (after MERGE labeled) |
| `silver.al_query_batch` | **YES** | **OVERWRITE** | Per AL iteration (before query) |
| `silver.al_iteration_log` | **YES** | **APPEND** | Per AL iteration (post-train) |
| `gold.al_learning_curve` | derive | INSERT/MERGE | After all iterations (or scheduled) |
| `gold.al_efficiency_summary` | derive | INSERT/MERGE | Once at end of all strategies |

**4 mutable silver-таблиці під час AL run:**
1. `labeled_pool` (++ через MERGE)
2. `unlabeled_pool` (-- через DELETE)
3. `al_query_batch` (overwrite each iter)
4. `al_iteration_log` (append each iter)

**3 immutable silver-таблиці після Silver init:**
1. `cleaned_reviews`
2. `review_embeddings`
3. `test_set`

**Bronze:** immutable від AL perspective (Auto Loader може писати, AL — ні).

**Gold:** read-only для analyst, але pipeline materialiseує з Silver — це **derive**, не AL-write.

- [ ] Контрольне питання: куди AL пише результати? (Тобто де "осідає" output AL роботи?)

<details>
<summary>Відповідь</summary>
**AL пише у 4 таблиці на кожній ітерації:**
1. **`silver.al_query_batch`** — обрані `review_id` зі score (OVERWRITE).
2. **`silver.labeled_pool`** — нові `(review_id, sentiment_label, iteration, strategy)` через MERGE INTO.
3. **`silver.unlabeled_pool`** — DELETE WHERE `review_id` IN batch.
4. **`silver.al_iteration_log`** — APPEND з metrics (`accuracy`, `f1_macro`, `mlflow_run_id`).

**Кінцеві результати** (для PhD-paper) — у Gold:
5. **`gold.al_learning_curve`** — materialiseується з `al_iteration_log` (для plot).
6. **`gold.al_efficiency_summary`** — money table (labels_to_85/90/92pct, efficiency_vs_random).
</details>

### Крок 5: Summary і "slide-ready" assets (~30 хв)

- [ ] Зведи в **3 слайди**:

**Slide 1: ERD Overview**
- Mermaid ERD з кроку 2.
- Annotation: "16 SQL tables + MLflow в ml schema; 4 schemas Medallion".
- Color code: blue=Bronze, gray=Silver immutable, green=Silver mutable (AL), orange=Gold (analytics/PhD).

**Slide 2: AL Write Path**
- Lineage diagram: `silver.al_query_batch` ← BADGE.query() ← `silver.unlabeled_pool` + `silver.review_embeddings` → oracle → `silver.labeled_pool` (MERGE) + `silver.unlabeled_pool` (DELETE) → train → `silver.al_iteration_log` (APPEND).
- Один цикл AL ітерації візуально.

**Slide 3: Scale + Mutability Table**
- Таблиця з кроку 3 (PK, partitioning, scale).
- Колонка mutability (immutable/mutable).
- Annotation: "Time Travel через `VERSION AS OF` працює на всіх Delta tables; для PhD retention = 365 days".

- [ ] Збережи assets у `experiments/day41_*.png` (або `experiments/day41_erd.svg`) — slide-ready для PhD presentation.

## 📝 Журнал спостережень

```
Дата: ____

=== Крок 1: UC design walkthrough ===
Скільки всього SQL-таблиць у phd_imdb? ____
Bronze tables: ____  Silver tables: ____  Gold tables: ____
Чи є FK constraints у Delta UC? ____ (так/ні, поясни)

=== Крок 2: ERD draft ===
Інструмент: ____ (папір / Excalidraw / Mermaid)
Скільки entities (boxes)? ____
Скільки relationships (lines)? ____
Найскладніший FK для рисування: ____ → ____

=== Крок 3: Scale analysis ===
Найбільша таблиця (rows): ____  (~____ M rows)
Найменша таблиця: ____  (~____ rows)
Скільки таблиць партиційовано? ____
Скільки використовують Liquid Clustering? ____

=== Крок 4: AL-write analysis ===
4 mutable Silver tables: ____, ____, ____, ____
3 immutable Silver tables: ____, ____, ____
AL operations: MERGE на ____, DELETE на ____, APPEND на ____, OVERWRITE на ____
Куди осідають PhD-results? ____

=== Крок 5: Slide assets ===
Slide 1 (ERD) готовий? ____
Slide 2 (AL write path) готовий? ____
Slide 3 (scale table) готовий? ____

Що несподівано: ____
Найбільший surprise: ____
Питання, що залишились: ____
```

## 🎓 PhD-зв'язок

Ця ERD — **обов'язковий слайд "Data Architecture"** у твоїй PhD-presentation. Конкретні positions:

- **Slide "Data Schema":** ERD з viduality 16 таблиць. Reviewer одразу бачить **structure**, без потреби читати код.
- **Slide "AL Write Path":** показує **mutable vs immutable** boundaries. Reviewer розуміє, що тестова метрика fair (test_set immutable), а AL вплив локалізований (mutable Silver-таблиці).
- **Slide "Reproducibility":** annotate ERD з "Delta `VERSION AS OF` enabled на всіх таблицях" → **architectural guarantee** of reproducibility.
- **Slide "Scale":** показує що pipeline працює на 50K (prototype) і 500K (production) без перебудови — це **scalability claim** твоєї роботи.

**Defense-question preview:**
- "Скільки таблиць у вашому Lakehouse?" → 16 SQL + MLflow ressources.
- "Куди AL пише?" → 4 mutable Silver-таблиці: `labeled_pool` (MERGE), `unlabeled_pool` (DELETE), `al_query_batch` (OVERWRITE), `al_iteration_log` (APPEND).
- "Чи можна зламати test_set випадково?" → Ні, він immutable після Silver init; UC ACL + Delta append-only design гарантують.
- "Найбільша таблиця pipeline?" → `bronze.raw_ratings` ~30M (метадані фільмів) або `bronze.raw_reviews` ~500K (Kaggle варіант).

**Critical caveat:** ERD у paper — це **simplified view**; повний schema design — у supplementary material (`databricks-final/03_unity-catalog-design.md` як appendix). Reviewer не читатиме 16 таблиць по одній — він читатиме diagram.

## ❓ Контрольні питання після проєкту

1. Скільки **всього SQL-таблиць** у нашому UC catalog `phd_imdb`?
2. Яка таблиця **найбільша** (rows)? Чому?
3. Куди **AL пише** на кожній ітерації? Перерахуй 4 mutable таблиці і їхні operations.
4. Які таблиці **immutable** після Silver init? Чому це критично для PhD reproducibility?
5. Через `VERSION AS OF` — яку таблицю найважливіше зберегти у Time Travel range 365 днів? Чому?

<details>
<summary>Очікувані відповіді</summary>

1. **16 SQL-таблиць:** 4 bronze + 7 silver + 5 gold (+ ML schema, що керується MLflow окремо).

2. **`bronze.raw_ratings`** — ~30M рядків (метадані всіх фільмів IMDb). Альтернатива на повноцінних датасетах: `bronze.raw_reviews` ~500K (Kaggle варіант) або 8.7M (enterprise). Найбільша **поточного експерименту** — раз-від-разу `bronze.raw_reviews`, бо ratings — read-only метадані.

3. **4 AL-write таблиці:**
   - `silver.al_query_batch` — **OVERWRITE** (кожен новий batch).
   - `silver.labeled_pool` — **MERGE INTO ON review_id WHEN NOT MATCHED INSERT** (idempotent, no duplicates).
   - `silver.unlabeled_pool` — **DELETE WHERE review_id IN batch**.
   - `silver.al_iteration_log` — **APPEND** (per iteration metrics).

4. **Immutable Silver:** `cleaned_reviews`, `review_embeddings`, `test_set`. **Чому критично:**
   - `cleaned_reviews` immutable → всі стратегії читають однаковий очищений датасет (fair comparison).
   - `review_embeddings` immutable → SBERT-features однакові для BADGE і Random (інакше неможливо порівнювати).
   - `test_set` immutable → тестова метрика fair (інакше "shifted test" атака на reviewer-defense).

5. **`silver.labeled_pool`** — найважливіша для Time Travel, бо: (а) reviewer питає "як виглядав labeled set на ітерації 14 для BADGE seed 42?" — `VERSION AS OF 14`; (б) це **mutable** Delta з повним versioning; (в) без неї відтворити **точний state AL** на ітерації N неможливо. Якщо VACUUM з default retention 7 днів видалить старі версії — defense через 6 місяців неможлива. Saggesство встановити `delta.deletedFileRetentionDuration = interval 365 days` одразу при `CREATE TABLE`.
</details>

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 37 (Medallion), Day 38 (Delta), Day 39 (Unity Catalog), Day 40 (Auto Loader) — повна Phase 5a foundation; Day 14 (Oracle) — як симульований oracle взаємодіє з `cleaned_reviews.sentiment_label`; Day 33 (label efficiency) — куди в Gold лягає кінцева PhD-метрика.
- 🔜 **Розвивається у:** Day 42 (`42_review_stats_databricks.md`) — review Phase 4 (Stats Days 32-36) + Phase 5a (Databricks Days 37-41).
- 🎓 **PhD-зв'язок:** ERD — **обов'язковий слайд "Data Architecture"** PhD-presentation. У `databricks-final/03_unity-catalog-design.md` — повний reference. У paper'і — diagram у Methods section, схема в supplementary. Reviewer бачить: **commercial-grade data platform** з 16 структурованих таблиць, не "ad hoc Python script" — це credibility-signal для PhD claims.
