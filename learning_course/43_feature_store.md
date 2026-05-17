# День 43: Databricks Feature Store — SBERT-ембедінги як reusable features

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 42, Review Stats+Databricks):** які 4 mutable Silver-таблиці у Medallion? Що означає money table для PhD?
2. **З 6 тижнів тому (Day 3, SBERT):** яка модель і яка розмірність вектора? Чому SBERT, а не TF-IDF?
3. **З 4 тижнів тому (Day 13, AL loop):** скільки разів за повний AL run модель читає embeddings (приблизно)?
4. **З 1 тижня тому (Day 39, Unity Catalog):** як виглядає 3-level namespace для нашого проєкту?

<details>
<summary>Відповіді</summary>
1. Mutable Silver: `labeled_pool`, `unlabeled_pool`, `al_query_batch`, `al_iteration_log`. Money table — фінальна агрегована PhD-таблиця для defense (`gold.al_efficiency_summary` з `labels_to_85pct`, `efficiency_vs_random`).
2. `sentence-transformers/all-mpnet-base-v2`, 768-dim. SBERT дає dense semantic vectors; TF-IDF не розуміє семантики ("жахливо" і "відстій" — різні слова, однакове значення).
3. ~22 ітерації × ~2 фази читання (training + scoring unlabeled pool) = ~44 проходи по embeddings за один AL run. Якщо стратегій 3 — ~130 проходів.
4. `phd_imdb.silver.review_embeddings` — catalog `phd_imdb`, schema `silver`, table `review_embeddings`.
</details>

> 🎯 **TL;DR:** Databricks Feature Store — спеціалізована БД для ML-фічей з PK lookup, lineage tracking і metadata. SBERT-ембедінги обчислюються **один раз** (2–3 год на GPU) і потім читаються **усіма AL-стратегіями** з одного джерела через `fs.read_table()`. Без Feature Store кожна стратегія/ітерація переобчислювала б ембедінги — це коштує годин GPU і доларів.

## ✨ Aha-moment
**Уяви, що AL run триває 4 години і робить 22 ітерації.** Кожна ітерація читає SBERT embeddings: один раз для training, один раз для scoring unlabeled pool. **Без Feature Store** ти переобчислюєш embeddings 22 × 2 = 44 рази × 3 стратегії = **132 рази** за повний експеримент. На 50K рецензій × 30 хв GPU = **66 годин GPU-часу витрачено даремно**. З Feature Store — **1 раз 30 хв** і потім тільки lookup за `review_id` (мілісекунди).

**Глибший aha:** Feature Store — це не просто "кеш файлу". Це **версіонована, lineage-aware таблиця**, яка гарантує: BADGE і Random бачили **байт-у-байт ідентичні embeddings**. Це **архітектурний доказ** для reviewer 2 на захисті: "Як ви гарантуєте, що стратегії порівнювались на однакових features?" → "Усі читали `phd_imdb.silver.review_embeddings` version N через Feature Store API; lineage у UC підтверджує".

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти варив **суп з фрикадельками** для трьох гостей: Аня, Богдан, Влад. Фрикадельки — це довго: пів дня. Якщо для кожного гостя варити окремі — день згорить.

Розумна мама робить так: один раз варить **велику каструлю фрикадельок** (це наш SBERT) і ставить її в холодильник з пайчатою "фрикадельки v1, дата X, рецепт Y". Кожен гість приходить → відкриває холодильник → бере фрикадельки → кидає у свою тарілку супу. Усі їдять **однакові** фрикадельки.

**Feature Store** — це той самий холодильник для ML-фічей. **SBERT-вектори** — це фрикадельки. Замість того, щоб кожна AL-стратегія (BADGE, Entropy, Random) робила свої фрикадельки, **усі читають з одного холодильника**. На пайчаті — рецепт (`model_version=all-mpnet-base-v2`), дата (`_generated_timestamp`) і **штрих-код** (`review_id` PK).

> 💡 **Аналогія:** Feature Store = розумна полиця у холодильнику з підписами "які фрикадельки коли зробили, з якого м'яса, для якого супу". Без неї кожен раз варимо заново → втрачаємо години + не впевнені, що фрикадельки однакові.

## 📚 Розгортаємо тему

### Чому Feature Store, а не "просто Delta таблиця"

Можна спитати: "Я ж можу зберегти `silver.review_embeddings` як звичайну Delta таблицю, JOIN з `labeled_pool` за `review_id` — навіщо окремий API?"

Можна. Але Feature Store додає **4 речі поверх Delta**:

1. **Метаdata-реєстр** — кожна feature table зареєстрована з описом, owner, версією моделі-генератора (`model_version='all-mpnet-base-v2'`). Це **дискаверабельність**: інший дослідник у твоїй лабі шукає "embeddings для IMDb" → знаходить твою таблицю через UI.
2. **Point-in-time lookups** — для streaming/online use cases (про це нижче). Точно знаєш, які features були доступні в момент `T`.
3. **Lineage automatically tracked** — Unity Catalog (Day 39) автоматично записує: "Model X тренована з features Y version Z". Reviewer 2 запитує "які features використала ваша champion model?" — одне SQL-питання у `system.access`.
4. **Online store integration** — для real-time inference (наш PhD цього не потребує, але важливо знати: Feature Store **може** servити features через Redis/Cassandra з millisecond latency).

### Offline vs Online Store

| Аспект | Offline Store | Online Store |
|---|---|---|
| Backend | Delta Lake (S3/ADLS) | Redis / Cassandra / DynamoDB |
| Latency | Секунди (Spark JOIN) | <10 ms (key-value lookup) |
| Use case | Batch training, batch inference | Real-time serving (web API) |
| Розмір | Терабайти | Мегабайти-гігабайти |
| Cost | Дешево | Дорого |
| **Наш PhD** | **YES — використовуємо** | NO — не потрібно для batch AL |

**Для PhD:** **тільки offline store**. Наш AL — це batch-training raз на 30 хв, нам не потрібен real-time serving. Якщо завтра захочеш зробити Streamlit app з real-time sentiment → тоді промоут embeddings у online store.

### Feature Store API — 5 ключових операцій

```python
from databricks.feature_engineering import FeatureEngineeringClient
fe = FeatureEngineeringClient()

# 1. CREATE — реєструємо нову feature table
fe.create_table(
    name="phd_imdb.silver.review_embeddings",
    primary_keys=["review_id"],
    df=embeddings_df,   # Spark DataFrame з review_id + embedding (768-dim array)
    description="SBERT all-mpnet-base-v2 embeddings of cleaned IMDb reviews",
    tags={"model_version": "all-mpnet-base-v2", "dim": "768"},
)

# 2. WRITE — оновити (idempotent)
fe.write_table(
    name="phd_imdb.silver.review_embeddings",
    df=new_embeddings_df,
    mode="merge",   # або 'overwrite'
)

# 3. READ — забрати features для batch (наш AL use-case)
embeddings_df = fe.read_table(name="phd_imdb.silver.review_embeddings")

# 4. LOOKUP — забрати features для тренування з JOIN на labels
from databricks.feature_engineering import FeatureLookup
training_set = fe.create_training_set(
    df=labeled_pool_df,                    # `review_id`, `sentiment_label`
    feature_lookups=[FeatureLookup(
        table_name="phd_imdb.silver.review_embeddings",
        feature_names=["embedding"],
        lookup_key="review_id",
    )],
    label="sentiment_label",
)
training_df = training_set.load_df()       # ← готовий df: review_id, embedding, sentiment_label

# 5. LOG model — модель прив'язана до features (lineage)
fe.log_model(
    model=trained_model,
    artifact_path="distilbert_al_iter_15",
    flavor=mlflow.pytorch,
    training_set=training_set,             # ← Feature Store знає, які features використала модель
    registered_model_name="phd_imdb_sentiment_badge",
)
```

**Чому `log_model` через `fe`, а не `mlflow.pytorch.log_model`:** Feature Store-aware logging **автоматично додає features до lineage**. Через 6 місяців ти питаєш "які features використовувала модель v15?" — одне SQL до `system.access.column_lineage`, без розкопок коду.

### Schema нашої таблиці

```
phd_imdb.silver.review_embeddings
├── review_id         STRING        PK  (FK на silver.cleaned_reviews)
├── embedding         ARRAY<FLOAT>  768-dim (mpnet-base-v2 output)
├── model_version     STRING        "all-mpnet-base-v2"
└── _generated_timestamp TIMESTAMP   когда обчислено
```

**Properties:**
- Storage: Delta Lake, Liquid Clustering by `review_id` (швидкий PK lookup без ZORDER manual)
- Scale: 50K → 500K рядків
- Disk: ~150 MB (50K × 768 × 4 байт = 150 MB) → ~1.5 GB на 500K
- **Idempotent generation:** якщо count(embeddings) == count(cleaned_reviews) → skip step (Day 40, Auto Loader pattern)

### Як цим користуються 3 AL-стратегії

```
silver.review_embeddings  ← ОДИН раз обчислено (2-3 год GPU на 500K)
        │
        ├── Strategy: BADGE
        │     ├── Iter 1: fe.read_table() → JOIN labeled_pool → train DistilBERT
        │     ├── Iter 1: fe.read_table() → score unlabeled → pick top-200
        │     ├── Iter 2: fe.read_table() → JOIN updated labeled_pool → train
        │     └── ... (× 22 iterations)
        │
        ├── Strategy: Entropy
        │     └── ... (читає той самий feature store)
        │
        └── Strategy: Random
              └── ... (теж той самий feature store)
```

**Точка економії:** 1 × 30 хв GPU замість 132 × 30 хв = **66 годин GPU зекономлено** на повному експерименті.

### Feature lineage — graph-доказ для defense

Unity Catalog автоматично треком:

```
silver.cleaned_reviews
    └→ silver.review_embeddings (computed via all-mpnet-base-v2)
            ├→ MLflow Run #1 (BADGE iter 1) → Model badge_v1
            ├→ MLflow Run #2 (BADGE iter 2) → Model badge_v2
            ├→ MLflow Run #N (Random iter N) → Model random_vN
            └→ ...
```

**SQL для defense:**
```sql
SELECT source_table_full_name, target_table_full_name, created_at
FROM system.access.table_lineage
WHERE source_table_full_name = 'phd_imdb.silver.review_embeddings'
ORDER BY created_at;
```
→ Один результат із 67+ рядків (22 iter × 3 strategies + champion). Reviewer 2 **бачить структуру**, без копання у коді.

### Pitfalls Feature Store

- **Перезаписати feature table в середині експерименту.** **НІ.** Якщо ти зміниш `embedding` для review_id=X на iter 12 (з якоїсь причини), Random-baseline, який ще не запустився, побачить інший вектор. Comparison поломано. Виправлення: створити **нову версію** (`v2` суфікс) і явно обрати у новому експерименті.
- **Не реєструвати `model_version`.** Через рік не зрозумієш, який SBERT обчислював. Завжди клади `tags={"model_version": "all-mpnet-base-v2"}`.
- **Робити OVERWRITE при оновленні.** OVERWRITE губить історію Delta. Робити `mode="merge"` — і нові `review_id` додаються, старі не торкаються (idempotent).
- **Скіпати `log_model(training_set=...)`.** Без цього lineage між моделлю і features не з'являється. Reviewer 2 не зможе perevirit.
- **Покладатися на online store для PhD.** Online store коштує дорого (Redis = $0.10/год × 24 × 30 = $72/міс). Для batch-AL — лиш offline.

## 🔑 Ключові факти
- 📌 **Feature Store = реєстр ML-фічей** з PK lookup, metadata, lineage поверх Delta.
- 📌 **Один раз обчислити, багато разів читати:** SBERT 2–3 год → 132+ читань без перерахунку.
- 📌 **5 операцій:** `create_table`, `write_table`, `read_table`, `create_training_set` (з `FeatureLookup`), `log_model`.
- 📌 **Offline (Delta) vs Online (Redis):** наш PhD — тільки offline.
- 📌 **PK обов'язково:** `review_id` для нашої таблиці; FS API на ньому будує lookups.
- 📌 **Idempotent:** count check before re-compute (`if count(embeddings) == count(cleaned_reviews): skip`).
- 📌 **Lineage automatic:** UC треком "model X використала feature Y" — defense-критично.
- 📌 **`log_model(training_set=...)` обов'язково** — інакше features-to-model link зникає.
- 📌 **Tags для версіонування:** `{"model_version": "all-mpnet-base-v2", "dim": "768"}`.
- 📌 **Liquid Clustering by review_id** — швидкий PK lookup без manual ZORDER.

## 💻 Покажи в коді

**Файл:** `databricks-final/02_architecture.md` — секція "Process 2: Feature Engineering" (рядки 95–108) + "Feature Store" (рядки 177–183).

Цитата з документа:
> Модель: `sentence-transformers/all-mpnet-base-v2`
> Розмірність: 768 вимірів на рецензію
> Цей крок займає 2–3 години на GPU-кластері (g4dn.2xlarge)
> Після генерації — реєструється у **Databricks Feature Store** як `phd_imdb.silver.review_embeddings`
> Idempotent: якщо таблиця вже існує і повна — крок пропускається

**Minimal viable Feature Store flow** для нашого AL pipeline:

```python
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
import mlflow

fe = FeatureEngineeringClient()

# === Один раз: generation + registration ===
embeddings_df = compute_sbert(cleaned_reviews_df)  # ~3 год на GPU
fe.create_table(
    name="phd_imdb.silver.review_embeddings",
    primary_keys=["review_id"],
    df=embeddings_df,
    description="SBERT all-mpnet-base-v2 embeddings",
    tags={"model_version": "all-mpnet-base-v2", "dim": "768"},
)

# === Кожна AL-ітерація: lookup для training ===
training_set = fe.create_training_set(
    df=labeled_pool_df.filter(f"strategy = '{strategy}'"),
    feature_lookups=[FeatureLookup(
        table_name="phd_imdb.silver.review_embeddings",
        feature_names=["embedding"],
        lookup_key="review_id",
    )],
    label="sentiment_label",
)
train_df = training_set.load_df()

with mlflow.start_run() as run:
    model = train_distilbert(train_df)
    fe.log_model(model=model, artifact_path="model",
                 flavor=mlflow.pytorch, training_set=training_set,
                 registered_model_name=f"phd_imdb_sentiment_{strategy}")
```

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Перерахуй 5 API-операцій Feature Store і запиши, в якій фазі нашого pipeline кожна викликається (один раз / кожна ітерація).
2. **Завдання 2.** Чому ми використовуємо `mode="merge"` а не `mode="overwrite"` при `write_table`?
3. **Завдання 3.** Якби AL stratejií було 3, а ітерацій 22, скільки разів обчислюються SBERT-вектори **без** Feature Store і **з** Feature Store?
4. **Завдання 4.** Що зберігається у `tags={"model_version": ...}`? Що буде на захисті, якщо там написано `"unknown"`?

<details>
<summary>Відповіді</summary>
1. `create_table` (один раз, при першій generation), `write_table` (rare; коли датасет розширюється або модель update), `read_table` (кожна AL-ітерація для scoring unlabeled), `create_training_set` + `FeatureLookup` (кожна AL-ітерація для тренування), `log_model` (кожна AL-ітерація при логуванні моделі).
2. `merge` — idempotent: нові `review_id` додаються, існуючі не зачіпаються. `overwrite` — губить історію Delta (хоча Time Travel рятує). При scaling датасету з 50K → 500K — `merge` пропускає 50K вже обчислених, додає 450K нових.
3. **Без FS:** 3 × 22 × 2 (train + score) = **132 рази** (66 годин GPU при 30 хв на проход). **З FS:** **1 раз** (30 хв–3 год залежно від розміру) + 132 lookups (мілісекунди кожен).
4. `model_version` — назва SBERT-моделі що обчислила embeddings (`all-mpnet-base-v2`). На захисті reviewer питає: "Який кодувальник?" → ти показуєш tag. Якщо `"unknown"` — ти не зможеш відтворити embeddings через рік (auch нова версія `all-mpnet-base-v3` дасть інші вектори).
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному PhD-supervisor-у (~3 хв):
- Що таке Feature Store і чим відрізняється від звичайної Delta таблиці.
- Чому SBERT-embeddings — ідеальний кандидат для Feature Store у нашому AL.
- 5 API-операцій (`create_table`, `write_table`, `read_table`, `create_training_set`, `log_model`).
- Як FS гарантує reproducibility між стратегіями ("BADGE і Random читали ідентичні вектори").
- Чому **тільки offline store** для PhD.

Критерій успіху: ти кажеш "Один раз обчислити, багато разів читати — економія 66 годин GPU" і "lineage automatic через `log_model(training_set=...)`" без підглядання.

## ❓ Самоперевірка
1. Що таке primary key у нашій feature table? Чому саме він?
2. Що буде, якщо посеред експерименту хтось OVERWRITE embeddings новою моделлю?
3. Як автоматично перевірити, чи треба перегенеровувати embeddings (idempotency)?
4. Чому `log_model` через `fe.log_model`, а не `mlflow.pytorch.log_model`?
5. Скільки коштує "забути" Feature Store і обчислювати embeddings кожну ітерацію (50K, 3 стратегії, 22 ітер)?

<details>
<summary>Відповіді</summary>
1. **`review_id`** — він унікальний у `silver.cleaned_reviews` і використовується як join-key між labels (`labeled_pool`) і features (`review_embeddings`). PK дає швидкий lookup через Liquid Clustering.
2. **Розрив reproducibility:** runs, що стартували до overwrite, бачили old embeddings; runs, що стартували після — new. **Comparison BADGE vs Random стає невалідним**, якщо вони ловили різні версії. Виправлення: ніколи не overwrite, завжди нова версія (`review_embeddings_v2`).
3. `count(silver.cleaned_reviews) == count(silver.review_embeddings)` → skip generation. Або через `mode="merge"` + перевірка `model_version` tag. Idempotent pattern з Day 40 (Auto Loader).
4. Бо `fe.log_model` **автоматично прив'язує training_set до моделі у lineage**. UC бачить: "Model badge_v15 тренована з features review_embeddings version 0". Без цього reviewer не зможе встановити зв'язок.
5. 132 × 30 хв = 66 год GPU × ~$2/год = **~$132 даремно витрачено** + 66 годин зайвого часу. Для повного експерименту (~$99 budget) — це **134% over budget**.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке Databricks Feature Store? | Реєстр ML-фічей з PK lookup, metadata, lineage поверх Delta Lake. |
| Чому Feature Store, а не звичайна Delta? | Discoverability + lineage + point-in-time + online integration. |
| Offline vs Online Store? | Offline = Delta (batch, наш PhD); Online = Redis (real-time serving, не для PhD). |
| Як називається наша feature table? | `phd_imdb.silver.review_embeddings`. |
| Primary key? | `review_id` (FK на `silver.cleaned_reviews`). |
| Розмірність embedding? | 768 (SBERT `all-mpnet-base-v2`). |
| 5 ключових API? | `create_table`, `write_table`, `read_table`, `create_training_set` + `FeatureLookup`, `log_model`. |
| Як AL читає features для training? | `fe.create_training_set(df, [FeatureLookup(...)], label).load_df()`. |
| Чому `fe.log_model`, а не звичайний MLflow? | Автоматичне прив'язує training_set до моделі у lineage. |
| Idempotency check? | `count(embeddings) == count(cleaned_reviews)` → skip generation. |
| Скільки часу заощаджує FS на повному експерименті? | ~66 годин GPU (132 → 1 generation). |
| Tags обов'язкові? | `model_version` (`"all-mpnet-base-v2"`) + `dim` — для defense reproducibility. |
| `mode="merge"` vs `"overwrite"`? | Merge = idempotent (нові PK додаються); Overwrite = губить історію. |
| Storage у нашому проєкті? | Delta Lake + Liquid Clustering by `review_id`. |
| Файл архітектури? | `databricks-final/02_architecture.md`, section "Feature Store" (рядки 177-183). |

## 📖 Ключова література
- **Databricks (2024)** "Feature Engineering on Databricks" — офіційна документація. URL: `https://docs.databricks.com/machine-learning/feature-store/`.
- **Hopsworks Team (2022)** "Feature Stores for ML" — Hopsworks book, comprehensive feature store design patterns.
- **Reis, F. et al. (2022)** "The MLOps Feature Store Reference Architecture" — Apply Conf'22.
- **Uber Engineering (2017)** "Michelangelo: Uber's Machine Learning Platform" — перший industrial feature store; концепція.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Чи варто було використати Feature Store для embeddings? Що буде без неї?"
   **Як відповідати:** "Так — це **architectural prerequisite** для fair comparison між AL-стратегіями. Без FS BADGE і Random могли б випадково отримати **різні embeddings** (наприклад, якщо SBERT model оновили посеред експерименту, або хтось перегенерував через timezone bug). FS гарантує **single source of truth**: `phd_imdb.silver.review_embeddings` version 0, model_version tag = `all-mpnet-base-v2`, lineage tracked. Конкретно для **economy**: SBERT generation = 30 хв на 50K, 3 год на 500K; без FS — 132 повторні generations за 3 стратегії × 22 ітерації × 2 фази = ~66 годин GPU = ~$132 даремно. **З FS — один раз. Це не оптимізація, це reproducibility-guarantee**."

2. **Питання комісії:** "Як Feature Store підтримує lineage до моделі?"
   **Як відповідати:** "Через `fe.log_model(training_set=...)` замість звичайного `mlflow.log_model`. Це автоматично записує у Unity Catalog: 'Model X version V тренована з feature table Y version W'. Reviewer може запитати `SELECT * FROM system.access.column_lineage WHERE target = 'phd_imdb_sentiment_badge'` — отримує граф з features до moделей. Для PhD це **архітектурний доказ** Methods section: будь-який реультат можна простежити до точного state ембедінгів. Альтернатива — manual logging `mlflow.log_param('feature_table_version', V)`, але це fragile (можна забути). FS API робить це автоматично."

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 3 (`03_sbert_sentence_embeddings.md`) — SBERT модель і 768-dim вектори; Day 13 (`13_pool_based_al_loop.md`) — AL loop, що читає embeddings 132 рази; Day 37 (`37_medallion_architecture.md`) — Silver Layer Feature Engineering; Day 39 (`39_unity_catalog.md`) — lineage tracking; Day 40 (`40_auto_loader.md`) — idempotent generation pattern.
- 🔜 **Розвивається у:** Day 44 (`44_mlflow.md`) — MLflow прив'язує models до Feature Store через `fe.log_model`; Day 45 (`45_databricks_workflows.md`) — Workflow Task "silver_embeddings" (idempotent) + AL iteration читає FS; Day 47 (`47_project_cost_repro.md`) — Feature Store як reproducibility checkpoint.
- 🎓 **PhD-зв'язок:** Feature Store = **architectural доказ**, що embeddings ідентичні між експериментами. Слайд "Reproducibility Architecture" має містити: "All 3 AL strategies read from `phd_imdb.silver.review_embeddings` (Feature Store, model_version `all-mpnet-base-v2`, immutable, Delta version 0). Lineage tracked via Unity Catalog." Reviewer 2 більше не питає "чи однакові features?" — це **візуально показано**.
