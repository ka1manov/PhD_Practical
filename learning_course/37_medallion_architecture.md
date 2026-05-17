# День 37: Medallion Architecture — 4 шари даних + AL у Silver-ML interface

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 36, Comparison Analysis):** яка метрика "money number" для PhD-abstract — AULC чи label efficiency? Чому?
2. **З тижня тому (Day 31, Review-3):** які 6 failure modes AL? Хто катастрофічно програє Random на AGNews за AULC?
3. **З 5 тижнів тому (Day 14, Oracle):** яка різниця real vs simulated oracle? Чому simulated підходить для PhD-reproducibility?
4. **З 5 тижнів тому (Day 1, IMDb):** яка задача — 2-class чи 3-class? Як rating мапиться у `sentiment_label`?

<details>
<summary>Відповіді</summary>
1. **Label efficiency** — у Abstract і Table 1 ("BADGE 10× за Random"). AULC — формальне доповнення у Results section (інтегральне число для трендів curves).
2. 6 failure modes: cold-start, poor calibration, redundancy, noisy oracle, distribution shift, model transfer. Катастрофічно програють на AGNews: BALD (0.591), QBC (0.709), CoreSet (0.776) — усі нижче Random (0.796).
3. Real: людина-анотатор, повільно, дорого, noisy, неdeterministic. Simulated: rating з датасету → sentiment_label через детерміністичну функцію → reproducible, безкоштовно, **deterministic** = ключ для PhD.
4. 3-class (Kaggle варіант) або binary (Stanford). Mapping: rating 1–4 → negative; 5–6 → neutral; 7–10 → positive. Це і є "прихований ground truth", що oracle returns.
</details>

> 🎯 **TL;DR:** Medallion architecture = 4 шари даних з зростаючою якістю: **Bronze** (raw immutable) → **Silver** (cleaned + features) → **ML** (Feature Store + MLflow runs) → **Gold** (агрегати для BI/PhD). Active Learning живе у **Silver-ML interface** — Bronze/Silver незмінні, AL змінює тільки "що лейблити" через `labeled_pool` ⇄ `unlabeled_pool`. Тому будь-яка нова AL-стратегія додається без перебудови pipeline.

## ✨ Aha-moment
AL у Medallion — це **не зміна архітектури**, це **додатковий feedback-шлях**: `Silver → AL query → Oracle → Silver.labeled_pool → ML.train → ...`. Bronze залишається raw, Silver.cleaned_reviews — immutable після першого build; AL лише оновлює дві **mutable** silver-таблиці: `labeled_pool` (++) і `unlabeled_pool` (−−). **Це означає: у твоєму PhD-paper'і ти можеш міняти BADGE на BALD без переробки Bronze/Gold** — тільки `silver.al_iteration_log` і MLflow runs відрізнятимуться.

## 🧒 Пояснення «як для 10-річного»

Уяви: у тебе **фабрика рафінаду**, що робить цукор з буряків. У ній **4 цехи**:

1. **Цех Bronze (склад буряків):** сюди привозять брудні буряки прямо з поля. Землю не змиваємо, листя не зрізаємо — зберігаємо як є. Якщо щось зламається у наступних цехах, ми завжди можемо повернутися сюди й перепочати.

2. **Цех Silver (очищення):** буряки миють, зрізають листя, перевіряють якість. Зіпсовані відкладають в окремий бак (`quarantine`). Тут же — **експерт-дегустатор** (Active Learning), що відбирає буряки, які найкорисніше скуштувати для калібровки солодомера (моделі).

3. **Цех ML (виробництво):** з очищених буряків роблять цукор (тренують модель). Кожна партія цукру (`MLflow run`) має паспорт: рецепт, час, температура, оцінка якості.

4. **Цех Gold (упаковка):** готовий цукор фасують у пачки для магазинів (бізнес-агрегати: "скільки солодких фільмів у комедіях?", "як росла точність моделі по ітераціях?").

**Active Learning** — це не окремий цех, а **спеціаліст у Silver**, що каже "ось ці 20 буряків коштує скуштувати наступним". Bronze не торкається. Gold отримує готовий продукт. Між Silver і ML — петля зворотного зв'язку.

> 💡 **Аналогія:** Bronze = сирий продукт; Silver = напівфабрикат + AL-експерт; ML = виробництво; Gold = упаковка для клієнтів. Active Learning живе у Silver-цеху і взаємодіє з ML — не з Bronze, не з Gold.

## 📚 Розгортаємо тему

### Чому це важливо
Без структурованої архітектури твій PhD-pipeline перетворюється на "spaghetti": сирі дані змішані з features, results записуються поряд з raw, повторити експеримент через 6 місяців неможливо. **Medallion** (Databricks-стандарт, але концепція універсальна — Lakehouse design pattern) дає чітку **layer separation**:

- **Reviewer 2:** "Як ви гарантуєте, що Random baseline і BADGE користувалися ОДНАКОВИМИ даними?" → Bronze/Silver обидва читали — ідентичні. Silver.test_set фіксований через Delta freeze.
- **Defense:** "Чи можна відтворити ваш експеримент?" → так, у Bronze є raw + metadata; Silver має фіксовану версію test_set; ML logs MLflow.

Medallion — **обов'язковий слайд "Data Architecture"** твоєї презентації.

### Bronze Layer — "цифрова копія джерела"

**Принцип:** raw, immutable, append-only.

Таблиці у нашому проєкті (з `databricks-final/02_architecture.md`):

| Таблиця | Поля | Обсяг (Stanford → Kaggle) |
|---|---|---|
| `bronze.raw_reviews` | `review_id`, `movie_id`, `review_text`, `rating`, `review_date`, votes, metadata | 50K → 500K |
| `bronze.raw_movies` | `movie_id`, `title`, `year`, `genres`, runtime, country | ~500K |
| `bronze.raw_ratings` | `movie_id`, `avg_rating`, `vote_count` | ~30M |
| `bronze.quarantine` | `raw_data`, `source_table`, `error_reason` | rejected rows |

**Чому append-only?** Будь-яка mutation Bronze ламає reproducibility. Якщо знайдено помилку у трансформації — виправляють у Silver, **не у Bronze**. Bronze = "ground truth джерела".

**Metadata поля:** до кожного рядка додаються `_ingestion_timestamp`, `_source_file`, `_batch_id` — це **provenance** для defense ("звідки прийшов кожен рядок?").

### Silver Layer — серце pipeline

**Принцип:** cleaned, deduplicated, with features. Тут живе AL.

**Три великих процеси:**

1. **Очищення** — `silver.cleaned_reviews`: HTML-видалення, lowercase, dedup, `word_count`, **похідна колонка `sentiment_label`** (rating → клас, прихований ground truth).
2. **Feature Engineering** — `silver.review_embeddings`: SBERT-вектори (768-dim), обчислюється **один раз** (2-3 год на GPU), реєструється у Feature Store. Idempotent.
3. **AL split**: `silver.test_set` (20%, fixed), `silver.labeled_pool` (start 500), `silver.unlabeled_pool` (80% − seed).

**AL-state таблиці (mutable):**
- `silver.labeled_pool` ← MERGE INTO кожної ітерації
- `silver.unlabeled_pool` ← DELETE WHERE кожної ітерації
- `silver.al_query_batch` ← OVERWRITE кожної ітерації
- `silver.al_iteration_log` ← APPEND кожної ітерації × стратегії

Що **immutable** у Silver: `cleaned_reviews`, `review_embeddings`, `test_set`. Що **mutable**: AL-стан. Це **ключова architectural property** — AL змінює "що лейблити", не "які дані".

### ML Layer — MLflow + Feature Store + Inference

**Принцип:** ML experiment management, model registry.

Складники:
- **MLflow Experiment** на стратегію: `imdb_al_sentiment_{badge,entropy,random,...}`
- **MLflow Run** на ітерацію: logs params, metrics, artifacts (confusion matrix, learning curve checkpoint, model weights)
- **Model Registry**: stages `None → Staging → Production → Archived`
- **Feature Store**: `silver.review_embeddings` як features з PK `review_id` — reuse без перерахунку
- **Batch Inference**: Pandas UDF, output → `gold.review_sentiment`

### Gold Layer — бізнес-агрегати + PhD-таблиці

**Принцип:** read-only для аналітиків, дослідників, dashboards.

| Таблиця | Призначення |
|---|---|
| `gold.review_sentiment` | Всі рецензії + prediction моделі |
| `gold.movie_sentiment_profile` | Агрегат на фільм (positive/negative ratio, top reviews) |
| `gold.genre_sentiment_matrix` | Жанр × тональність |
| **`gold.al_learning_curve`** | **PhD-таблиця**: strategy × iteration × labels × F1 |
| **`gold.al_efficiency_summary`** | **PhD-таблиця**: labels_to_85/90/92%, efficiency vs Random |

### Mermaid діаграма Medallion

```
┌──────────────────────────────────────────────────────────────┐
│                         BRONZE Layer                          │
│  raw_reviews | raw_movies | raw_ratings | quarantine          │
│  immutable, append-only, Auto Loader ingestion                │
└────────────────────────────┬──────────────────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                         SILVER Layer                          │
│  cleaned_reviews (immutable) + review_embeddings (Feature Store) │
│  test_set (frozen) + AL-state (mutable):                      │
│  ┌─────────────────────────────────────┐                     │
│  │  labeled_pool ⇄ unlabeled_pool       │                     │
│  │       ↑              ↓               │                     │
│  │  oracle ←─── al_query_batch          │                     │
│  │  al_iteration_log (append)           │                     │
│  └─────────────────────────────────────┘                     │
└────────────────────────────┬──────────────────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                          ML Layer                             │
│  MLflow Experiments (per strategy) → Runs (per iteration)     │
│  Feature Store lookup → DistilBERT fine-tune → Model Registry │
│  Champion → Batch Inference (Pandas UDF)                      │
└────────────────────────────┬──────────────────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                         GOLD Layer                            │
│  review_sentiment | movie_sentiment_profile | genre_matrix    │
│  al_learning_curve | al_efficiency_summary  ←  PhD-tables    │
└──────────────────────────────────────────────────────────────┘
```

**SVG-діаграма у репо:** `databricks-final/diagrams/00-overview.svg` — посилання у paper'і.

### Де AL "вписується"

AL — це **не окремий шар**, а **feedback-петля між Silver і ML**:

```
Silver.unlabeled_pool ──[strategy.query()]──→ Silver.al_query_batch
                                                    │
                                                    ▼
                                              Oracle (sim.)
                                                    │
                                                    ▼
Silver.labeled_pool ←[MERGE INTO]── (review_id, sentiment_label)
        │                                           │
        ▼                                           ▼
ML.train (DistilBERT) ──→ MLflow Run ──→ Silver.al_iteration_log
        │
        └──[predict on unlabeled]──→ наступний query()
```

**Що це означає architecturally:**
- Bronze не торкається AL — він однаковий для всіх стратегій.
- Silver.cleaned_reviews і Silver.review_embeddings — теж однакові.
- Тільки `labeled_pool`, `unlabeled_pool`, `al_query_batch`, `al_iteration_log` — strategy-specific.
- Gold — теж однаковий по структурі, але різні MLflow runs дадуть різні `predicted_sentiment` для одних і тих самих рецензій.

### Чому Delta Lake як основа

Medallion **сам по собі** — концепція, не технологія. Реалізувати можна на parquet, ORC, навіть CSV. **Чому Delta?** (детально — Day 38):

- **ACID-транзакції:** AL-write у `labeled_pool` під час inference read не падає.
- **MERGE INTO:** атомарне додавання нових лейблів без duplicates.
- **Time Travel:** `VERSION AS OF n` — відтворити стан Silver на ітерацію `n`.
- **Change Data Feed:** відстежити "які саме рядки додано на ітерації 7".
- **Schema evolution:** Auto Loader додає нові поля без поломки pipeline.

Без Delta — Medallion архітектурно є, але **reproducibility страждає** (parquet атомарності не гарантує).

### Data Lineage — графовий доказ "звідки прийшли дані"

Unity Catalog (Day 39) автоматично треком **lineage**:

```
bronze.raw_reviews
    → silver.cleaned_reviews
        → silver.review_embeddings
        → silver.labeled_pool
            → [MLflow Model v1, v2, ..., vN]
                → gold.review_sentiment
                    → gold.al_learning_curve
```

**Defense-питання:** "Як ви знаєте, що `gold.al_learning_curve` побудована саме на BADGE-моделі, тренованій на seed 42?" → Lineage показує: `gold` ← `MLflow Model #15` ← `silver.labeled_pool VERSION AS OF 14` ← `silver.cleaned_reviews VERSION AS OF 0`.

### Pitfalls Medallion

- **Записувати features у Bronze.** Ні — Bronze тільки raw. Features → Silver.
- **Мутувати cleaned_reviews при AL.** Ні — cleaned_reviews immutable, AL пише у `labeled_pool` (окрема таблиця).
- **Скіпати Silver і писати ML прямо з Bronze.** Можна, але втрачаєш cleaning + feature reuse. Не для PhD.
- **Зберігати MLflow artefacts у Gold.** Ні — MLflow має свій storage. Gold — бізнес-таблиці.
- **Скіпати quarantine.** Якщо рядок не пройшов validation — у `bronze.quarantine`, не вкидати у Silver. Інакше отримаєш garbage-in-garbage-out у ML.

## 🔑 Ключові факти
- 📌 **Medallion = 4 шари:** Bronze (raw) → Silver (cleaned + features + AL) → ML (MLflow + Inference) → Gold (агрегати + PhD-таблиці).
- 📌 **Принцип Bronze:** raw, immutable, append-only. Жодних трансформацій.
- 📌 **Принцип Silver:** cleaned + features + AL-стан. Cleaned/features immutable; AL-стан mutable.
- 📌 **AL живе у Silver-ML interface:** змінює `labeled_pool` ⇄ `unlabeled_pool`, не торкає Bronze.
- 📌 **Mutable Silver-таблиці:** `labeled_pool`, `unlabeled_pool`, `al_query_batch`, `al_iteration_log`.
- 📌 **Immutable Silver-таблиці:** `cleaned_reviews`, `review_embeddings`, `test_set`.
- 📌 **PhD-таблиці у Gold:** `al_learning_curve`, `al_efficiency_summary`.
- 📌 **Delta Lake — основа:** ACID + Time Travel + MERGE INTO + CDF.
- 📌 **Lineage автоматичний:** Unity Catalog треком `bronze → silver → ML → gold`.
- 📌 **Замінити BADGE на BALD = змінити тільки strategy у Silver-ML loop**, не Bronze/Gold.

## 💻 Покажи в коді

**Файл:** `databricks-final/02_architecture.md` — секція "Загальна схема потоку даних" + "Bronze/Silver/ML/Gold Layer".

Цитата з документа (рядки 7-33):

```
IMDb Raw Data
     │
     ▼
┌─────────────────┐
│   BRONZE Layer  │  ← Сирі дані, без змін, append-only
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  SILVER Layer   │  ← Очищення + Feature Engineering
│                 │
│  ┌───────────┐  │
│  │ AL  LOOP  │  │  ← Симульований оракул
│  └───────────┘  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   ML  Layer     │  ← MLflow + Feature Store + Inference
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   GOLD Layer    │  ← Бізнес-агрегати + PhD-метрики
└─────────────────┘
```

**Ключова Delta-таблиця Medallion-можливостей** (з `02_architecture.md` рядки 224-233):

| Функція | Де використовується | Навіщо |
|---|---|---|
| ACID transactions | labeled_pool, unlabeled_pool | Concurrent read/write без конфліктів |
| MERGE INTO | Додавання нових лейблів | Атомарне оновлення без дублікатів |
| Time Travel | Вся Silver layer | Відтворити стан будь-якої AL-ітерації |
| Change Data Feed | labeled_pool | Відстежити які рядки додано |
| Liquid Clustering | review_embeddings | Швидкий пошук по `review_id` |
| Predictive Optimization | Gold tables | Auto OPTIMIZE + VACUUM |

**SVG-діаграми у репо:**
- `databricks-final/diagrams/00-overview.svg` — повна схема
- `databricks-final/diagrams/phase-01-bronze.svg` — Bronze деталі
- `databricks-final/diagrams/phase-02-silver-processing.svg` — Silver
- `databricks-final/diagrams/phase-05a-al-train-evaluate.svg`, `05b`, `05c` — AL loop у Silver-ML

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Перерахуй усі 4 шари Medallion і запиши **одну** таблицю-приклад з кожного шару (у нашому IMDb-проєкті).
2. **Завдання 2.** Які 4 silver-таблиці є **mutable** (змінюються кожної AL-ітерації)? Які 3 — **immutable**?
3. **Завдання 3.** Чому AL не торкається Bronze? Що би сталося, якби ми писали лейбли прямо у `bronze.raw_reviews`?
4. **Завдання 4.** У `gold.al_learning_curve` поле `delta_accuracy` — що воно означає? Чому це поле — у Gold, а не у Silver?

<details>
<summary>Відповіді</summary>
1. Bronze: `raw_reviews`. Silver: `cleaned_reviews`. ML: MLflow Experiment (керується MLflow, не SQL-table). Gold: `al_learning_curve`.
2. **Mutable Silver:** `labeled_pool` (MERGE), `unlabeled_pool` (DELETE), `al_query_batch` (OVERWRITE), `al_iteration_log` (APPEND). **Immutable Silver:** `cleaned_reviews`, `review_embeddings`, `test_set`.
3. Bronze = raw, immutable; запис лейблів у Bronze = втрата reproducibility (не зможеш переграти AL з тим самим Bronze). Якби писали — Random і BADGE мали б різні Bronze-версії → не можна порівнювати. Тому лейбли йдуть у `silver.labeled_pool`, окремо.
4. `delta_accuracy = accuracy[i] - accuracy[i-1]` — покращення на ітерації. У Gold, бо це **derived/aggregated** метрика для analytics/plots; Silver зберігає raw `accuracy`, Gold — derived columns. Це принцип Medallion: derive у Gold, не у Silver.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному **PhD-supervisor-у** (~3 хв):
- 4 шари Medallion і призначення кожного.
- Де живе AL у Medallion. Які таблиці мутує AL.
- Чому Bronze immutable. Чому ML логує через MLflow, а не Silver-таблиці.
- Як reproducibility виграє від Medallion ("Time Travel + Lineage + immutable Bronze").
- Чому Delta Lake — обов'язкова основа Medallion для PhD.

Критерій успіху: ти кажеш "Bronze raw + immutable", "Silver — cleaned + AL", "ML — MLflow", "Gold — бізнес + PhD таблиці" без підглядання, і конкретно називаєш `labeled_pool`/`unlabeled_pool` як mutable.

## ❓ Самоперевірка
1. Перерахуй 4 шари Medallion з 1-фразним описом кожного.
2. Де у Medallion живе симульований oracle? Чому саме там?
3. Якщо ти замінюєш BADGE на BALD — які таблиці треба перебудувати? Жодну Bronze?
4. Поясни різницю `silver.test_set` vs `silver.labeled_pool` за принципом mutability.
5. Чому Bronze append-only, а не replace? Один scenario, де append-only рятує PhD.

<details>
<summary>Відповіді</summary>
1. **Bronze** — raw immutable. **Silver** — cleaned + features + AL-стан. **ML** — MLflow runs + Feature Store + Inference. **Gold** — бізнес-агрегати + PhD-таблиці (`al_learning_curve`).
2. Symulated oracle живе у Silver — він читає `sentiment_label` з `cleaned_reviews` (прихований ground truth) і записує у `labeled_pool` для запитаних `review_id`. Bronze має `rating`, але oracle працює вже з derived `sentiment_label` (rating → клас).
3. Перебудовувати **жодну Bronze, жодну immutable Silver, жодну ML структуру**. Стратегія міняє лише поведінку у `labeled_pool`/`unlabeled_pool` між ітераціями. Нові MLflow runs — окремий experiment (`imdb_al_sentiment_bald`).
4. `test_set` — immutable після створення (зафіксовано стратифіковано, 20%, ніколи не змінюється). `labeled_pool` — mutable: росте кожної ітерації через MERGE INTO. Це property **визначальна**: тестова метрика чесна тільки коли test_set не міняється.
5. Append-only = ніколи не deletуємо/мутуємо. Scenario: через 6 місяців reviewer 2 каже "ваші результати — fluke". Ти запускаєш `SELECT * FROM bronze.raw_reviews VERSION AS OF 0` — отримуєш точно ту версію датасету, з якої починав. Якби Bronze був mutable — версії перезаписалися, відтворити неможливо.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке Medallion architecture? | 4 шари даних з зростаючою якістю: Bronze (raw) → Silver (cleaned) → ML (MLflow) → Gold (agg). |
| Принцип Bronze? | Raw, immutable, append-only. Жодних трансформацій. |
| Принцип Silver? | Cleaned, deduplicated, with features; містить AL-стан. |
| Принцип ML? | MLflow Experiments/Runs + Feature Store + Model Registry + Batch Inference. |
| Принцип Gold? | Бізнес-агрегати + PhD-таблиці (`al_learning_curve`, `al_efficiency_summary`). |
| Де живе AL у Medallion? | У Silver-ML interface: змінює `labeled_pool`/`unlabeled_pool`, не торкає Bronze/Gold. |
| Які 4 mutable Silver-таблиці? | `labeled_pool`, `unlabeled_pool`, `al_query_batch`, `al_iteration_log`. |
| Які 3 immutable Silver-таблиці? | `cleaned_reviews`, `review_embeddings`, `test_set`. |
| Чому Bronze immutable для PhD? | Reproducibility: VERSION AS OF 0 завжди дасть raw датасет, з якого починав. |
| Що дає Time Travel у Medallion? | Відтворити стан Silver на будь-яку AL-ітерацію через `VERSION AS OF n`. |
| Замінити BADGE на BALD — що перебудовувати? | Жодну Bronze/Silver-immutable; тільки нові MLflow runs + новий `al_iteration_log`. |
| Як lineage допомагає reproducibility? | Графовий доказ "звідки кожна модель отримала дані" — defense-критичний слайд. |
| Файл архітектури? | `databricks-final/02_architecture.md`. |
| SVG-діаграма Medallion? | `databricks-final/diagrams/00-overview.svg`. |

## 📖 Ключова література
- **Inmon, B. & Levins, M. (2021)** "Building the Data Lakehouse" — Technics Publications. Першоджерело "lakehouse" концепції; Medallion — її практична реалізація.
- **Databricks (2022)** "What is the Medallion Architecture?" — офіційний whitepaper. URL: `https://www.databricks.com/glossary/medallion-architecture`.
- **Armbrust, M. et al. (2020)** "Delta Lake: High-Performance ACID Table Storage Over Cloud Object Stores" — VLDB. Технічна основа Delta + Medallion.
- **Zaharia, M. et al. (2021)** "Lakehouse: A New Generation of Open Platforms that Unify Data Warehousing and Advanced Analytics" — CIDR. Концептуальне обґрунтування.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Чому Medallion, а не Star-schema або Snowflake-schema, традиційні для data warehouse?"
   **Як відповідати:** "Star-schema оптимізована для **BI queries** (fact + dimensions), не для ML pipelines з мутабельним AL-state. У нашій задачі дані рухаються через **різні рівні якості** (raw → cleaned → ML-ready → aggregated), і кожен рівень має свої consumers: data engineers (Bronze), ML engineers (Silver), researchers (ML+Gold), analysts (Gold). Medallion — це **layered data quality** pattern, що природньо підходить ML lifecycle. Star-schema живе **всередині Gold**: наприклад, `gold.movie_sentiment_profile` (fact) + `bronze.raw_movies` (dimension) — це Star-schema, але **тільки у фінальному шарі**. Medallion і Star — не конкуренти, а різні рівні абстракції."

2. **Питання комісії:** "Як ваш AL переписує labeled-set без поломки lineage? Що буде, якщо я зміню стратегію посеред експерименту?"
   **Як відповідати:** "AL **не переписує** — він **APPEND** у `silver.labeled_pool` через `MERGE INTO`. Кожен запис має `al_iteration` і `strategy` поля, тому ми завжди знаємо, який приклад додано на якій ітерації і якою стратегією. Lineage: `gold.al_learning_curve` ← `silver.al_iteration_log` ← (per-iteration MLflow Run) ← `silver.labeled_pool VERSION AS OF n` ← `silver.cleaned_reviews VERSION AS OF 0` ← `bronze.raw_reviews VERSION AS OF 0`. Якщо в середині експерименту змінити стратегію — ми просто запускаємо новий MLflow Experiment з відповідним name (`imdb_al_sentiment_bald`); попередні runs (`imdb_al_sentiment_badge`) залишаються. У `al_iteration_log` обидві стратегії живуть поряд, з різними `strategy` polем — порівняння через прості SQL queries."

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 1 (`01_intro_sentiment_imdb.md`) — IMDb датасет, що рухається через Medallion; Day 14 (`14_oracle_real_vs_simulated.md`) — simulated oracle, що живе у Silver; Day 13 (`13_pool_based_al_loop.md`) — AL loop, що оперує над Silver pool; Day 33 (`33_label_efficiency.md`) — метрика, що виходить у Gold.
- 🔜 **Розвивається у:** Day 38 (`38_delta_lake.md`) — ACID + Time Travel як технічна основа Medallion; Day 39 (`39_unity_catalog.md`) — governance + lineage над Medallion; Day 40 (`40_auto_loader.md`) — incremental Bronze ingestion; Day 41 (`41_project_uc_schema.md`) — deep dive у конкретні таблиці Medallion.
- 🎓 **PhD-зв'язок:** Medallion — **обов'язковий слайд "Data Architecture"** твоєї презентації. Без нього reviewer питатиме "де живуть raw дані? як ви guarantee, що всі AL-стратегії бачать однакові дані?". З Medallion — одне зображення відповідає на 5 архітектурних питань. **Reproducibility hook:** "Кожен шар має version → можна відтворити будь-який експеримент через `VERSION AS OF`" (детально у Day 38).
