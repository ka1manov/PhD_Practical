# День 44: MLflow — experiment tracking discipline для PhD

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 43, Feature Store):** яка функція прив'язує модель до feature table у lineage? Чому це краще за звичайний `mlflow.log_model`?
2. **З 4 тижнів тому (Day 13, AL loop):** скільки MLflow runs очікувано від повного експерименту (3 стратегії × 22 ітерації)?
3. **З 2 тижнів тому (Day 32, AULC):** що таке AULC і чому це integral метрика?
4. **З 1 тижня тому (Day 38, Delta):** як читається старий стан таблиці через Time Travel?

<details>
<summary>Відповіді</summary>
1. `fe.log_model(model=..., training_set=..., ...)` — автоматично записує у lineage прив'язку features↔model. Звичайний `mlflow.pytorch.log_model` не знає про feature table.
2. ~3 × 22 = **66 runs** мінімум; з seed-варіаціями (наприклад 3 seeds) — **198 runs**.
3. AULC = Area Under Learning Curve, інтеграл accuracy по budget. Один скаляр, що відображає "як швидко модель доходить до плато".
4. `SELECT * FROM phd_imdb.silver.labeled_pool VERSION AS OF n` або `TIMESTAMP AS OF '2025-...'`.
</details>

> 🎯 **TL;DR:** MLflow — обов'язкова дисципліна experiment tracking для PhD. Дозволяє запитати через рік: "який AULC був з `seed=42` і `lr=2e-5`?" — без нього такі питання неможливо відповісти. Складається з 3 частин: **Tracking** (runs з params/metrics/artifacts), **Models** (стандартизований model format з signature), **Registry** (versioning + stages). Усі AL-runs **обов'язково** з тагами `strategy`, `iteration`, `seed`.

## ✨ Aha-moment
**Уяви захист через 6 місяців.** Reviewer 2 каже: "Покажіть мені топ-3 експерименти за AULC і їхні гіперпараметри". **Без MLflow** ти копаєшся у файлах, шукаєш log-файли, не пам'ятаєш, який `lr` був у iter 17 BADGE seed 42. Захист зриваться.

**З MLflow:** один SQL-запит до experiment store —
```sql
SELECT run_id, params.strategy, params.seed, metrics.aulc
FROM mlflow_runs WHERE experiment = 'imdb_al_sentiment'
ORDER BY metrics.aulc DESC LIMIT 3;
```
→ Готова таблиця для слайду. **MLflow run = атомарний доказ експерименту для defense.** Це не "nice to have" — це **обов'язкова дисципліна**, як notation у математичній статті.

**Глибший aha:** MLflow run — це **immutable артефакт**. Кожен `mlflow.start_run()` фіксує: код-версію (Git SHA), параметри, метрики, артефакти, environment. Через рік ти можеш **точно** відтворити iteration N стратегії BADGE — це **reproducibility у формі database query**, а не "запитати у Сашка з лаби".

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти **піонер-винахідник**, який збирає рецепти **печива з шоколадом**. Ти спробував **66 варіантів**: різна температура, кількість цукру, час випікання. На один день усе пам'ятаєш — який смачніший. Через місяць — ні. Через рік — взагалі забув, який з них був best.

**MLflow** — це **спеціальний журнал рецептів** з полицями:

- **Tracking-полиця** — на кожен рецепт ставиш картку: "21 листопада, температура 180°, цукор 200г, час 12 хв, оцінка смаку 9/10, фото готового".
- **Models-полиця** — зберігаєш зразок печива з кожного рецепту (з QR-кодом!) щоб можна було потім порівняти.
- **Registry-полиця** — найкращий рецепт ("Champion") переноситься у спеціальну шафку "production". Решта — у "archive".

Кожен рецепт має **унікальний ID** (`run_id`), і ти можеш запитати: "покажи мені 3 найкращі рецепти за оцінкою смаку" — журнал миттєво відсортує.

> 💡 **Аналогія:** MLflow = жовто-зелений журнал лабораторних робіт + полиця зі зразками + сертифікат "champion". Без нього через рік не доведеш, **який саме** рецепт переміг і чому.

## 📚 Розгортаємо тему

### Три компоненти MLflow

| Компонент | Призначення | Наш PhD use-case |
|---|---|---|
| **Tracking** | Логування params, metrics, artifacts per run | Кожна AL-ітерація = 1 run |
| **Models** | Стандартизований формат моделі з signature | DistilBERT champion, BADGE-trained |
| **Registry** | Versioning + lifecycle stages | Champion model promotion |

### MLflow Tracking — структура

```
Experiment
├── Run #1 (UUID)
│   ├── params/         strategy=badge, iteration=1, seed=42, lr=2e-5, batch=200
│   ├── metrics/        accuracy=0.78, f1_macro=0.76, loss=0.62 [step=1]
│   ├── artifacts/      confusion_matrix.png, model_state.pt
│   └── tags/           git_commit=a9003c0, mlflow.user=kostiantyn
├── Run #2 (UUID)
│   ├── params/         strategy=badge, iteration=2, seed=42, lr=2e-5, batch=200
│   ├── metrics/        accuracy=0.82, f1_macro=0.81, loss=0.51 [step=2]
│   └── ...
└── ...
```

**Experiment naming convention (з `databricks-final/02_architecture.md`):**

- `imdb_al_sentiment_badge`
- `imdb_al_sentiment_entropy`
- `imdb_al_sentiment_random`

**Одна стратегія = один Experiment; одна ітерація = один Run.**

### Що логувати — обов'язковий список для PhD

```python
import mlflow

with mlflow.start_run(run_name=f"badge_iter_{i}_seed_{seed}"):
    # 1. PARAMS — все, що визначає експеримент
    mlflow.log_param("strategy", "badge")
    mlflow.log_param("iteration", i)
    mlflow.log_param("seed", seed)
    mlflow.log_param("batch_size", 200)
    mlflow.log_param("learning_rate", 2e-5)
    mlflow.log_param("model_name", "distilbert-base-uncased")
    mlflow.log_param("num_labeled", len(labeled_pool))
    mlflow.log_param("feature_table_version", fs_version)

    # 2. METRICS — все, що міряємо. Обов'язково step=iteration!
    mlflow.log_metric("accuracy", acc, step=i)
    mlflow.log_metric("f1_macro", f1, step=i)
    mlflow.log_metric("f1_negative", f1_neg, step=i)
    mlflow.log_metric("f1_neutral", f1_neu, step=i)
    mlflow.log_metric("f1_positive", f1_pos, step=i)
    mlflow.log_metric("loss", loss, step=i)
    mlflow.log_metric("duration_minutes", duration, step=i)

    # 3. ARTIFACTS — графіки, model weights, logs
    mlflow.log_artifact("confusion_matrix.png")
    mlflow.log_artifact("learning_curve_checkpoint.csv")

    # 4. TAGS — для пошуку
    mlflow.set_tag("phase", "active_learning")
    mlflow.set_tag("dataset", "imdb_kaggle_500k")

    # 5. MODEL — через Feature Store API (Day 43)
    fe.log_model(model=model, artifact_path="model",
                 flavor=mlflow.pytorch, training_set=training_set,
                 registered_model_name="phd_imdb_sentiment_badge")
```

**Чому `step=iteration` обов'язково:** Без `step` MLflow UI малює всі точки в один X — графік плоский. З `step=i` — отримуєш **temporal progression chart** "accuracy vs iteration" у UI без кодування.

### Auto-logging — швидкий старт

Замість ручного `log_param` / `log_metric` для популярних фреймворків:

```python
mlflow.transformers.autolog()   # для DistilBERT
# або
mlflow.pytorch.autolog()
# або
mlflow.sklearn.autolog()        # для baseline LogReg

# Тепер у train loop — MLflow сам ловить params, metrics, model
trainer.train()
```

**Caveat:** autolog зручний для прототипу, **не достатній для PhD**. Він не знає про твої AL-специфічні метрики (`labels_used`, `strategy`, `iteration`). **Стратегія:** autolog + ручні `log_param("strategy", "badge")` поверх.

### MLflow Models — формат + signature

Кожна збережена модель — це папка з структурою:
```
model/
├── MLmodel              # YAML metadata
├── conda.yaml           # environment specification
├── python_env.yaml      # python dependencies
├── requirements.txt     # pip freeze
└── data/
    └── model.pth        # PyTorch weights
```

**Signature** (input/output schema) — критично для serving:
```python
from mlflow.models.signature import infer_signature
signature = infer_signature(X_train, y_pred)
mlflow.pytorch.log_model(model, "model", signature=signature)
```

Через рік завантажуєш модель — і одразу знаєш, який тип input очікує (`array[float, 768]` → `string sentiment`). Reviewer не блукає по коду.

### MLflow Model Registry — lifecycle

**Databricks Runtime 14.3 LTS (наш проєкт)** — Legacy Stage API:
1. `None` — щойно збережена
2. `Staging` — пройшла gate (наприклад `accuracy > 0.80`)
3. `Production` — champion (найкращий AULC)
4. `Archived` — попередній Production

```python
client = mlflow.tracking.MlflowClient()
client.transition_model_version_stage(
    name="phd_imdb_sentiment_badge",
    version=15,
    stage="Production",
    archive_existing_versions=True,
)
```

**Databricks Runtime 15.0+** — рекомендує **Model Aliases**:
```python
client.set_registered_model_alias("phd_imdb_sentiment_badge", "champion", 15)
```

Для DBR 14.3 LTS — stages коректні і підтримуються (з `databricks-final/02_architecture.md` рядки 170–172).

### MLflow + Delta = reproducibility-pair

| Аспект | MLflow | Delta Time Travel |
|---|---|---|
| Що фіксує | Params, metrics, model weights | State таблиць даних |
| Як читати | `mlflow.get_run(run_id).data.params` | `VERSION AS OF n` |
| Reproducibility | "які гіперпараметри використано" | "які саме рядки labeled_pool на iter N" |

**Разом:** MLflow run #15 → `params.labeled_pool_version=14` → `RESTORE TABLE labeled_pool TO VERSION AS OF 14` → відтворюєш **точний** стан AL на ітерації 15. **Це і є reproducibility у PhD-сенсі.**

### Як queriти MLflow (для defense)

Programmatic search:
```python
runs = mlflow.search_runs(
    experiment_names=["imdb_al_sentiment_badge", "imdb_al_sentiment_entropy",
                      "imdb_al_sentiment_random"],
    filter_string="metrics.accuracy > 0.85 AND params.seed = '42'",
    order_by=["metrics.aulc DESC"],
    max_results=10,
)
```
→ pandas DataFrame з топ-10 runs. **Pure SQL-like discovery** замість grep по логах.

UI search (`mlflow ui` або Databricks Experiments):
- Filter: `metrics.f1_macro > 0.85 and params.strategy = 'badge'`
- Sort: `metrics.aulc desc`
- Compare runs side-by-side з automatic diff params/metrics

### Pitfalls MLflow

- **`log_metric` без `step=iteration`.** Графік плоский — не побачиш learning curve. Завжди `step=iteration`.
- **`log_param` після `log_metric` на той самий ключ.** MLflow крикне (params immutable). Логуй params ON TOP, перед `metrics`.
- **Зберігати все у параметрах.** `params` — короткі рядки/числа; `artifacts` — все більше (графіки, CSV, weights). Не клади 1000-рядковий JSON у params.
- **Один Experiment на всі стратегії.** Тоді UI забитий, фільтрація складніша. **Конвенція: experiment per strategy** (`imdb_al_sentiment_{strategy}`).
- **Забути `mlflow.end_run()` (або не використати context manager).** Run залишається "running" — не з'являється у графіках. **Завжди:** `with mlflow.start_run(): ...`.
- **Не реєструвати модель.** Якщо champion — обов'язково `registered_model_name=...` у `log_model`. Інакше неможливо promote.
- **Логування environment manually.** Не треба — MLflow auto-collect `pip freeze` у `requirements.txt` artifact.

## 🔑 Ключові факти
- 📌 **3 компоненти MLflow:** Tracking (runs) + Models (formatted artefacts) + Registry (lifecycle).
- 📌 **Experiment → Runs → params/metrics/artifacts/tags.**
- 📌 **Convention:** `imdb_al_sentiment_{strategy}`, run per iteration.
- 📌 **Обов'язково `step=iteration` у `log_metric`** — інакше графік плоский.
- 📌 **Params immutable, metrics versioned by step, artifacts — будь-які файли.**
- 📌 **Auto-logging:** `mlflow.transformers.autolog()` + ручні AL-tags.
- 📌 **Model signature:** `infer_signature(X, y_pred)` — defense-важливо.
- 📌 **Registry stages (DBR 14.3 LTS):** None → Staging → Production → Archived.
- 📌 **MLflow + Delta Time Travel = reproducibility-pair.**
- 📌 **`search_runs(filter_string=..., order_by=...)`** — SQL-like discovery для defense.

## 💻 Покажи в коді

**Файл:** `databricks-final/02_architecture.md` — секція "MLflow Experiment" (рядки 150–172) + `07_orchestration.md` (рядки 287–292 — `step=iteration`).

**Мінімальний MLflow snippet для однієї AL-ітерації** (~10 рядків):

```python
import mlflow

with mlflow.start_run(run_name=f"badge_iter_{i}_seed_{seed}") as run:
    mlflow.log_param("strategy", "badge")
    mlflow.log_param("iteration", i)
    mlflow.log_param("seed", seed)
    mlflow.log_param("num_labeled", len(labeled_pool))

    mlflow.log_metric("accuracy", acc, step=i)
    mlflow.log_metric("f1_macro", f1, step=i)
    mlflow.log_metric("loss", loss, step=i)

    mlflow.log_artifact("confusion_matrix.png")

    fe.log_model(model=model, artifact_path="model",
                 flavor=mlflow.pytorch, training_set=training_set,
                 registered_model_name="phd_imdb_sentiment_badge")
```

**Пошук топ-3 runs для defense:**

```python
top_runs = mlflow.search_runs(
    experiment_names=["imdb_al_sentiment_badge"],
    filter_string="params.seed = '42'",
    order_by=["metrics.f1_macro DESC"],
    max_results=3,
)
print(top_runs[["run_id", "params.iteration", "metrics.accuracy", "metrics.f1_macro"]])
```

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Перерахуй 3 компоненти MLflow і запиши, у якій фазі pipeline (Bronze/Silver/ML/Gold) кожен використовується.
2. **Завдання 2.** Чому `step=iteration` обов'язковий аргумент у `log_metric`? Що буде без нього?
3. **Завдання 3.** Які 6 параметрів **обов'язково** залогувати для однієї AL-ітерації? Чому саме ці?
4. **Завдання 4.** Як знайти топ-3 runs за AULC через MLflow API? Напиши `filter_string` для `search_runs`.

<details>
<summary>Відповіді</summary>
1. **Tracking** — фаза ML (логування кожної ітерації). **Models** — фаза ML (champion + serving до Gold). **Registry** — фаза ML→Gold transition (Production model для batch inference у `gold.review_sentiment`).
2. Без `step` всі точки метрики мають однаковий X-coordinate у UI → графік плоский. З `step=i` MLflow UI малює "accuracy vs iteration" як temporal chart (learning curve). Це **обов'язково** для defense-слайду "Learning Curves".
3. `strategy` (для filter), `iteration` (для x-axis на learning curve), `seed` (reproducibility), `num_labeled` (cumulative labels used), `learning_rate` (hyperparam), `model_name` (`distilbert-base-uncased` для clarity). Альтернативно: + `batch_size`, `feature_table_version`.
4. `mlflow.search_runs(experiment_names=[...], filter_string="metrics.aulc > 0", order_by=["metrics.aulc DESC"], max_results=3)`. Або specific: `filter_string="params.strategy = 'badge' AND metrics.aulc > 0.8"`.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному PhD-supervisor-у (~3 хв):
- 3 компоненти MLflow і їх ролі.
- Convention: один Experiment на стратегію, один Run на ітерацію.
- Чому `step=iteration` критично для learning curve UI.
- Як MLflow + Delta Time Travel разом дають **повну reproducibility**.
- Як robust queriти runs для defense ("покажи топ-3 за AULC").

Критерій успіху: ти кажеш "MLflow run = атомарний доказ експерименту" і конкретно називаєш 6+ params (`strategy, iteration, seed, num_labeled, lr, model_name`) без підглядання.

## ❓ Самоперевірка
1. У чому різниця `params` vs `metrics` у MLflow?
2. Що буде, якщо `mlflow.start_run()` не закрити (без context manager)?
3. Скільки Experiments і Runs очікувано у твоєму PhD MLflow по завершенні? (3 стратегії × 22 ітерації × 3 seed)
4. Як прив'язати champion model до Feature Store (lineage)?
5. Як на захисті за 30 секунд показати "топ-3 runs за accuracy"?

<details>
<summary>Відповіді</summary>
1. **Params** — immutable, log один раз per run (hyperparameters, fixed values). **Metrics** — versioned by `step`, можна logувати багато разів (як learning curve `accuracy[step=1]`, `accuracy[step=2]`, ...). Params = "input", Metrics = "output".
2. Run залишається у статусі "RUNNING" forever — не з'являється у UI як completed; графік AULC буде неповним; MLflow client може утримувати ресурси. Завжди `with mlflow.start_run(): ...` (auto-close on exit).
3. **3 Experiments** (`imdb_al_sentiment_{badge,entropy,random}`) × 22 iterations × 3 seeds = **198 Runs**. Якщо champion promote — 1 Production model per strategy = 3 Production models. Якщо champion обрано серед стратегій — 1 overall Production.
4. Через `fe.log_model(model=..., training_set=training_set, ...)` (Day 43). UC автоматично записує lineage: model_v15 ← review_embeddings version 0. Reviewer бачить через `system.access.column_lineage`.
5. ```python
   mlflow.search_runs(filter_string="metrics.accuracy > 0", order_by=["metrics.accuracy DESC"], max_results=3)
   ```
   Або у Databricks Experiments UI: filter + sort by accuracy DESC → top-3 рядки на екрані.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке MLflow? | Open-source platform для experiment tracking + model registry. Стандарт ML reproducibility. |
| 3 компоненти MLflow? | Tracking (runs) + Models (formatted artefacts) + Registry (lifecycle). |
| Experiment vs Run? | Experiment = група runs (одна стратегія); Run = одна ітерація (один експеримент в експерименті). |
| Convention для PhD? | `imdb_al_sentiment_{strategy}` як experiment name; run per iteration. |
| Що логуєш у Run? | params, metrics, artifacts, tags, model. |
| Params vs metrics? | Params immutable, log один раз; metrics versioned by `step`. |
| Чому `step=iteration`? | Для learning curve UI — без нього всі точки злипаються в одну. |
| Auto-logging для DistilBERT? | `mlflow.transformers.autolog()` або `mlflow.pytorch.autolog()`. |
| Що таке model signature? | Input/output schema для serving (`infer_signature(X, y_pred)`). |
| Registry stages (DBR 14.3 LTS)? | None → Staging → Production → Archived. |
| Реєструвати модель — як? | `log_model(..., registered_model_name="phd_imdb_sentiment_badge")`. |
| Як знайти топ-3 runs? | `mlflow.search_runs(filter_string=..., order_by=["metrics.aulc DESC"], max_results=3)`. |
| MLflow + Delta = ? | Reproducibility pair: MLflow tracks params, Delta tracks data state via Time Travel. |
| Expected runs у PhD? | ~198 (3 страт × 22 iter × 3 seed). |
| Файл архітектури MLflow? | `databricks-final/02_architecture.md` рядки 150-183. |

## 📖 Ключова література
- **Zaharia, M. et al. (2018)** "Accelerating the Machine Learning Lifecycle with MLflow" — IEEE Data Engineering Bulletin. Першоджерело.
- **Databricks (2024)** "MLflow Documentation" — `https://mlflow.org/docs/latest/`. Core reference.
- **Chen, A. et al. (2020)** "Developments in MLflow: A System to Accelerate the Machine Learning Lifecycle" — DEEM'20 workshop, ACM.
- **Sculley, D. et al. (2015)** "Hidden Technical Debt in Machine Learning Systems" — NeurIPS. Чому без MLflow ML pipeline скочується у chaos.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Як ваші experiments tracking забезпечують reproducibility? Скільки runs у вашому MLflow?"
   **Як відповідати:** "У MLflow зареєстровано **~198 runs**: 3 стратегії (BADGE, Entropy, Random) × 22 ітерації × 3 seeds (42, 1337, 2024). Кожен run містить: 8 params (strategy, iteration, seed, num_labeled, learning_rate, model_name, batch_size, feature_table_version), 7 metrics (accuracy, f1_macro, f1 per class, loss, duration_minutes — всі з `step=iteration`), artifacts (confusion_matrix.png, learning_curve_checkpoint.csv), і model з signature. Це повна **immutable evidence chain**: будь-який результат у paper'і можна простежити до конкретного run_id. **Pair з Delta Time Travel:** MLflow params містять `labeled_pool_version=N`, що дозволяє через `RESTORE TABLE ... TO VERSION AS OF N` відтворити точний state даних. Defense-test: я можу за 1 хвилину запустити SQL `mlflow.search_runs(order_by=['metrics.aulc DESC'])` і показати топ-3 runs з усіма гіперпараметрами."

2. **Питання комісії:** "Чому MLflow Registry потрібен, якщо вже є Tracking?"
   **Як відповідати:** "Tracking — це **історія всіх runs** (good and bad). Registry — це **production-ready models** з versioning. Без Registry, через 6 місяців я повинен пам'ятати, **який run_id** був champion (серед 198) — це fragile. З Registry: `mlflow.pytorch.load_model('models:/phd_imdb_sentiment_badge/Production')` — і завантажується саме champion. Lifecycle stages (None → Staging → Production → Archived) забезпечують, що Reviewer-evaluation роблять на завжди-той-самій моделі. Окремо: Registry зберігає **signature** і **conda environment**, тому модель літерально завантажиться через рік на іншій машині."

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 13 (`13_pool_based_al_loop.md`) — AL loop, що генерує MLflow runs; Day 32 (`32_learning_curves_aulc.md`) — AULC як money metric, що логуємо у MLflow; Day 38 (`38_delta_lake.md`) — Time Travel pair з MLflow для reproducibility; Day 43 (`43_feature_store.md`) — `fe.log_model` link до Feature Store.
- 🔜 **Розвивається у:** Day 45 (`45_databricks_workflows.md`) — кожен Task у Workflow генерує MLflow run; Day 47 (`47_project_cost_repro.md`) — MLflow як ключовий reproducibility-артефакт у checklist.
- 🎓 **PhD-зв'язок:** MLflow — **обов'язковий слайд "Experimental Setup → Tracking"** у Methods section. Reviewer 2 завжди питає "як guarantee reproducibility?" — відповідь: 3 пари (MLflow params + Delta version + Git SHA). Без MLflow PhD не пройде "Methods" перевірку.
