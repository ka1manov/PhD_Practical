# День 45: Databricks Workflows — orchestration AL loop як DAG

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 44, MLflow):** скільки runs очікувано у твоєму MLflow по завершенні PhD-експерименту? Конвенція naming?
2. **З 4 тижнів тому (Day 13, AL loop):** скільки ітерацій типово робить AL loop при `max_budget=5000, batch_size=200`?
3. **З 2 тижнів тому (Day 37, Medallion):** які 4 шари і де відбувається AL loop?
4. **З 4 днів тому (Day 41, UC Schema):** які 4 mutable Silver-таблиці і які operations (MERGE/DELETE/OVERWRITE/APPEND) на них?

<details>
<summary>Відповіді</summary>
1. ~198 runs (3 страт × 22 iter × 3 seed). Convention: `imdb_al_sentiment_{strategy}` per experiment, run per iteration.
2. ~22 ітерації ((5000 − 500 seed) / 200 = 22.5).
3. Bronze → Silver → ML → Gold. AL loop живе у Silver-ML interface.
4. `labeled_pool` (MERGE), `unlabeled_pool` (DELETE), `al_query_batch` (OVERWRITE), `al_iteration_log` (APPEND).
</details>

> 🎯 **TL;DR:** Databricks Workflows — native orchestration platform (alternative до Airflow); pipeline = Job, який містить Tasks з dependencies (DAG). Наш AL run = **Job з 25+ tasks**: 1 bootstrap → 22 iterations (з conditional early stopping) → promote_champion → batch_inference → gold_aggregation. Це не shell-скрипт, це **DAG з обробкою помилок, retry policies, alerting**.

## ✨ Aha-moment
**Уяви, що ти запускаєш AL run як Python-скрипт через SSH у GPU кластер.** На ітерації 17 GPU OOM → процес помирає → labeled_pool у inconsistent state (MERGE здійснився, а DELETE не встиг). Все, що зроблено на iter 1-16, втрачено. Перезапуск з нуля = **5 годин GPU = $10 у смітник**.

**З Workflows:** один Task = одна ітерація. На iter 17 OOM → автоматичний retry (зменшений `batch_size`) або alert (email/Slack). **labeled_pool у consistent state** (MERGE атомарний, Delta ACID). При перезапуску — idempotent bootstrap пропускається ("вже є 500 рядків"), pipeline продовжує з iter 17. **Втрата = ~30 хв, не 5 годин.**

**Глибший aha:** Workflows — це **DAG з умовами**, а не лінійний скрипт. `[Task i+1] depends on [Task i] AND (labels_used < budget AND accuracy < target)`. Conditional early stopping вшито у DAG, не у Python-логіку. Це **архітектурне рішення**, що дає **наглядність** (UI показує граф) і **відновлюваність** (retry per task).

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти ставиш **домашнє завдання з 10 кроками** для молодшого брата:

1. Дістати зошит з полки
2. Відкрити сторінку 17
3. Прочитати задачу
4. Виписати дані
5. ... (10 кроків)

Якщо просто сказати "зроби домашку", брат починає з якогось кроку і губиться, не пам'ятає, що зроблено. Якщо щось пішло не так — починає з нуля.

**Workflows** — це як **чек-лист на холодильнику** з квадратиками: ✓ Крок 1, ✓ Крок 2, ☐ Крок 3 (поточний), ... Кожен крок має **попередник** (не можна крок 4, поки крок 3 не зроблено). Якщо крок 3 не виходить — спробуй ще раз (retry), а якщо 3 рази не вийшло — пиши маму (alert). Якщо хтось забрав зошит з полки після кроку 1 — крок 1 пропускається (idempotent: "вже зроблено").

Кожна **AL-ітерація** — це один квадратик. **Power:** ти бачиш на UI: 17 квадратиків зелених, 1 жовтий (running), 5 сірих (pending) — миттєвий статус.

> 💡 **Аналогія:** Workflows = чек-лист на холодильнику з умовами "це після того" + автозаряджання, якщо ручка зламалась.

## 📚 Розгортаємо тему

### Workflows vs Airflow — чому Databricks-native

| Аспект | Airflow | Databricks Workflows |
|---|---|---|
| Установка | Окремий сервер (Kubernetes) | Вбудовано у Databricks |
| Інтеграція з Spark/MLflow | Через operators (manual) | Native (нативно) |
| Cluster management | Manual (через `KubernetesPodOperator`) | Auto (job-cluster per task) |
| Cost monitoring | Окрема система | Auto-tracked DBUs |
| UI | Окремий port:8080 | У Databricks workspace |
| Cost | $50-200/міс infrastructure | Free (тільки compute) |
| **Наш PhD** | OK, але overkill | **YES — native, простіше** |

**Чому Workflows для PhD:** ми вже на Databricks → не потрібен окремий orchestrator. Інтеграція з MLflow/Delta/Feature Store — без зайвих kernels.

### Структура Job у Workflows

```
Job (= один Workflow)
├── Task 1
│   ├── Type: Notebook | Python | SQL | dbt | JAR
│   ├── Cluster: Job cluster (ephemeral) | All-purpose (shared)
│   ├── Params: widgets / job parameters
│   ├── Depends on: [Task 0]
│   ├── Retry: max 3, on failure
│   └── Notification: email on failure
├── Task 2
│   ├── Depends on: [Task 1]
│   └── ...
└── Task N
```

**Job types:**
- **Notebook** — найпоширеніше, Databricks-native; widgets для params.
- **Python script** — для CI/CD з Git.
- **SQL** — для Gold aggregations (OPTIMIZE, VACUUM).
- **dbt** — якщо у тебе dbt models у Gold.

**Cluster types per task:**
- **Job cluster** (ephemeral) — створюється на час виконання task, знищується по завершенню. **Cheaper** для batch jobs.
- **All-purpose cluster** (shared) — постійний кластер; share між users. **Швидший start** (no cold start).

### Наш AL-experiment як DAG

З `databricks-final/07_orchestration.md` рядки 71–115:

```mermaid
graph TD
    A[al_bootstrap<br/>seed 500 prikladiv] --> B1[al_iteration_1]
    B1 --> B2[al_iteration_2]
    B2 -.cond: labels_used < budget.- B3[al_iteration_3]
    B3 -.| ...22 iters... |.- BN[al_iteration_22]
    BN --> C[promote_champion]
    C --> D[batch_inference]
    D --> E[gold_aggregation]

    style A fill:#ffd
    style B1 fill:#bfb
    style BN fill:#bfb
    style C fill:#fcc
    style D fill:#fcc
    style E fill:#cfc
```

**Деталі AL Workflow (Workflow 2: `phd_imdb_al_experiment`):**

| Task | Тип кластера | Тривалість | Output |
|---|---|---|---|
| `al_bootstrap` | Standard 8c | ~10 хв | `silver.labeled_pool` (500 seed) |
| `al_iteration_1..22` | GPU Single Node | ~25-45 хв each | labeled_pool, unlabeled_pool, al_iteration_log + MLflow Run |
| `promote_champion` | Standard 4c | ~5 хв | Production model у Registry |
| `batch_inference` | Standard 32c autoscale | ~20-90 хв | `gold.review_sentiment` |
| `gold_aggregation` | Standard 16c | ~20 хв | `gold.movie_sentiment_profile`, `gold.al_learning_curve`, `gold.al_efficiency_summary` |

**Total per strategy:** ~10–12 годин (з `databricks-final/07_orchestration.md` рядок 117).

### Параметри Job — Widgets

З `07_orchestration.md` рядки 200–208:

```python
# У notebook:
strategy = dbutils.widgets.get("strategy")           # "badge" | "entropy" | "random"
iteration = int(dbutils.widgets.get("iteration"))    # 1..22
batch_size = int(dbutils.widgets.get("batch_size"))  # default 200
max_budget = int(dbutils.widgets.get("max_budget"))  # default 5000
catalog_name = dbutils.widgets.get("catalog_name")   # "phd_imdb"
```

**При запуску Job:**
```bash
databricks jobs run-now --job-id 12345 \
  --notebook-params '{"strategy": "badge", "max_budget": "5000", "batch_size": "200"}'
```

Один Job, **три запуски** з різними params → три experiments у MLflow.

### Conditional dependencies + Early Stopping

DAG не обов'язково лінійний:

```
al_iteration_i ──┬──→ check_budget?
                 ├─ if labels_used < max_budget ──→ al_iteration_{i+1}
                 └─ else ──→ promote_champion (skip remaining iterations)
```

**Реалізація через `dbutils.notebook.exit()`:**
```python
if labels_used >= max_budget or accuracy >= target_accuracy:
    dbutils.notebook.exit("STOP_SIGNAL")
else:
    dbutils.notebook.exit("CONTINUE")
```

Workflow реагує: якщо `STOP_SIGNAL` — переходить до `promote_champion` (skip iterations 18-22). Це **dynamic DAG** з conditional branching.

### Retry policies + Failure recovery

Кожна Task може мати:
- **Max retries:** 3 (default 0)
- **Retry interval:** exponential backoff (60s, 120s, 240s)
- **Retry on:** specific errors (timeout, OOM)

З `07_orchestration.md` (рядки 241–254):

| Сценарій | Дія |
|---|---|
| GPU OOM на iter 12 | Auto-retry зі зменшеним `batch_size`; якщо знову OOM — alert + manual fix |
| Bronze ingestion failed | Auto-retry (Auto Loader idempotent) |
| Embedding generation timeout | Manual restart (~3 год); idempotent check by count |
| AL iteration failed mid-MERGE | Delta MERGE атомарний → labeled_pool у consistent state → retry Task безпечно |
| Batch inference failed | Auto-retry (overwrite mode, idempotent) |

**Idempotency = ключ.** Кожна task має перевірку "if already done → skip" (з `07_orchestration.md` `silver_embeddings: IF embeddings count == cleaned_reviews count → SKIP`).

### Alerts + Monitoring

**Email/Slack/PagerDuty** notifications:
- On Task failure (after all retries)
- On Job timeout (e.g., > 15 годин)
- On metric threshold (accuracy drop > 5% від baseline)

**Databricks Job UI показує:**
- Real-time progress (X/22 iterations completed)
- Per-task duration
- Cluster utilization (CPU/GPU/memory)
- Cost (DBUs spent)
- Failed task → click → logs + stack trace

### Workflow patterns у нашому PhD

З `databricks-final/07_orchestration.md`:

**3 Workflows:**

1. **`phd_imdb_setup`** — один раз: bronze_ingestion → silver_cleaning → silver_split + silver_embeddings (parallel). ~4 год.
2. **`phd_imdb_al_experiment`** — основний; запускається 3 рази (один на стратегію). ~10-12 год.
3. **`phd_imdb_maintenance`** — періодичний: optimize_silver + vacuum_silver. ~30 хв, після кожного experiment або daily.

**Дві стратегії запуску трьох стратегій (з рядки 121–155):**
- **Variant A (sequential):** day 1 random → day 2 entropy → day 3 badge. Дешевше, легше дебажити.
- **Variant B (parallel):** 3 окремих Workflow Jobs одночасно. 3× GPU resources, race conditions з `unlabeled_pool` DELETE.

**Рекомендація для PhD:** Variant A.

### Pitfalls Workflows

- **Один великий Task на весь AL loop.** Якщо iter 17 падає — весь loop треба переробляти. **Розбий на 22 окремих task** — retry per iteration.
- **Забути idempotency check.** При retry повторний MERGE може створити дублікати (хоч Delta MERGE INTO це prevent через `WHEN NOT MATCHED INSERT`). Завжди тестуй idempotency.
- **Shared all-purpose cluster для всіх tasks.** Cold start швидший, але cluster keeps running 24/7 → дорого. **Краще:** job cluster per task (ephemeral).
- **Не передавати params через widgets.** Хардкод `strategy="badge"` у notebook → не можна повторно запустити з іншою стратегією без правки коду. Завжди params via widgets.
- **Скіпати `phd_imdb_maintenance`.** Без OPTIMIZE + VACUUM Delta log files накопичуються (22 × 200 = 4400 DELETE operations на `unlabeled_pool`) → reads сповільнюються (Day 38).
- **VACUUM з RETAIN < 168 HOURS.** Уб'є Time Travel за останні 7 днів → не зможеш відтворити stare AL iterations. Завжди ≥ 168 hours (з `07_orchestration.md` рядок 283).

## 🔑 Ключові факти
- 📌 **Workflows = Databricks-native orchestration** (alternative до Airflow); Job = DAG of Tasks.
- 📌 **3 Workflows у нашому PhD:** `phd_imdb_setup`, `phd_imdb_al_experiment`, `phd_imdb_maintenance`.
- 📌 **AL experiment = 25+ tasks:** bootstrap → 22 iterations → promote → batch_inference → gold_aggregation.
- 📌 **Task types:** Notebook, Python, SQL, dbt, JAR.
- 📌 **Cluster types:** Job cluster (ephemeral, cheap) vs All-purpose (persistent, fast start).
- 📌 **Params via widgets:** `strategy`, `iteration`, `batch_size`, `max_budget`.
- 📌 **Conditional dependencies:** `dbutils.notebook.exit("STOP_SIGNAL")` для early stopping.
- 📌 **Retry policies:** max 3, exponential backoff.
- 📌 **Idempotency obов'язково** — кожен task має check "if done → skip".
- 📌 **VACUUM ≥ 168 hours** — інакше губиш Time Travel для AL iterations.

## 💻 Покажи в коді

**Файл:** `databricks-final/07_orchestration.md` — повна структура Workflows (рядки 1–292).

**Mermaid DAG AL Workflow:**

```mermaid
flowchart TD
    Start([Job start:<br/>phd_imdb_al_experiment<br/>strategy=badge]) --> T0
    T0[Task: al_bootstrap<br/>idempotent: 500 seed rows] --> T1
    T1[Task: al_iteration_1<br/>GPU, ~25 min] --> T2
    T2[Task: al_iteration_2<br/>GPU, ~30 min] --> T3
    T3{check<br/>labels_used<br/>< budget?}
    T3 -- yes --> T4[Task: al_iteration_i+1<br/>... × 22 iterations]
    T3 -- no / target reached --> T5
    T4 -.-> T3
    T5[Task: promote_champion<br/>Standard, ~5 min] --> T6
    T6[Task: batch_inference<br/>Standard 32c, ~90 min] --> T7
    T7[Task: gold_aggregation<br/>Standard 16c, ~20 min] --> End
    End([Job complete<br/>~10-12 hours])

    style T0 fill:#ffd
    style T1 fill:#bfb
    style T4 fill:#bfb
    style T5 fill:#fcc
    style T6 fill:#fcc
    style T7 fill:#cfc
```

**Minimal Job JSON definition** (Databricks REST API):

```json
{
  "name": "phd_imdb_al_experiment",
  "tasks": [
    {
      "task_key": "al_bootstrap",
      "notebook_task": {"notebook_path": "/silver/al/00_bootstrap_seed"},
      "job_cluster_key": "standard_cluster",
      "max_retries": 2
    },
    {
      "task_key": "al_iteration_1",
      "depends_on": [{"task_key": "al_bootstrap"}],
      "notebook_task": {
        "notebook_path": "/silver/al/01_al_iteration",
        "base_parameters": {"strategy": "badge", "iteration": "1"}
      },
      "job_cluster_key": "gpu_cluster",
      "max_retries": 3
    }
  ],
  "job_clusters": [
    {"job_cluster_key": "standard_cluster", "new_cluster": {"node_type_id": "i3.2xlarge"}},
    {"job_cluster_key": "gpu_cluster", "new_cluster": {"node_type_id": "g4dn.2xlarge"}}
  ]
}
```

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Перерахуй 3 Workflows у нашому PhD pipeline і їх частоту запуску.
2. **Завдання 2.** Чому 22 окремих task замість одного великого з 22 iterations? Дай 2 причини.
3. **Завдання 3.** Що таке idempotency у Workflows? Наведи приклад на `silver_embeddings` task.
4. **Завдання 4.** Чому VACUUM RETAIN не може бути менше 168 годин у нашому проєкті?

<details>
<summary>Відповіді</summary>
1. **`phd_imdb_setup`** — один раз на початку (~4 год). **`phd_imdb_al_experiment`** — 3 рази (по одній стратегії, ~10-12 год кожен). **`phd_imdb_maintenance`** — періодично (після кожного experiment або daily, ~30 хв).
2. **Причина 1:** retry per task. Якщо iter 17 OOM — retry лише iter 17 (30 хв), не весь loop (5+ год). **Причина 2:** visibility у UI. Бачиш на graph "17 ✓, 18 running, 5 pending" — миттєвий статус замість "Task running 5h".
3. Idempotency = повторний запуск не змінює результат. На `silver_embeddings`: `IF embeddings count == cleaned_reviews count → SKIP`. Якщо ти перезапустиш task — він перевірить count і пропустить generation (3 год GPU зекономлено).
4. **Time Travel retention.** AL генерує 22 MERGE на `labeled_pool` + 22 DELETE на `unlabeled_pool` за 10 годин. Reviewer 2 через тиждень питає "як виглядав labeled_pool на iter 14?" — `VERSION AS OF 14` потребує, щоб старі версії існували. VACUUM RETAIN 168 hours = 7 днів = захист від випадкового видалення Time Travel history. Менше → губиш reproducibility у defense.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному PhD-supervisor-у (~3 хв):
- Workflows vs Airflow — 2 причини обрати Workflows для PhD.
- 3 Workflows у нашому проєкті і їх ролі.
- Чому 22 окремих iteration-tasks замість одного.
- Conditional dependencies + early stopping через `dbutils.notebook.exit()`.
- Idempotency на прикладі `silver_embeddings` + `al_bootstrap`.

Критерій успіху: ти кажеш "Job = DAG, Task = вузол, retry per task" і називаєш 3 наших Workflows ("setup, al_experiment, maintenance") без підглядання.

## ❓ Самоперевірка
1. У чому різниця Job cluster vs All-purpose cluster?
2. Як зробити early stopping в AL loop через Workflows?
3. Якщо GPU OOM на iter 17 — що робить Workflow? Що б сталося без Workflows?
4. Чому всі 3 стратегії запускати **послідовно** (Variant A), а не паралельно (Variant B)?
5. Скільки tasks приблизно у одному `phd_imdb_al_experiment` Job?

<details>
<summary>Відповіді</summary>
1. **Job cluster:** створюється на час Task, знищується після. Cheap для batch (не платиш за idle). **All-purpose:** постійно running, share між users/jobs. Швидший cold start, але дорожче, якщо idle.
2. У notebook: `if labels_used >= max_budget or accuracy >= target: dbutils.notebook.exit("STOP_SIGNAL")`. Workflow реагує на signal → переходить до `promote_champion`, skip remaining iterations.
3. **З Workflows:** auto-retry (max 3 рази, exponential backoff). Якщо знову OOM → alert email + Task залишається у "failed" статусі; ти manually fix і re-run task (idempotent, labeled_pool у consistent state). **Без Workflows:** Python скрипт помирає, labeled_pool можна було б у inconsistent state (хоча MERGE атомарний рятує), перезапускати з нуля = 5 годин GPU loss.
4. Variant A (sequential) — **3× менше GPU coast одночасно**, **легше debug** (1 run за раз), **немає race conditions** з `unlabeled_pool` DELETE. Для PhD reproducibility — Variant A. Variant B швидший, але вимагає окремих snapshots `unlabeled_pool` per strategy.
5. **~25 tasks:** 1 bootstrap + 22 al_iteration + 1 promote_champion + 1 batch_inference + 1 gold_aggregation = 26 tasks (округлено 25+).
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке Databricks Workflows? | Native orchestration platform; Job = DAG of Tasks; alternative до Airflow. |
| Job vs Task? | Job = DAG (workflow); Task = одна execution unit (notebook/python/SQL). |
| 3 Workflows у нашому PhD? | `phd_imdb_setup`, `phd_imdb_al_experiment`, `phd_imdb_maintenance`. |
| Скільки tasks у `phd_imdb_al_experiment`? | ~25: bootstrap + 22 iterations + promote + inference + aggregation. |
| Job cluster vs All-purpose? | Job cluster = ephemeral (cheap batch), All-purpose = persistent (share, fast). |
| Як передати params у Task? | Widgets: `dbutils.widgets.get("strategy")` у notebook. |
| Early stopping в AL? | `dbutils.notebook.exit("STOP_SIGNAL")` → Workflow skip останніх iterations. |
| Retry policy? | max 3, exponential backoff (60s → 120s → 240s). |
| Idempotency приклад? | `IF count(embeddings) == count(cleaned) → SKIP` у silver_embeddings task. |
| Workflows vs Airflow — чому Workflows? | Native, no extra infrastructure, integrates з MLflow/Delta. |
| Variant A vs B (3 стратегії)? | A (sequential) — для PhD: cheaper, debuggable. B (parallel) — швидше, складніше. |
| Чому VACUUM RETAIN ≥ 168h? | Захист Time Travel для попередніх AL iterations (Day 38). |
| Cost monitoring? | Databricks tracks DBUs per Job/Task у UI. |
| Файл orchestration? | `databricks-final/07_orchestration.md`. |
| Скільки годин на один experiment? | ~10-12 годин на стратегію (3 стратегії × 10-12 = ~30-36 год total). |

## 📖 Ключова література
- **Databricks (2024)** "Workflows Documentation" — `https://docs.databricks.com/workflows/`.
- **Apache Airflow (2024)** "Concepts: DAGs" — порівняти підходи.
- **Beam, A. (2020)** "Designing Data-Intensive Workflows" — workflow patterns book.
- **Google Cloud (2023)** "Composer vs Workflow Patterns" — orchestration tradeoffs comparison.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Чому Workflows, а не Airflow?"
   **Як відповідати:** "**Native integration з Databricks platform.** Airflow — окрема система: треба deployити Kubernetes, налаштувати DatabricksOperator, керувати credentials. Workflows — вбудовано у workspace: один UI для notebooks, jobs, MLflow, Delta. **Cost monitoring** автоматичний (DBU tracking per task), у Airflow це треба інтегрувати окремо. **For PhD scale** (3 experiments × 25 tasks = ~75 tasks) — overhead Airflow не виправданий. Airflow має сенс на enterprise scale з 1000+ workflows і polyglot pipelines (Snowflake + Databricks + ML Studio). У нас single-stack Databricks → Workflows природний вибір. **Tradeoff:** lock-in у Databricks. Якщо завтра переходимо на open-source — переписати orchestration; але контент notebooks portable."

2. **Питання комісії:** "Як Workflow реагує на failure посередині AL run? Чи можна продовжити з iter 17?"
   **Як відповідати:** "Так — Workflow зберігає state per task. На iter 17 OOM: (1) auto-retry max 3 рази з exponential backoff (60s → 120s → 240s); (2) якщо retries вичерпані — Task statuses 'failed', Workflow зупиняється; (3) email/Slack alert; (4) я manually fix (e.g., смерші batch_size, перейти на g5.2xlarge); (5) я re-run **тільки failed task** з UI 'Repair Run'. **Безпечно завдяки idempotency:** Delta MERGE INTO атомарний — labeled_pool у consistent state (або MERGE сталось, або не сталось, не половина); bootstrap-task пропускається, бо вже є 500 seed; embeddings task пропускається, бо count match. **Затрата** = 30 хв на retry + manual fix, не 5 годин на rerun. Це **architecture гарантія**, не Python-логіка."

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 13 (`13_pool_based_al_loop.md`) — AL loop, що orchestрується через Workflow; Day 37 (`37_medallion_architecture.md`) — Bronze/Silver/ML/Gold layers як task groups; Day 38 (`38_delta_lake.md`) — Time Travel + MERGE INTO для безпечного retry; Day 44 (`44_mlflow.md`) — MLflow Run за кожен al_iteration task.
- 🔜 **Розвивається у:** Day 46 (`46_cluster_configs.md`) — Job cluster configurations (GPU vs CPU per task); Day 47 (`47_project_cost_repro.md`) — Workflows у reproducibility checklist.
- 🎓 **PhD-зв'язок:** Workflow DAG — **обов'язковий слайд "System Architecture"** у Methods. Reviewer бачить структуру з 25+ tasks → миттєво розуміє, що це не "ad hoc Python script". Defense-test: "як ви restartуете після failure?" → screenshot UI з 'Repair Run', не пояснення словами.
