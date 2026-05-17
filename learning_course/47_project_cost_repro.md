# День 47 [🛠 ПРОЄКТНИЙ]: Cost & Reproducibility Checklist — supplementary materials для PhD

## 🧠 Recall warmup (5 хв)
1. **Delta Time Travel (Day 38):** як прочитати `silver.labeled_pool` стан на ітерації 14? Що буде, якщо VACUUM RETAIN < 168h?
2. **MLflow (Day 44):** які 6+ params обов'язково логувати на кожну AL-ітерацію? Чому `step=iteration` критично у `log_metric`?
3. **Unity Catalog (Day 39):** як отримати lineage модель → embeddings? SQL?
4. **Cluster configs (Day 46):** скільки коштує одна AL-ітерація на T4? Total cost повного експерименту?
5. **Feature Store (Day 43):** як гарантувати "BADGE і Random бачили однакові embeddings"?

<details>
<summary>Відповіді</summary>
1. `SELECT * FROM phd_imdb.silver.labeled_pool VERSION AS OF 14`. Якщо VACUUM RETAIN < 168h → старі версії видалені → Time Travel неможливий → reproducibility знищено.
2. Min 6: `strategy`, `iteration`, `seed`, `num_labeled`, `learning_rate`, `model_name`. Recommended +: `batch_size`, `feature_table_version`. `step=iteration` потрібен для temporal progression chart у MLflow UI (інакше точки злипаються в одну).
3. `SELECT * FROM system.access.table_lineage WHERE target_table_full_name = 'phd_imdb_sentiment_badge'`. Lineage tracks model ← `review_embeddings`.
4. ~$1.33 per iteration (40 min × $2/год T4). Total: ~$99 Stanford / ~$112 Kaggle (з `10_cost-and-reproducibility.md`).
5. `fe.log_model(training_set=...)` — UC автоматично записує: model_X ← feature_table version Y. Single source of truth + immutable Delta version 0.
</details>

## 🎯 Ціль дня
Зібрати повний **reproducibility checklist** (15-20 items) + estimate **cost** для повного PhD-експерименту. Це **додаток до paper supplementary materials**. Без нього reviewers reject for irreproducibility. Аналіз: чи всі items checked у твоєму поточному коді? Де gaps?

## ⏱ Час
~3-4 години (читання `10_cost-and-reproducibility.md` ~30 хв, drafting checklist ~60 хв, cost estimation table ~45 хв, gap analysis у твоєму коді ~60 хв, journal ~15 хв).

## 📋 Передумови
- Days 37-46 пройдені (Phase 5a + 5b повністю).
- Доступ до `databricks-final/10_cost-and-reproducibility.md`.
- Доступ до твого коду: `weak-al/src/weak_al/` (для gap analysis).
- Розуміння: MLflow params, Delta Time Travel, Unity Catalog lineage, Feature Store, Workflows.

## 🛠 План дій

### Крок 1: Прочитай `databricks-final/10_cost-and-reproducibility.md` (~30 хв)

- [ ] Прочитай повністю (рядки 1-237).
- [ ] Запиши у workbook:
  - Що йде у "Methods Section" PhD paper (цитата з рядків 227-237).
  - Які 8 артефактів треба зберігати (таблиця рядки 180-189).
  - Стратегії зниження cost (4 стратегії, рядки 114-144).

**Контрольне питання:** Який single найбільш fragile reproducibility item у нашому pipeline?

<details>
<summary>Відповідь</summary>
**Random seeds.** Якщо `seed` не зафіксований через Python/NumPy/PyTorch/Transformers/CUDA одночасно — результати не reproducible навіть на той самій машині. Конкретно: `torch.use_deterministic_algorithms(True)` обов'язковий, бо CUDA non-deterministic за замовчуванням. Інакше повторний запуск дасть `accuracy = 0.882` замість `0.881` — і Bootstrap CI ламається.
</details>

### Крок 2: Створи особистий reproducibility checklist — 18 items (~60 хв)

**Розділ A: Code & Environment (5 items)**

- [ ] **A1. Git commit SHA** — кожен MLflow run має tag `git_commit=<SHA>`. Спосіб: `mlflow.set_tag("git_commit", subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip())`.
- [ ] **A2. `requirements.txt` через `pip freeze`** — точні версії всіх бібліотек. У cluster init script.
- [ ] **A3. `cluster-init.sh` versioned у Git** — точна послідовність installation steps.
- [ ] **A4. Databricks Runtime версія** — `14.3.x-gpu-ml-scala2.12` зафіксована у Job config.
- [ ] **A5. `conda.yaml` або `python_env.yaml` у MLflow model** — auto-collected `mlflow.pytorch.log_model`.

**Розділ B: Data (4 items)**

- [ ] **B1. Bronze metadata** — `_source_file` + `_batch_id` + `_ingestion_timestamp` у кожному рядку.
- [ ] **B2. Delta version Bronze** — `DESCRIBE HISTORY bronze.raw_reviews` зберігає transaction log; reference version у MLflow params.
- [ ] **B3. `silver.test_set` immutable** — verified через `DESCRIBE TABLE EXTENDED ...` (тільки 1 INSERT operation за історію).
- [ ] **B4. Feature Store table version + model_version tag** — `tags={"model_version": "all-mpnet-base-v2"}` на `phd_imdb.silver.review_embeddings`.

**Розділ C: Random seeds (3 items)**

- [ ] **C1. Seed зафіксований через 5 бібліотек:**
  ```python
  import random, numpy as np, torch
  random.seed(42); np.random.seed(42); torch.manual_seed(42)
  torch.cuda.manual_seed_all(42)
  torch.use_deterministic_algorithms(True)
  ```
- [ ] **C2. `seed` залогований у MLflow params** для кожного run.
- [ ] **C3. 3 seeds для CI (42, 1337, 2024)** — `mlflow.search_runs` повертає 3 runs per (strategy, iteration); Bootstrap CI рахується на цих 3 повторах.

**Розділ D: MLflow Discipline (3 items)**

- [ ] **D1. Кожна AL-iteration = 1 MLflow run** з context manager.
- [ ] **D2. Params include 8+ items:** `strategy, iteration, seed, num_labeled, learning_rate, model_name, batch_size, feature_table_version`.
- [ ] **D3. Metrics with `step=iteration`:** `accuracy, f1_macro, f1 per class, loss, duration_minutes`.

**Розділ E: Pipeline State (3 items)**

- [ ] **E1. `silver.labeled_pool` version per iteration** — Delta auto-tracks; reference у MLflow `params.labeled_pool_version`.
- [ ] **E2. `silver.al_iteration_log` APPEND log** — single source of truth для AL progress.
- [ ] **E3. `gold.al_learning_curve` materialised** — derived from `al_iteration_log` для analytics/plots.

**Контрольне питання:** скільки чек-боксів total? Чи всі items mutually exclusive?

<details>
<summary>Відповідь</summary>
**18 items total** (5+4+3+3+3). Items НЕ mutually exclusive — they overlap: наприклад, "MLflow params" (D2) дублює "Random seeds logged" (C2). Це навмисно — multi-source-of-truth. Якщо MLflow database corrupted, але Git logs intact → reproducibility ще можлива.
</details>

### Крок 3: Estimate cost — таблиця для повного PhD-експерименту (~45 хв)

З `10_cost-and-reproducibility.md` рядки 28-108.

**Заповни таблицю для свого варіанту датасету:**

| Фаза | Cluster | Тривалість | Cost (Stanford 50K) | Cost (Kaggle 500K) | Cost з оптимізаціями |
|---|---|---|---|---|---|
| **Bronze ingestion** | Standard small i3.2xlarge | 15-30 хв | $0.25 | $0.50 | $0.25 |
| **Silver cleaning + split** | Standard medium | 25 хв | $0.42 | $0.42 | $0.42 |
| **SBERT generation** | GPU g4dn.2xlarge | 30 хв / 3 год | $1.00 | $6.00 | $1.00 (Feature Store reuse) |
| **AL Loop (3 strategies × 23 iter)** | GPU g4dn.2xlarge | ~69 год | $92 | $92 | $28 (spot) |
| **Batch inference** | Standard medium m5.2xlarge × 4-16 | 20 / 90 хв | $1.33 | $6.00 | $1.33 |
| **Gold + Analysis** | Standard small | 50 хв | $0.83 | $0.83 | $0.83 |
| **TOTAL** | | | **~$99** | **~$112** | **~$60** |

**GPU hours breakdown (AL Loop):**

| Component | GPU hours | Cost |
|---|---|---|
| Training (23 iter × ~30 min × 3 strategies) | ~34.5 | ~$69 |
| Scoring (23 iter × ~10 min × 3 strategies) | ~11.5 | ~$23 |
| Total AL | **~46 hours GPU** | **~$92** |

**Storage costs (Delta on S3):**

| Table | Size | Cost/month (S3 Standard) |
|---|---|---|
| `bronze.*` (raw) | ~1 GB Stanford / ~10 GB Kaggle | $0.02 / $0.20 |
| `silver.review_embeddings` (768-dim) | ~150 MB / ~1.5 GB | $0.005 / $0.05 |
| `silver.labeled_pool` + Time Travel (22 versions) | ~2 MB × 22 = ~44 MB | <$0.01 |
| `silver.al_iteration_log` | ~5 KB | negligible |
| `gold.*` | ~500 MB / ~5 GB | $0.01 / $0.10 |
| **Total storage** | ~1.65 GB / ~16.5 GB | **<$1/month** |

**Misc costs:**

| Item | Cost |
|---|---|
| MLflow artifacts (model weights × 198 runs × ~270MB) | ~50 GB → ~$1/month |
| Cluster pool idle (1 GPU × 12h/day × 30 days) | ~$180 (turn off when not needed) |
| Spot fallback overhead | ~$5 |

**Контрольне питання:** яка фаза споживає **80% бюджету**? Як це можна знизити вдвічі?

<details>
<summary>Відповідь</summary>
**AL Loop ~$92 з $99 = ~93% бюджету** (рядок 110 у `10_cost-and-reproducibility.md`). Зниження вдвічі:
1. **Spot instances** — $92 → $28 (70% discount on GPU).
2. **Прототип spec:** max_budget=2000 (10 iter) замість 5000 (23 iter) → ~$40 на стратегію (рядки 140-144).
3. **Smaller pool for scoring** — score 50K замість 500K → 60-70% knockout scoring (рядки 116-124).
4. **Logistic Regression перші 5 iterations** — DistilBERT з iter 6 → ~30% economy (рядки 126-134).

**Combined potential:** $92 → ~$25 при aggressive optimization.
</details>

### Крок 4: Gap analysis — чи всі items checked у твоєму коді? (~60 хв)

Виконай ці перевірки у `weak-al/src/weak_al/`:

```bash
# A1: Git commit logging
grep -r "git_commit" weak-al/src/

# A2: requirements.txt
ls weak-al/ | grep -E "(requirements|pyproject)"

# B1: Bronze metadata
grep -r "_ingestion_timestamp\|_source_file\|_batch_id" weak-al/src/

# C1: Random seeds across 5 libraries
grep -r "torch.manual_seed\|np.random.seed\|use_deterministic_algorithms" weak-al/src/

# D1-D3: MLflow discipline
grep -r "mlflow.start_run\|mlflow.log_param\|mlflow.log_metric.*step=" weak-al/src/

# E2: AL iteration log
grep -r "al_iteration_log\|iteration_log" weak-al/src/
```

**Заповни gap-таблицю:**

| Item | У коді? | Де? | Якщо ні — fix-plan |
|---|---|---|---|
| A1. Git commit SHA | ☐ | ____ | ____ |
| A2. requirements.txt | ☐ | ____ | ____ |
| ... (18 items total) | ☐ | ____ | ____ |

**Якщо у тебе **простий MVP** weak-al без Databricks layer:** очікувано, що 8-12 з 18 items НЕ implemented. Це нормально для прототипу. Запиши **plan-to-implement** перед фінальним PhD experiment.

**Контрольне питання:** які 3 items найкритичніші, які мають бути ДО фінального experiment?

<details>
<summary>Відповідь</summary>
**Top-3 critical:**

1. **C1. Random seeds через 5 бібліотек + `torch.use_deterministic_algorithms(True)`** — без цього навіть однакові hyperparameters дають різні результати. Bootstrap CI invalid.
2. **D1-D3. MLflow discipline** — без цього не зможеш через рік підняти топ-3 runs. Defense fail.
3. **B3. Feature Store immutable** — без single source of truth для embeddings BADGE і Random comparison невалідне.

Решта 15 — important, but без них paper ще можна захистити (з vocal explanation у defense).
</details>

### Крок 5: Methods Section snippet для PhD paper (~30 хв)

З `10_cost-and-reproducibility.md` рядки 227-237 — використай як template:

> **"All experiments were conducted on Databricks Runtime 14.3 LTS (ML) using a single g4dn.2xlarge GPU instance (NVIDIA T4, 16GB VRAM). Random seeds were fixed at 42, 1337, 2024 across all libraries (Python random, NumPy, PyTorch, and Transformers). Deterministic GPU operations were enforced via `torch.use_deterministic_algorithms(True)`. All intermediate pipeline states were persisted using Delta Lake with Time Travel enabled, allowing exact reproduction of any AL iteration. SBERT embeddings were computed once and registered in Databricks Feature Store, ensuring identical features across all AL strategies. Each AL iteration logged to MLflow with parameters (strategy, iteration, seed, num_labeled, learning_rate, batch_size, model_name), metrics (accuracy, f1_macro per class), and model artifacts. Total compute cost for 3 strategies × 23 iterations × 3 seeds: ~$60 USD (with spot instances). The complete experimental pipeline, including all notebooks and configurations, is available at [GitHub URL]. Reviewer reproducibility check: `mlflow.search_runs(experiment_names=['imdb_al_sentiment_*'])` returns 198 runs with full lineage to Feature Store and Delta source tables."**

- [ ] Адаптуй цей snippet до твоєї конкретної реалізації.
- [ ] Перевір, що **кожне твердження у тексті** має підтвердження у твоєму коді/MLflow/Delta.

## 📝 Журнал спостережень

```
Дата: ____

=== Крок 1: Reading 10_cost-and-reproducibility.md ===
Найбільш fragile reproducibility item: ____
8 артефактів для зберігання: ____, ____, ____, ____, ____, ____, ____, ____
Total budget (Stanford / Kaggle): ____ / ____

=== Крок 2: Checklist ===
Section A (Code & Environment): __ / 5 items
Section B (Data): __ / 4 items
Section C (Random seeds): __ / 3 items
Section D (MLflow): __ / 3 items
Section E (Pipeline state): __ / 3 items
TOTAL: __ / 18 items

=== Крок 3: Cost estimation ===
Total cost (мій варіант датасету): $____
% бюджету на AL Loop: ____ %
Optimization вибрано: ____ (spot / prototype / smaller pool / LR baseline)
Estimated cost з optimization: $____

=== Крок 4: Gap analysis у моєму коді ===
Items checked: __ / 18
Top-3 missing items: ____, ____, ____
Plan to implement before final experiment: ____

=== Крок 5: Methods section ===
Snippet адаптовано? ____ (yes/no)
Кожне твердження має код-підтвердження? ____ (yes/no, які gaps)

Найбільший surprise: ____
Найслабше місце мого pipeline reproducibility: ____
Питання, що залишились: ____
```

## 🎓 PhD-зв'язок

Цей checklist — **додаток до paper supplementary materials**. Без нього **reviewers reject for irreproducibility**.

**Конкретні positions у PhD-paper:**

- **Methods section → "Reproducibility":** snippet з Кроку 5. ~150 слів, але кожне слово supported.
- **Supplementary Material A:** повний checklist (18 items) + screenshots Databricks UI з MLflow runs.
- **Supplementary Material B:** GitHub URL + Databricks Workspace (read-only access для reviewers через UC Sharing).
- **Defense slide "Cost & Compute":** одна таблиця $99 → $60 з optimizations.

**Reviewer-defense questions і відповіді:**

| Question | Answer-source |
|---|---|
| "Як ви гарантуєте reproducibility?" | MLflow + Delta + Feature Store + 18-item checklist. |
| "Скільки коштував ваш експеримент?" | $60-99, breakdown у paper Methods. |
| "Чи можу я відтворити iteration 15 BADGE seed 42?" | `mlflow.get_run(run_id).data.params` + `RESTORE TABLE ... TO VERSION AS OF N`. |
| "Чому seeds 42, 1337, 2024?" | 3 seeds для Bootstrap CI variance estimation (Day 34). |
| "Як забезпечуєте, що всі стратегії бачили однакові features?" | Feature Store single source of truth, model_version tag (Day 43). |

**Reproducibility hook:** "PhD не зачитаний як 'я отримав цей graph' — він зачитаний як 'граф будь-хто отримає за тих самих умов'. Цей checklist — інструмент перевірки."

## ❓ Контрольні питання після проєкту

1. Який total cost estimate для твого PhD-експерименту (з optimizations)?
2. Скільки items у checklist? Які 3 найкритичніші?
3. Яка фаза споживає **80%+ бюджету**? Як знизити вдвічі?
4. Що буде, якщо `torch.use_deterministic_algorithms(True)` не встановлено?
5. Як reviewer 2 може перевірити твою reproducibility за 5 хвилин?

<details>
<summary>Очікувані відповіді</summary>

1. **~$60 з aggressive optimization** (spot instances + Feature Store reuse), **~$99 baseline** (Stanford 50K). Якщо Kaggle 500K без spot → ~$112. Запиши свій варіант.

2. **18 items** (5 Code/Env + 4 Data + 3 Seeds + 3 MLflow + 3 Pipeline State). **Top-3 critical:** C1 (Random seeds через 5 бібліотек), D1-D3 (MLflow discipline), B3 (Feature Store immutable). Без них paper не пройде Reviewer 2.

3. **AL Loop ~80-93% бюджету** ($92 з $99). Зниження вдвічі через комбінацію: **spot instances** (-70% = $28), або **прототип spec** (max_budget=2000) знижує до $40 на стратегію, або **smaller scoring pool** (60-70% economy на scoring). Combined: $92 → ~$25.

4. CUDA non-deterministic за замовчуванням (некритично different конкретні reduction algorithms). Повторний запуск з тими ж seeds дає `accuracy = 0.882` замість `0.881` (varies by 0.001-0.005). **Наслідки:** (а) Bootstrap CI shifts; (б) Reviewer 2 побачить "your result varies on identical seed" → caveat у paper; (в) defense питання "as ви ensure determinism?" → доказати важче. **Завжди:** `torch.use_deterministic_algorithms(True)` + `os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"`.

5. **5-min reviewer reproducibility check:**
   - Step 1 (1 min): GitHub README → `git clone` → see `requirements.txt`, `cluster-init.sh`.
   - Step 2 (2 min): Databricks Workspace via UC Sharing → see MLflow experiments → `search_runs(...)` → 198 runs.
   - Step 3 (1 min): Pick one run → see params (`seed=42`, `iteration=15`, `feature_table_version=0`) + metrics (`accuracy=0.879`).
   - Step 4 (1 min): `RESTORE TABLE labeled_pool TO VERSION AS OF 14` → see exact state of training set.
   
   Якщо ВСІ 4 кроки проходять → **reproducibility verified без re-running експерименту**. Це і є value Databricks Lakehouse architecture для PhD.
</details>

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 37-46 (повна Phase 5) — Medallion, Delta, UC, Auto Loader, Feature Store, MLflow, Workflows, Cluster configs; Day 34 (Bootstrap CI) — навіщо 3 seeds; Day 16-17 (seed selection/stratification) — як вибирали seed 500.
- 🔜 **Розвивається у:** Day 48+ (наступні фази курсу) — застосування checklist у фінальному PhD experiment; Day 54 (capstone) — повна defense rehearsal.
- 🎓 **PhD-зв'язок:** **Цей checklist — найвищий-leverage артефакт твого PhD**. Один день роботи → захист на 6 місяців вперед. Reviewer 2 побачить структуру **commercial-grade reproducibility** (Databricks platform + 18-item discipline), а не "Python notebook from PhD student". Це **credibility signal** для всього paper'у.
