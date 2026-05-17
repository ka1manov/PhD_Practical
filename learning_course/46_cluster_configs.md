# День 46: Cluster Configurations — GPU vs CPU, коли який, скільки коштує

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 45, Workflows):** яка різниця Job cluster vs All-purpose cluster? Котрий для batch?
2. **З 6 тижнів тому (Day 4, DistilBERT):** скільки параметрів у DistilBERT і яка типова training duration на GPU?
3. **З 4 тижнів тому (Day 13, AL loop):** скільки training runs за повний AL experiment? Скільки часу GPU потребує?
4. **З 1 тижня тому (Day 41, UC Schema):** скільки рядків у `bronze.raw_reviews` (Kaggle варіант)?

<details>
<summary>Відповіді</summary>
1. Job cluster — ephemeral (створюється на task, знищується); cheap для batch. All-purpose — постійний, share. Для batch (наш AL) — **Job cluster**.
2. DistilBERT-base: ~66M параметрів. Training на 5000 labels: ~5-15 хв на T4 GPU.
3. ~22 training runs × 3 стратегії = 66 runs. Total GPU: ~69 hours (з `10_cost-and-reproducibility.md`).
4. Kaggle: ~500K рядків (vs Stanford 50K).
5. Total cost: ~$99 (Stanford) до ~$112 (Kaggle).
</details>

> 🎯 **TL;DR:** Cluster configuration — про вибір **правильного інструменту під задачу**. GPU (T4/A10/A100) для training DistilBERT і SBERT generation; CPU (i3/m5) для cleaning, scoring, batch inference. Неправильний вибір = 5x перевитрата. Spot instances + cluster pools + auto-scaling — три леверажі для зниження cost. Для PhD: **g4dn.2xlarge GPU + i3.2xlarge CPU** покривають усі задачі.

## ✨ Aha-moment
**Уяви:** ти train DistilBERT на 5000 рецензіях.
- **GPU T4 (g4dn.2xlarge, $2/год):** 5 хв = **$0.17**
- **CPU 8-core (i3.2xlarge, $1/год):** 45 хв = **$0.75**

T4 у **9 разів швидше**, але **тільки у 1.7 раза дорожче за повну задачу**. **GPU виграє** для training. **Але** batch inference на 50K (forward pass без backprop):
- **GPU T4:** 8 хв = $0.27
- **CPU 32-core autoscaling ($4/год):** 20 хв = $1.33

GPU **дешевше** (на single batch). Але **scaling**: для 500K інференсу — CPU autoscaling (16 worker × m5.2xlarge паралельно) **переганяє** один GPU. **Aha:** GPU vs CPU — це не "що швидше", це **"яка фаза AL і який scale"**.

**Глибший aha:** Cluster choice — це **architectural decision**, що визначається **bottleneck шаром**:
- Bottleneck = compute (matrix multiply) → GPU.
- Bottleneck = data movement / I/O / orchestration → CPU + autoscaling.

DistilBERT training — compute bottleneck → GPU. Batch inference 500K — data movement (Pandas UDF over Spark) → CPU autoscaling.

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти **майстерня з ремонту**:

- **GPU** — це **спеціаліст-електрик з паяльною лампою**. Він робить **одну дуже складну річ** дуже швидко (паяти 100 контактів за хвилину). Дорогий за годину ($2/год), але одну задачу за 5 хв.
- **CPU 8-core** — це **8 учнів-помічників**. Кожен робить просто (вкручує гвинт), але разом — ціла бригада. Кожен дешевший, але і повільніший на складній задачі. Якщо їх 32 (`autoscaling` до 32 cores) — теж величезна сила, але для **простих масових задач**.

**Training DistilBERT** = паяти 66 мільйонів контактів = **GPU спеціаліст**.
**Batch inference на 500K рецензій** = вкрутити 500K гвинтів = **бригада CPU** (паралелим).
**Cleaning текст (remove HTML)** = простий обхід → **CPU** (GPU тут безсилий).

Spot instance = "учень, що працює дешевше, але може раптом піти" — підходить для робіт, що **відновлюються** (checkpoint).

> 💡 **Аналогія:** GPU = майстер за дорого; CPU bridge = бригада дешевше. Правильно: майстер на складне (training), бригада на просте і багато (inference, cleaning).

## 📚 Розгортаємо тему

### Типи кластерів Databricks

З `databricks-final/10_cost-and-reproducibility.md` рядки 9–14:

| Cluster Type | Instance | vCPU | RAM | GPU | DBU/год | AWS $/год | Total $/год |
|---|---|---|---|---|---|---|---|
| Standard (small) | i3.2xlarge | 8 | 61GB | — | ~1.5 | ~$0.62 | **~$1.00** |
| Standard (medium) | i3.2xlarge × 4 | 32 | 244GB | — | ~6.0 | ~$2.48 | **~$4.00** |
| GPU Single Node | g4dn.2xlarge | 8 | 32GB | T4 16GB | ~3.0 | ~$0.75 | **~$2.00** |

**DBU = Databricks Unit** — внутрішня одиниця Databricks. Total $ = DBU × ($DBU rate) + AWS instance cost.

### GPU types у Databricks

| GPU | VRAM | Use case | $/год | Speed (DistilBERT) |
|---|---|---|---|---|
| **T4** (g4dn.2xlarge) | 16GB | DistilBERT, SBERT, batch ~5K | $2 | 1× baseline |
| A10 (g5.2xlarge) | 24GB | Більший batch, faster inference | $3 | ~1.5× |
| A100 (p4d.24xlarge) | 40GB / 80GB | LLM training (>1B params) | $30+ | 5-10× |

**Для PhD:** **T4 достатньо**. A100 — overkill (DistilBERT 66M params вміщається на 16GB з batch=32). Якщо завтра переходимо на BERT-large (340M) — A10.

### CPU types у Databricks

| Family | Instance | Use case | $/год |
|---|---|---|---|
| **i3.x** | i3.2xlarge | Bronze ingestion, Silver cleaning | $1 |
| **m5.x** | m5.2xlarge | Batch inference (Pandas UDF) | $1.20 |
| **r5.x** | r5.2xlarge | Memory-intensive aggregations | $1.50 |

**Difference:**
- `i3` — NVMe SSD storage (fast I/O для Delta read/write).
- `m5` — general purpose, balanced CPU/RAM.
- `r5` — RAM-heavy (для Gold aggregations з shuffle).

### Single-node vs Multi-node

**Single-node:** один машина (driver only). Підходить для:
- GPU training (модель не distributed)
- SBERT generation (one-shot pass)
- Невеликі notebooks (~10K рядків)

**Multi-node:** driver + worker nodes (Spark). Підходить для:
- Batch inference (Pandas UDF over Spark partitions)
- Великі aggregations (shuffle через workers)
- Ingestion великих файлів (parallel reads)

**Auto-scaling:** worker nodes масштабуються автоматично (4 → 16) залежно від навантаження. **Tradeoff:** scaling up займає 1-2 хв (cold start), якщо short tasks — overhead.

### Cluster matrix для наших pipeline tasks

З `databricks-final/07_orchestration.md` рядки 160–179:

| Task | Cluster type | Чому | $/год |
|---|---|---|---|
| Bronze ingestion | Standard multi (2-8 × i3.2xlarge autoscale) | Parallel reads | $1-4 |
| Silver cleaning | Standard multi (16 cores) | Spark cleanup | $2 |
| Silver split | Standard small (8 cores) | Невелика задача | $1 |
| **SBERT embeddings** | **GPU Single Node g4dn.2xlarge** | Compute-bound | **$2** |
| **AL bootstrap** | Standard 8 cores | Diversity sampling no GPU | $1 |
| **AL iteration (train DistilBERT)** | **GPU Single Node g4dn.2xlarge** | Training | **$2** |
| Promote champion | Standard 4 cores | Метадані MLflow only | $0.50 |
| Batch inference | Standard multi (4-16 × m5.2xlarge autoscale) | Parallel Pandas UDF | $2-8 |
| Gold aggregation | Standard 16 cores | Spark joins/aggregations | $2 |

**Pattern:** GPU тільки для **training і generation**; CPU для **everything else**.

### Spot Instances — 70-80% знижка

З `10_cost-and-reproducibility.md` рядки 136–138:

**Spot instance** = AWS продає **спарk capacity** з 70-80% знижкою, з умовою: AWS може **відкликати** instance з 2-хв попередженням.

**Для PhD:**
- GPU training з checkpointing — **YES** (checkpoint після кожної epoch → resume на новому spot).
- SBERT generation — **YES** (idempotent, можна resume).
- AL iteration → MLflow checkpoint per iteration → safe on spot.
- Batch inference — **YES** (idempotent overwrite).

**Економія:** ~$92 AL Loop → ~$28 з spot (3.3× cheaper).

**Configure через cluster JSON:**
```json
{
  "aws_attributes": {
    "availability": "SPOT_WITH_FALLBACK",
    "first_on_demand": 0,
    "spot_bid_price_percent": 100
  }
}
```

### Cluster Pools — warm GPUs

**Проблема:** GPU cluster cold start = **3-5 хв** (provisioning instance + boot Databricks Runtime + CUDA libs). 22 iterations × 5 хв = **110 хв witnessed на cold starts** = $4.

**Cluster Pool** — заздалегідь "прогрітий" пул idle instances. Job cluster створюється з пулу за **30 секунд**.

**Cost:** платимо за idle pool ($0.50/год для T4 idle), але економимо cold start times.

**Для PhD:** Pool of 1 GPU instance, idle 12 годин = $6 → економимо 110 хв × $2/год = $3.7. **Break-even на 4-5 годинах activity**. Якщо запускаємо 3 experiments × 12 годин = вигідно.

### Auto-scaling — tradeoff

**Pros:** automatic adjustment to load; pay только за used resources.

**Cons:**
- Scaling up — 1-2 хв (cold start).
- Scaling down — занадто аgressive може kill running task.
- **Min nodes**: завжди keep 2+ workers для базової propust.

**Для batch inference на 50K:**
- Min: 4 workers, Max: 16 workers, target_workers_count.
- Target = `min(16, ceil(rows / 10K))` — 5 workers для 50K, 50 для 500K.

### Environment variables і cluster libraries

З `07_orchestration.md` рядки 184–194 + 210–218:

```bash
# Cluster libraries (init script or Cluster Policy):
sentence-transformers==2.7.0
small-text[transformers]==1.3.3
torch==2.2.0
transformers==4.40.0
datasets==2.18.0
scikit-learn==1.4.0
mlflow==2.12.0   # вбудований у Databricks Runtime ML

# Environment variables:
MLFLOW_TRACKING_URI=databricks
TRANSFORMERS_CACHE=/dbfs/ml/transformers_cache         # ← critical for cost
SENTENCE_TRANSFORMERS_HOME=/dbfs/ml/st_cache
```

**Чому `TRANSFORMERS_CACHE=/dbfs/...`:** без цього кожен worker завантажує DistilBERT (~270MB) окремо при cluster start. На multi-node 4 workers × 270MB × 22 iterations = **23.7 GB redundant download**. DBFS cache → один раз завантажується, всі workers reuse.

### Runtime version — DBR 14.3 LTS (ML)

З `07_orchestration.md` рядок 166:

**Databricks Runtime 14.3 LTS Machine Learning:**
- Python 3.10
- PyTorch 2.1, Transformers 4.35
- MLflow 2.10 (pre-installed)
- CUDA 11.8 (для GPU)
- Spark 3.5

**Чому LTS:** Long-Term Support — Databricks гарантує security updates 2 роки. Для PhD-defense через рік — **критично**, що runtime ще працює.

### Pitfalls cluster configs

- **Train DistilBERT на CPU.** ~45 хв на 5000 labels замість 5 хв на GPU. AL loop 22 ітерації → 16 годин замість 1.8 годин. **GPU оплачує себе у 9x швидше completion**.
- **Inference на single GPU для 500K.** GPU memory-bound, не можна паралелити по worker. **CPU autoscaling 4-16 workers** переганяє single GPU на batch inference.
- **`r5` для GPU training.** R-instances не мають GPU — не запустиш CUDA. Завжди `g4dn` / `g5` / `p3` для GPU.
- **All-purpose cluster для batch job.** Cluster keeps running 24/7 → дорого, якщо idle. **Job cluster** ephemeral.
- **Не використовувати DBFS cache для моделей.** Кожен restart cluster → re-download DistilBERT ~270MB = 30-60 секунд + cost. Cache у `/dbfs/ml/`.
- **Spot без checkpoint.** AWS відкликає інстанс → втрачаєш training progress. Завжди checkpoint per epoch.
- **GPU pool без auto-terminate idle.** Pool idle 24/7 = $48/день дарма. Set `idle_instance_autotermination_minutes: 30`.
- **Хардкод `node_type_id` у notebook.** При зміні cluster — треба правити код. Завжди cluster через Job config, not notebook.

## 🔑 Ключові факти
- 📌 **GPU = compute-bound (training);** CPU autoscaling = data-bound (inference, cleaning).
- 📌 **g4dn.2xlarge (T4 16GB) — sweet spot для DistilBERT/SBERT** ($2/год).
- 📌 **DistilBERT на T4: 5 хв; на CPU 8c: 45 хв.** GPU 9× швидше, тільки 1.7× дорожче.
- 📌 **Batch inference 500K — CPU autoscaling** виграє над single GPU.
- 📌 **Single-node для training/SBERT; multi-node для inference/aggregations.**
- 📌 **Spot instances: 70-80% знижка** з 2-min preemption warning; OK для checkpointed jobs.
- 📌 **Cluster Pools: 30s start замість 3-5min** для warm GPUs; вигідно при ≥4 hours activity.
- 📌 **`TRANSFORMERS_CACHE=/dbfs/ml/...`** — інакше 23.7 GB redundant model downloads.
- 📌 **DBR 14.3 LTS (ML)** — LTS gives 2 роки stability для PhD.
- 📌 **Auto-scaling tradeoff:** cold start 1-2min vs cost savings; не для short tasks.

## 💻 Покажи в коді

**Файл:** `databricks-final/07_orchestration.md` рядки 160–179 (Cluster Configuration); `10_cost-and-reproducibility.md` рядки 9–14 (cluster types з цінами).

**Cluster matrix для нашого pipeline:**

```python
clusters = {
    "bronze_ingestion":    {"type": "Standard multi",   "node": "i3.2xlarge × 2-8", "gpu": False, "$/h": "1-4"},
    "silver_cleaning":     {"type": "Standard multi",   "node": "i3.2xlarge × 4",   "gpu": False, "$/h": "2"},
    "silver_embeddings":   {"type": "GPU Single Node",  "node": "g4dn.2xlarge",     "gpu": "T4",  "$/h": "2"},
    "al_iteration_train":  {"type": "GPU Single Node",  "node": "g4dn.2xlarge",     "gpu": "T4",  "$/h": "2"},
    "promote_champion":    {"type": "Standard small",   "node": "i3.2xlarge × 1",   "gpu": False, "$/h": "1"},
    "batch_inference":     {"type": "Standard multi",   "node": "m5.2xlarge × 4-16", "gpu": False, "$/h": "2-8"},
    "gold_aggregation":    {"type": "Standard multi",   "node": "m5.xlarge × 4",    "gpu": False, "$/h": "2"},
}
```

**Cluster JSON definition (job cluster):**

```json
{
  "job_cluster_key": "gpu_cluster",
  "new_cluster": {
    "spark_version": "14.3.x-gpu-ml-scala2.12",
    "node_type_id": "g4dn.2xlarge",
    "num_workers": 0,
    "single_user_name": "kostiantyn@...",
    "aws_attributes": {
      "availability": "SPOT_WITH_FALLBACK",
      "first_on_demand": 0,
      "spot_bid_price_percent": 100
    },
    "spark_env_vars": {
      "TRANSFORMERS_CACHE": "/dbfs/ml/transformers_cache",
      "SENTENCE_TRANSFORMERS_HOME": "/dbfs/ml/st_cache"
    },
    "init_scripts": [
      {"workspace": {"destination": "/Repos/.../cluster-init.sh"}}
    ]
  }
}
```

**Cost calculation для повного PhD experiment:**

```python
# Per strategy (з 10_cost-and-reproducibility.md):
gpu_hours_per_strategy = 23 * 0.67  # 23 iterations × ~40 min each
gpu_cost_per_strategy = gpu_hours_per_strategy * 2.0  # $2/hour T4
# = ~$31 per strategy

# 3 strategies (sequential, Variant A):
total_al_cost = 3 * gpu_cost_per_strategy  # ~$92

# Plus prep:
total_pipeline = (
    2 +  # Bronze + Silver prep
    1 +  # Embedding generation (50K)
    92 + # AL Loop
    2 +  # Batch inference
    2    # Gold + Analysis
)
# = ~$99 for Stanford 50K (з 10_cost-and-reproducibility.md рядок 95)
```

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Перерахуй 3 типи кластерів з нашого pipeline і запиши їх $/год + use case.
2. **Завдання 2.** Чому DistilBERT training на GPU дешевше за CPU? Покажи через time × $/год.
3. **Завдання 3.** Які 3 фази pipeline потребують GPU? Які 4+ використовують CPU?
4. **Завдання 4.** Що буде, якщо `TRANSFORMERS_CACHE` не вказано у cluster env? Скільки redundant download приблизно?
5. **Завдання 5.** Чи варто spot instance для AL training? Чому або чому ні?

<details>
<summary>Відповіді</summary>
1. **Standard small** ($1/год, i3.2xlarge, 8c) — Bronze/Silver cleaning, split. **GPU Single Node** ($2/год, g4dn.2xlarge, T4 16GB) — SBERT generation, DistilBERT training. **Standard medium autoscaling** ($2-8/год, m5.2xlarge × 4-16) — batch inference 500K, gold aggregation.
2. **GPU:** 5 хв × $2/год = $0.17 per training. **CPU 8c:** 45 хв × $1/год = $0.75 per training. GPU $0.17 < CPU $0.75. Differ: GPU **9× швидше**, тільки **1.7× дорожче за годину** → cost per job **GPU виграє**.
3. **GPU:** silver_embeddings (SBERT generation), al_iteration_train (DistilBERT training), [optional] batch_inference на small dataset. **CPU:** bronze_ingestion, silver_cleaning, silver_split, al_bootstrap, promote_champion, batch_inference (на 500K), gold_aggregation.
4. Кожен worker завантажує DistilBERT (~270MB). 4 workers × 270MB × 22 iterations = ~23.7 GB redundant. Time: ~60s per worker × 22 = ~22 min додатково. З cache — 1 раз на cluster start (60s), reused 22 рази.
5. **Так.** AL iteration робить MLflow checkpoint після кожної ітерації (Day 44). Якщо AWS відкликає spot → labeled_pool у consistent state (Delta MERGE атомарний), Workflow auto-retry, починаємо з останнього checkpoint. Економія: 70% від $2/год = $1.4/год → ~$28 на 23 iter × 3 страт замість $92.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному PhD-supervisor-у (~3 хв):
- Правило "GPU для training, CPU для inference at scale" — чому.
- 3 типи cluster з нашого pipeline і $/год.
- Spot instances — коли так, коли ні.
- DBFS cache для моделей — чому критично.
- Чому DBR 14.3 LTS, а не bleeding edge.

Критерій успіху: ти кажеш "DistilBERT 5 хв на T4 = $0.17 vs 45 хв на CPU = $0.75; GPU виграє" і знаєш cluster matrix without looking.

## ❓ Самоперевірка
1. Скільки коштує одна AL-ітерація (приблизно)?
2. Який GPU для DistilBERT, а який — overkill?
3. Чому batch inference на 500K краще на CPU autoscaling, а не на single GPU?
4. Що таке cluster pool і коли вигідно?
5. Як налаштувати spot instance у cluster JSON?

<details>
<summary>Відповіді</summary>
1. ~$1.33 per iteration (з `10_cost-and-reproducibility.md` рядок 61): 25-45 хв training × $2/год GPU + ~10 хв scoring × $2/год GPU = ~40 хв × $2/год = **~$1.33**. Cumulative 23 iter × $1.33 = ~$30 per strategy, × 3 = ~$92 total AL.
2. **T4 (16GB) — sweet spot** для DistilBERT (66M params з batch=32). **A10 (24GB) — overkill** для DistilBERT, доцільно якщо переходимо на BERT-large (340M). **A100 (40-80GB) — overkill** для всього у нашому PhD (виправдано для LLM 1B+).
3. **GPU memory-bound**: single T4 16GB, batch_size limit ~64 → послідовно обробляти 500K = ~5K batches × ~1s/batch = ~83 min. **CPU autoscaling 16 workers**: кожен обробляє 500K/16 = 31K паралельно. Spark partitions = effective parallelism. Total ~20 min. **CPU виграє через scale-out, не швидкість per-batch**.
4. **Cluster Pool** — pre-warmed idle instances. Job cluster створюється з пулу за 30s замість 3-5min cold start. Вигідно: якщо часто запускаєш jobs (≥4 hours activity per day), cost idle pool ($0.50/h × 24 = $12/day) виправданий якщо економимо ≥6 cold starts (6 × 5min × $2/h = $1) — насправді вигідно при високій frequency, обережно щоб idle pool не з'їв бюджет.
5. ```json
   "aws_attributes": {
     "availability": "SPOT_WITH_FALLBACK",
     "first_on_demand": 0,
     "spot_bid_price_percent": 100
   }
   ```
   `SPOT_WITH_FALLBACK` — якщо spot не доступний → fallback на on-demand. `first_on_demand: 0` — всі workers spot (можна set 1, щоб driver завжди on-demand).
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| GPU для якої фази AL? | Training DistilBERT + SBERT generation. |
| CPU для якої фази AL? | Cleaning, scoring, batch inference at scale, aggregations. |
| Який GPU для PhD? | g4dn.2xlarge (T4 16GB) — sweet spot для DistilBERT. |
| DistilBERT training T4 vs CPU 8c? | T4: 5 хв ($0.17); CPU: 45 хв ($0.75). GPU 9× швидше, 1.7× дорожче/год. |
| Single-node vs multi-node? | Single = GPU training; Multi = inference/aggregations через Spark workers. |
| Spot instances знижка? | 70-80% від on-demand. |
| Spot для AL training? | YES — MLflow checkpoint per iteration рятує. |
| Cluster Pool? | Pre-warmed idle pool; job cluster з пулу за 30s замість 3-5min. |
| TRANSFORMERS_CACHE — куди? | `/dbfs/ml/transformers_cache` — інакше redundant downloads. |
| Без cache скільки втрачено? | ~23.7 GB redundant + ~22 min на 22 iterations. |
| DBR version у нашому проєкті? | 14.3 LTS (ML) — 2 роки support. |
| Auto-scaling tradeoff? | Cold start 1-2min vs cost savings; не для short tasks. |
| Job cluster vs All-purpose? | Job = ephemeral (cheap batch); All-purpose = persistent (share, idle cost). |
| Inference 500K на single GPU? | NO — memory-bound. CPU autoscaling 4-16 workers виграє. |
| Cost per AL iteration? | ~$1.33 (40 min GPU × $2/год). |
| Total cost PhD experiment? | ~$99 (Stanford 50K) до ~$112 (Kaggle 500K). |

## 📖 Ключова література
- **Databricks (2024)** "Cluster Configuration Best Practices" — `https://docs.databricks.com/clusters/configure.html`.
- **AWS (2024)** "EC2 Instance Types: G family vs M family" — comparison docs.
- **Sun, Y. et al. (2019)** "BERT Inference Acceleration" — empirical CPU vs GPU benchmarks.
- **Wolf, T. et al. (2020)** "Transformers: State-of-the-Art Natural Language Processing" — original DistilBERT paper, compute requirements.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Чому training на GPU, а scoring на CPU? Це не суперечливо?"
   **Як відповідати:** "Ні — це **architectural decision based on bottleneck**. Training DistilBERT = matrix multiplication 66M parameters × backprop → **compute-bound**. T4 з 8.1 TFLOPS на FP32 робить це за 5 хв. CPU 8 cores з ~0.5 TFLOPS — 45 хв. **GPU виграє у 9×**. Scoring 500K рецензій = inference (forward pass only) **embarrassingly parallel** — кожен рядок independent. Bottleneck = data movement через Spark partitions, не matrix multiply per row. CPU autoscaling 4-16 workers паралелизує **scale-out**, single GPU не може (memory-bound). Конкретні числа: 500K inference single T4 ~83 min vs 16-worker CPU ~20 min. **Принцип:** GPU для compute-bound + non-parallelizable; CPU autoscale для data-bound + scale-out."

2. **Питання комісії:** "Скільки коштує одна AL-ітерація? Як ви знизили cost?"
   **Як відповідати:** "Одна AL-ітерація = **~40 хвилин GPU** (25-45 хв training + 10-15 хв scoring) × $2/год = **~$1.33**. Повний AL Loop (23 iter × 3 стратегії) = ~$92. **Знизили cost через 4 левераж:** (1) **Feature Store** — SBERT обчислюється 1 раз, не 132 (Day 43) — економія ~66 годин GPU ≈ $130; (2) **Spot instances** з MLflow checkpoint — 70% знижка на GPU ≈ ~$28 замість $92; (3) **Cluster Pools** для warm GPUs — 30s start vs 3-5min cold = ~$4 економія; (4) **idempotent tasks** — silver_embeddings skip on retry, no redundant 3-hour generation. **Total PhD budget: $95-120** з усіма оптимізаціями (з `10_cost-and-reproducibility.md`)."

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 4 (`04_distilbert_finetuning.md`) — DistilBERT параметри і GPU vimoгy; Day 13 (`13_pool_based_al_loop.md`) — 22 iterations × GPU training; Day 45 (`45_databricks_workflows.md`) — Job cluster per task у Workflow; Day 43 (`43_feature_store.md`) — economy від one-time embedding generation.
- 🔜 **Розвивається у:** Day 47 (`47_project_cost_repro.md`) — cost estimate + reproducibility checklist; cluster config як reproducibility item.
- 🎓 **PhD-зв'язок:** Cluster config — **слайд "Implementation Details"** у Methods. Reviewer питає: "Скільки коштував ваш експеримент?" — відповідь: "~$99 на Stanford 50K, ~$112 на Kaggle 500K, з spot instances ~$60". Це **scalability + affordability claim** твоєї роботи: PhD-pipeline доступний для бюджету одного гранту, не потребує enterprise cluster.
