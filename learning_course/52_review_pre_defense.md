# День 52 [🔁 REVIEW-5]: Pre-Defense Consolidation — Days 43-51 + Top-10 з кожного попереднього review

## 🎯 Ціль дня
Фінальна консолідація **перед фінальним PhD-захистом**: (1) Days 43-51 свіжо вивчені — Phase 5b (Databricks ML) + Phase 6 (PhD synthesis); (2) **top-10 cards з кожного попереднього review** (Days 8, 19, 31, 42) — це **спинний хребет** усього курсу через 50+ днів. Разом: ~90 cards, 30-bullet summary, defense rehearsal на 10 типових питань, повний mind-map.

## ⏱ Час
~180-210 хв (3-3.5 години). Можна розбити на 2 сесії: 90 хв ранок (Days 43-51 + top-10 з реview 8, 19) + 90-120 хв вечір (top-10 з review 31, 42 + defense rehearsal + mind-map).

## 🧠 Блок 1: Free Recall (40 хв)
**На чистому аркуші** напиши все, що пам'ятаєш по двох гілках без підглядання.

### Гілка A — Days 43-51 (Phase 5b + Phase 6 синтез):
1. **Feature Store** (Day 43) — навіщо, API, model_version tag.
2. **MLflow** (Day 44) — 3 components, params/metrics/artifacts, registry stages.
3. **Workflows** (Day 45) — DAG, Job vs Task, retry, early stopping.
4. **Cluster configs** (Day 46) — GPU vs CPU, spot, DBR LTS.
5. **Cost & Reproducibility** (Day 47) — 18-item checklist, $60-99 budget.
6. **Modern AL frontiers** (Day 48) — LLM-as-oracle, contrastive AL, prompt-AL.
7. **PhD Contribution** (Day 49) — 3-5 contributions, quantified deltas, limitations.
8. **Paper figures** (Day 50) — 2×2 grid, CI bands, color conventions, table format.
9. **PyTorch determinism** (Day 51) — 6+ flags, `set_deterministic` function.

### Гілка B — Top concepts з усього курсу (Days 1-42, через попередні reviews):
- **Foundations** (Days 1-8): IMDb 3-class, F1-macro, calibration.
- **AL Intro** (Days 9-19): pool-based loop, oracle simulated, seed selection.
- **AL Strategies** (Days 20-31): LC/Margin/Entropy, QBC, BALD, CoreSet, BADGE.
- **Statistics + Databricks** (Days 32-42): AULC, LE, bootstrap CI, paired t-test, Medallion, Delta.

Дай собі 30 хв на recall, 10 хв на порівняння з підсумком нижче.

<details>
<summary>Підсумок Days 43-51 (15 ключових концептів)</summary>

1. **Feature Store** — registry of ML features з PK lookup; наша `phd_imdb.silver.review_embeddings` (768-dim) з tag `model_version="all-mpnet-base-v2"`; `fe.log_model(training_set=...)` авто прив'язує модель → features.
2. **MLflow run-per-iteration** — `imdb_al_sentiment_{strategy}` experiment, ~198 runs total (3 страт × 22 iter × 3 seed), `step=iteration` для temporal chart, registry None→Staging→Production.
3. **Workflows** — `phd_imdb_al_experiment` DAG ~25 tasks; retry max 3 з exponential backoff; widgets для params; `dbutils.notebook.exit("STOP_SIGNAL")` для early stop.
4. **Cluster matrix** — Standard small ($1/h) для cleaning; GPU g4dn.2xlarge T4 ($2/h) для DistilBERT; Standard medium autoscale для inference 500K. **Spot saves 70%**.
5. **18-item reproducibility checklist** — A: Code+Env (5), B: Data (4), C: Random seeds (3), D: MLflow (3), E: Pipeline state (3). **Critical 3:** C1 seeds, D1-D3 MLflow, B3 Feature Store immutable.
6. **Cost** — $99 baseline Stanford 50K → $60 з spot + Feature Store reuse. **AL Loop 80-93% бюджету**.
7. **LLM-as-oracle (Bansal & Sharma 2024)** — GPT-4 ≥ human accuracy, $50 vs $5K на 50K. Загроза + можливість.
8. **Contrastive AL** — augmentation invariance score; State-of-art 2024: BADGE+Contrastive hybrid (Yuan 2024).
9. **Prompt-based AL (Margatina 2023)** — для ICL: AL вибирає which examples у prompt; similarity-based > uncertainty.
10. **PhD contributions** — 3-5; **headline:** "First production-grade Databricks AL implementation з BADGE 8.5× LE@90%, bit-by-bit reproducible, $60-99 USD". Quantified deltas, scope, limitations.
11. **Paper figure conventions** — 2×2 grid; learning curve з 95% CI band; Random=gray, BADGE=purple; zoom y-axis [0.75, 0.95]; alt-text для accessibility.
12. **Table 1 conventions** — booktabs, sorted by AULC desc, bold best per column, significance markers `*` `**` `***`, Bonferroni у caption.
13. **PyTorch determinism — 6+ flags:** `random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, `PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `use_deterministic_algorithms(True)`.
14. **Slowdown determinism** — 5-10% на training step; worth it для bit-by-bit reproducibility.
15. **3-tier oracle hierarchy** — Human (expensive, noisy) → LLM (cheap, hot frontier) → Simulated (free, deterministic, controlled).

</details>

<details>
<summary>Підсумок Days 1-42 (15 top concepts з попередніх reviews)</summary>

1. **IMDb 3-class oracle** — rating 1-4 → negative; 5-6 → neutral; 7-10 → positive. **Deterministic** = ключ PhD reproducibility.
2. **F1-macro для imbalanced** — average per-class F1 без weighting; **наша primary metric**.
3. **Calibration** — model probability відповідає accuracy; **uncertainty без calibration — bias**.
4. **Pool-based AL loop** — train → score pool → select top-K → oracle → repeat.
5. **Simulated oracle** — `sentiment_label` із `cleaned_reviews` через mapping rating → class. Free, fast, fair.
6. **Seed selection** — 500 examples через k-means diversity на SBERT embeddings; balanced across 3 classes.
7. **Strong baselines** — Random + Margin + Entropy + CoreSet — без них BADGE не valid.
8. **Uncertainty: LC/Margin/Entropy** — три варіанти; **Entropy** captures multi-class uncertainty best.
9. **QBC (Query By Committee)** — voting disagreement через ensemble; **expensive but solid**.
10. **BALD** — `H[p(y|x,D)] - E_θ[H[p(y|x,θ)]]` — epistemic uncertainty через MC-Dropout.
11. **CoreSet (k-Center greedy)** — diversity у embedding space; max-min distance to covered set.
12. **BADGE** — gradient embeddings × k-means++ → uncertainty + diversity in 1 method.
13. **AULC** — `Σ(f1_i + f1_{i+1})/2 · Δn_i / (n_max - n_min)`; normalised ∈ [0,1]; залежить від `n_max`.
14. **Label Efficiency** — `LE(τ) = labels_to_τ(Random) / labels_to_τ(strategy)`; **money number PhD**.
15. **Medallion + Delta** — 4 шари Bronze→Silver→ML→Gold; AL у Silver-ML interface; Time Travel `VERSION AS OF n` для reproducibility.

</details>

## 🃏 Блок 2: Flashcard mega-rapid-fire (60 хв)
~90 cards. Маркування:
- 🟢 згадав за <5с → пропусти
- 🟡 загаявся → повтори завтра
- 🔴 не згадав → повтори завтра + перечитай файл

### Section A: Days 43-51 (~50 cards)

**Feature Store (Day 43) — 7 cards**

| # | Q | A |
|---|---|---|
| 1 | Що таке Feature Store? | Реєстр ML-features з PK lookup, lineage, metadata поверх Delta. |
| 2 | Наша feature table? | `phd_imdb.silver.review_embeddings`, PK `review_id`, 768-dim. |
| 3 | Tag `model_version`? | `"all-mpnet-base-v2"` — для defense reproducibility. |
| 4 | `fe.log_model(training_set=...)`? | Авто-прив'язує модель → features у lineage. |
| 5 | Idempotency check FS? | `count(embeddings) == count(cleaned_reviews)` → SKIP. |
| 6 | Скільки часу FS заощаджує? | ~66 годин GPU (132 → 1 generation). |
| 7 | mode="merge" vs "overwrite"? | merge — idempotent додавання; overwrite — губить історію. |

**MLflow (Day 44) — 8 cards**

| # | Q | A |
|---|---|---|
| 8 | 3 компоненти MLflow? | Tracking + Models + Registry. |
| 9 | Convention experiment name? | `imdb_al_sentiment_{strategy}`. |
| 10 | Чому `step=iteration` критично? | Без нього всі точки злипаються в одну у learning curve UI. |
| 11 | Min 6 params на AL run? | `strategy, iteration, seed, num_labeled, learning_rate, model_name`. |
| 12 | Registry stages (DBR 14.3)? | None → Staging → Production → Archived. |
| 13 | Скільки runs у PhD? | ~198 (3 strategies × 22 iter × 3 seed). |
| 14 | `search_runs` для top-3? | `mlflow.search_runs(filter_string=..., order_by=["metrics.aulc DESC"], max_results=3)`. |
| 15 | MLflow + Delta = ? | Reproducibility pair: MLflow params + Delta Time Travel state. |

**Databricks Workflows (Day 45) — 7 cards**

| # | Q | A |
|---|---|---|
| 16 | Job vs Task? | Job = DAG; Task = одна execution unit. |
| 17 | 3 Workflows у нашому PhD? | `phd_imdb_setup`, `phd_imdb_al_experiment`, `phd_imdb_maintenance`. |
| 18 | Tasks у al_experiment? | ~25: bootstrap + 22 iter + promote + inference + aggregation. |
| 19 | Як передати params? | Widgets: `dbutils.widgets.get("strategy")`. |
| 20 | Early stopping? | `dbutils.notebook.exit("STOP_SIGNAL")`. |
| 21 | Retry policy? | max 3, exponential backoff 60s → 120s → 240s. |
| 22 | Чому Workflows над Airflow? | Native, no extra infra, intеgrates з MLflow/Delta. |

**Cluster configs (Day 46) — 7 cards**

| # | Q | A |
|---|---|---|
| 23 | GPU для якої фази? | Training DistilBERT + SBERT generation. |
| 24 | Який GPU для PhD? | g4dn.2xlarge (T4 16GB) — sweet spot. |
| 25 | Spot instances знижка? | 70-80% від on-demand. |
| 26 | Cluster Pool? | Pre-warmed idle pool; 30s start vs 3-5min cold. |
| 27 | TRANSFORMERS_CACHE? | `/dbfs/ml/transformers_cache` — інакше redundant downloads. |
| 28 | Cost per AL iteration? | ~$1.33 (40 min × $2/год GPU). |
| 29 | Total cost PhD? | $99 baseline / $60 з spot. |

**Cost & Reproducibility (Day 47) — 5 cards**

| # | Q | A |
|---|---|---|
| 30 | Скільки items checklist? | 18 (5 Code+Env + 4 Data + 3 Seeds + 3 MLflow + 3 Pipeline). |
| 31 | 3 critical items? | C1 (seeds через 5 lib), D1-D3 (MLflow discipline), B3 (FS immutable). |
| 32 | AL Loop % бюджету? | 80-93% ($92 з $99). |
| 33 | 3 seeds у PhD? | 42, 1337, 2024 — для Bootstrap CI variance. |
| 34 | 5-min reviewer check? | Pull repo → install reqs → restore Delta VERSION → re-run → compare MLflow. |

**Modern AL frontiers (Day 48) — 6 cards**

| # | Q | A |
|---|---|---|
| 35 | LLM-as-oracle central paper? | Bansal & Sharma 2024 NAACL. |
| 36 | GPT-4 cost vs human на 50K? | $50 vs $5K-25K. Accuracy ≥ human. |
| 37 | Contrastive AL score? | Embedding variance K augmentations; high std → query. |
| 38 | Prompt-based AL — що оптимізуєм? | Which examples у prompt for ICL (model frozen). |
| 39 | Foundation model AL? | Frozen RoBERTa-large + small LR head; better than fine-tune на ≤500 labels. |
| 40 | State-of-art 2024 text AL? | BADGE + Contrastive hybrid (Yuan 2024). |

**PhD Contribution (Day 49) — 6 cards**

| # | Q | A |
|---|---|---|
| 41 | Contribution vs description? | Contribution = новий + quantified + scoped + bounded. |
| 42 | 5 елементів contribution? | Артефакт, novelty, quantified delta, scope, limitations. |
| 43 | Sweet spot # contributions? | 3-5. |
| 44 | Тип твого PhD? | Empirical + System (E+S); не Theoretical. |
| 45 | Headline result template? | "We [verb] [artifact] [quantified delta], demonstrating [finding] under [constraints]." |
| 46 | 5 червоних прапорців overclaim? | Universal, SOTA, outperforms, novel, production-ready (без caveat). |

**Paper figures (Day 50) — 6 cards**

| # | Q | A |
|---|---|---|
| 47 | Standard AL figure format? | 2×2 grid, 4 datasets, learning curves з 95% CI bands. |
| 48 | Кольор Random / BADGE? | Random = gray `#7f7f7f`; BADGE = purple `#9467bd`. |
| 49 | X-axis linear чи log для AL? | Linear для ≤10K labels. |
| 50 | Y-axis zoom convention? | Zoomed (e.g., 0.75-0.95), не full [0,1]. |
| 51 | Sort Table 1 by? | AULC descending — best first. |
| 52 | Significance markers? | `*` p<0.05, `**` p<0.01, `***` p<0.001. |

**PyTorch determinism (Day 51) — 8 cards**

| # | Q | A |
|---|---|---|
| 53 | Чи достатньо `torch.manual_seed(42)`? | Ні. 6+ flags потрібні. |
| 54 | 3 Python RNGs? | `random.seed`, `np.random.seed`, `torch.manual_seed`. |
| 55 | `PYTHONHASHSEED=0`? | Fix Python hash → set/dict order consistent. |
| 56 | `CUBLAS_WORKSPACE_CONFIG=:4096:8`? | Forces cuBLAS deterministic; required для use_deterministic_algorithms на CUDA 10.2+. |
| 57 | `cudnn.deterministic` + `benchmark=False`? | Обидва: deterministic algorithm + disable autotuning. |
| 58 | Slowdown determinism? | ~5-10% per training step. |
| 59 | Multi-GPU і determinism? | Breaks: atomic ops, all-reduce order, gradient acc. Single-GPU only для PhD. |
| 60 | Skільки рядків `set_deterministic`? | ~15 lines: env vars + 3 RNGs + 4 CUDA flags. |

### Section B: Top-10 з прor reviews (~40 cards)

**Top-10 з Day 8 (Foundations) — 10 cards**

| # | Q | A |
|---|---|---|
| 61 | IMDb 3-class mapping? | rating 1-4 → negative; 5-6 → neutral; 7-10 → positive. |
| 62 | Stanford vs Kaggle datasets? | Stanford 50K binary; Kaggle 500K, 3-class через rating mapping. |
| 63 | Чому F1-macro над accuracy? | Imbalanced classes → accuracy biased; F1-macro per-class fair. |
| 64 | Tokens vs word embeddings? | Tokens = ints; embeddings = vectors (dense, semantic). |
| 65 | SBERT для чого? | Sentence-level embeddings (768-dim) для semantic search + AL. |
| 66 | DistilBERT vs BERT? | DistilBERT 67M params (vs BERT 110M); 60% faster, 97% performance. |
| 67 | Calibration definition? | Predicted prob ≈ actual accuracy у долго run. |
| 68 | ECE — що це? | Expected Calibration Error: weighted avg |confidence - accuracy| per bin. |
| 69 | Чому calibration важлива для AL? | Uncertainty (entropy) trusts model probs; uncalibrated → biased queries. |
| 70 | Why simulated oracle для PhD? | Deterministic, free, fair-across-strategies, reproducible. |

**Top-10 з Day 19 (AL Intro) — 10 cards**

| # | Q | A |
|---|---|---|
| 71 | Pool-based AL loop кроки? | Train → score pool → top-K → oracle → labeled++ → repeat. |
| 72 | Cold-start у AL? | Initial labeled = 0; bootstrap через diversity sampling. |
| 73 | Seed розмір у PhD? | 500 examples balanced через k-means clustering на SBERT. |
| 74 | Stratification seed? | Equal per class у seed → fair start всім strategies. |
| 75 | Real vs simulated oracle? | Real: human, noisy, expensive. Simulated: deterministic, free, replicable. |
| 76 | Чому baselines критичні? | "Виграти Random" — minimum bar; weak baselines artificially inflate results. |
| 77 | Як працює Random baseline? | Uniform sample batch_size з unlabeled_pool. |
| 78 | LC formula? | `LC(x) = 1 - max p(y|x)`. |
| 79 | Margin formula? | `Margin(x) = p(y_top1|x) - p(y_top2|x)` — small → uncertain. |
| 80 | Entropy formula? | `H(x) = -Σ p(y|x) log p(y|x)`. |

**Top-10 з Day 31 (AL Strategies) — 10 cards**

| # | Q | A |
|---|---|---|
| 81 | QBC ключова ідея? | Ensemble of models → high disagreement → query. |
| 82 | QBC агрегація? | Vote entropy or KL divergence між members. |
| 83 | BALD intuition? | "Model unsure, but different models disagree" — epistemic uncertainty. |
| 84 | MC-Dropout? | Dropout at inference T times → distribution of predictions. |
| 85 | CoreSet algorithm? | k-Center greedy: max-min distance to covered set. |
| 86 | BADGE ключова ідея? | Gradient embeddings × k-means++ → uncertainty + diversity. |
| 87 | BADGE gradient формула? | `g(x) = (p(y|x) - 1_y) ⊗ h(x)` — last-layer gradient. |
| 88 | k-means++ vs random init? | Probabilistic selection by distance²; provably better clustering. |
| 89 | 6 AL failure modes? | Cold-start, poor calibration, redundancy, noisy oracle, dist shift, model transfer. |
| 90 | AL vs SSL — комплементарні? | Так: AL = "які labels"; SSL = "use unlabeled"; hybrid = AS-SL. |

**Top-10 з Day 42 (Stats + Databricks) — 10 cards**

| # | Q | A |
|---|---|---|
| 91 | AULC формула? | `Σ(f1_i + f1_{i+1})/2 · Δn_i / (n_max - n_min)`. |
| 92 | Label Efficiency formula? | `LE = labels_to_τ(Random) / labels_to_τ(strategy)`. |
| 93 | Bootstrap CI principle? | Resample with replacement → statistic per resample → distribution. |
| 94 | Paired t-test — чому? | Same seeds across strategies → eliminates seed effect → tighter test. |
| 95 | Bonferroni при K=8? | `α_corrected = 0.05/8 = 0.00625`. |
| 96 | 4 шари Medallion? | Bronze → Silver → ML → Gold. |
| 97 | Де живе AL у Medallion? | Silver-ML interface; мутує labeled_pool, unlabeled_pool, al_query_batch, al_iteration_log. |
| 98 | Delta Time Travel? | `VERSION AS OF n` — відтворити стан на будь-яку ітерацію. |
| 99 | VACUUM retention safe для PhD? | 365 днів (8760 hours); default 7 днів — defense-killer. |
| 100 | 3-level UC namespace? | `catalog.schema.table` — `phd_imdb.silver.labeled_pool`. |

## 🎤 Блок 3: Defense Rehearsal — 10 типових питань (40 хв)

**Без підглядання, дай 30-60 секундну відповідь на кожне. Запиши.**

### Q1: "У 30 секундах: що нового у вашій роботі? 3 contributions."

<details><summary>Швидка відповідь</summary>
"Three contributions. **First**: first systematic empirical comparison of 5 AL strategies on 3-class IMDb sentiment via DistilBERT, BADGE 8.5× label efficiency at 90% F1. **Second**: production-grade Databricks reference implementation, 2 weeks → 4 hours time-to-experiment, bit-by-bit reproducible. **Third**: simulated oracle methodology complementing LLM-oracle (Bansal 2024) and human-oracle approaches."
</details>

### Q2: "Чому ви не використали GPT-4 як oracle?"

<details><summary>Швидка відповідь</summary>
"Methodological decision для controlled-environment fair comparison. LLM-oracle вводить 3 confounding variables: non-determinism (server-side), API version drift, rate-limit race conditions. Наша methodology applicable до LLM-oracle через caching layer; explicit future work у journal extension."
</details>

### Q3: "Чи bit-by-bit reproducible? Покажіть `set_deterministic`."

<details><summary>Швидка відповідь</summary>
Recite: `os.environ["PYTHONHASHSEED"]="0"; os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"; random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s); cudnn.deterministic=True; cudnn.benchmark=False; torch.use_deterministic_algorithms(True)`. Slowdown ~10%, verified pytest.
</details>

### Q4: "Як ви корегуєте multiple comparisons?"

<details><summary>Швидка відповідь</summary>
"K=4 paired tests (BADGE vs Random/Margin/Entropy/CoreSet). Bonferroni: α_corrected = 0.05/4 = 0.0125. BADGE p<0.001 << 0.0125 → significant. Cohen's d=1.2 (large effect). Alternative considered: Holm (sequential), BH/FDR — also significant; Bonferroni для most conservative claim."
</details>

### Q5: "Скільки коштував експеримент?"

<details><summary>Швидка відповідь</summary>
"$60-99 USD. Baseline Stanford 50K: $99. З spot instances: $60. AL Loop — 80-93% бюджету. Optimizations: spot (-70%), Feature Store reuse (1 vs 132 generations), cluster pools (-30s cold start). Documented у MLflow tags per run."
</details>

### Q6: "Як ваш AL змінив архітектуру Medallion?"

<details><summary>Швидка відповідь</summary>
"Не змінив. AL живе у Silver-ML interface — мутує 4 silver-таблиці (`labeled_pool` MERGE, `unlabeled_pool` DELETE, `al_query_batch` OVERWRITE, `al_iteration_log` APPEND). Immutable: Bronze, `cleaned_reviews`, `review_embeddings`, `test_set`. Замінити BADGE на BALD = тільки нові MLflow runs, не Bronze/Silver-immutable."
</details>

### Q7: "Чому BADGE, а не contrastive AL чи foundation-model AL?"

<details><summary>Швидка відповідь</summary>
"BADGE — representative state-of-classical AL для DistilBERT fine-tuning, fair comparison з Ash et al. 2020 BADGE paper (binary tasks) — ми extended до 3-class. Contrastive AL (Margatina 2021) — паralel research line, потребує augmentation pipeline outside scope. Foundation-model AL (frozen RoBERTa + LR) — теж паралель, methodology applicable через Feature Store swap. Both — future work у journal extension."
</details>

### Q8: "Покажіть main figure. Чому x-axis linear, які colors?"

<details><summary>Швидка відповідь</summary>
"X-axis linear — range 1 order magnitude (500-5000), log compress early region де AL показує separation. Colors: Random=gray (baseline convention), BADGE=purple distinctive, Entropy=orange, CoreSet=red, Margin=blue. Color-blind safe `tab10` palette. Same colors across all figures. Print-safe (line styles distinguish at B&W)."
</details>

### Q9: "Як reviewer 2 може перевірити вашу reproducibility за 5 хвилин?"

<details><summary>Швидка відповідь</summary>
"5 кроків: (1) git clone → requirements.txt → CUDA 12.1 pinned; (2) Databricks workspace через UC Sharing → 198 MLflow runs; (3) Pick один run → see params (seed=42, iteration=15, feature_table_version=0); (4) RESTORE TABLE silver.labeled_pool TO VERSION AS OF 14; (5) re-run iteration → assert accuracy == MLflow.metric.accuracy (±1e-6). Через determinism setup — bit-by-bit identical."
</details>

### Q10: "Які limitations вашої роботи?"

<details><summary>Швидка відповідь</summary>
"Four scope boundaries (не failures). (1) Dataset: 3-class IMDb only; GLUE extension future. (2) Single paradigm: DistilBERT fine-tuning; foundation-model and prompt-AL out of scope. (3) Simulated oracle: не models human label noise (Kappa 0.7-0.85). (4) Seed count: 3 seeds; ≥10 для rare-event statistical guarantees deferred to journal."
</details>

## 🎨 Блок 4: Mind-map (30 хв)

**Намалюй на ВЕЛИКОМУ аркуші (A3+) — весь курс на одному:**

```
                                ┌────────────────────────┐
                                │   PhD DEFENSE READY    │
                                └────────────┬───────────┘
                                             │
        ┌────────────────────────────────────┼────────────────────────────────────┐
        │                                    │                                    │
        ▼                                    ▼                                    ▼
╔═══════════════╗                  ╔═════════════════╗                  ╔═══════════════════╗
║ FOUNDATIONS   ║                  ║   AL THEORY     ║                  ║  AL STRATEGIES    ║
║  Days 1-8     ║                  ║  Days 9-19      ║                  ║   Days 20-31      ║
╠═══════════════╣                  ╠═════════════════╣                  ╠═══════════════════╣
║ IMDb 3-class  ║                  ║ Pool-based loop ║                  ║ LC/Margin/Entropy ║
║ SBERT + Distil║                  ║ Oracle sim      ║                  ║ QBC, BALD         ║
║ F1-macro      ║                  ║ Seed selection  ║                  ║ CoreSet, BADGE    ║
║ Calibration   ║                  ║ Strong baselines║                  ║ Pitfalls          ║
╚═══════════════╝                  ╚═════════════════╝                  ╚═══════════════════╝
        │                                    │                                    │
        └────────────────┬───────────────────┴───────────────────┬────────────────┘
                         │                                       │
                         ▼                                       ▼
                ╔══════════════════╗                  ╔═══════════════════════╗
                ║   STATISTICS     ║                  ║   DATABRICKS          ║
                ║  Days 32-36      ║                  ║  Days 37-46           ║
                ╠══════════════════╣                  ╠═══════════════════════╣
                ║ AULC             ║                  ║ Medallion 4 layers    ║
                ║ Label Efficiency ║                  ║ Delta Lake + Time     ║
                ║ Bootstrap CI     ║                  ║   Travel + MERGE      ║
                ║ Paired t-test    ║                  ║ Unity Catalog         ║
                ║ Bonferroni/Holm  ║                  ║ Auto Loader           ║
                ║ Comparison table ║                  ║ Feature Store         ║
                ╚══════════════════╝                  ║ MLflow + Workflows    ║
                         │                            ║ Clusters + Spot       ║
                         └─────────────┬──────────────╝                       ║
                                       │                                       ║
                                       ▼                                       ║
                            ╔══════════════════════╗                          ║
                            ║   PhD SYNTHESIS      ║◄─────────────────────────╝
                            ║   Days 48-54         ║
                            ╠══════════════════════╣
                            ║ Modern AL frontiers  ║
                            ║ PhD contributions    ║
                            ║ Paper figures/tables ║
                            ║ PyTorch determinism  ║
                            ║ Defense Q&A          ║
                            ║ Master flashcards    ║
                            ╚══════════════════════╝
```

**Лінії зв'язку з підписами (намалюй стрілки):**

1. **Foundations ↔ AL Theory:** "Калібрована модель → uncertainty trustworthy → AL working."
2. **AL Theory ↔ AL Strategies:** "Pool loop infrastructure → 5 strategies plug-in".
3. **AL Strategies ↔ Statistics:** "5 strategies → AULC + LE comparison → Table 1".
4. **Statistics ↔ Databricks:** "AULC + LE materialised у `gold.al_learning_curve` + `gold.al_efficiency_summary`".
5. **Databricks ↔ PhD synthesis:** "Production-grade pipeline → contribution #2; reproducibility infrastructure → contribution #4."
6. **Foundations ↔ PhD synthesis:** "IMDb 3-class oracle → contribution #1 + contribution #3 (simulated oracle methodology)."
7. **AL Strategies ↔ PhD synthesis:** "BADGE 8.5× LE → headline result + Modern AL frontiers positioning."
8. **Statistics ↔ PhD synthesis:** "Bootstrap CI + Bonferroni → paper figures/tables".

**Reproducibility як cross-cutting:**
- Determinism (Day 51) → ALL training runs.
- MLflow (Day 44) → ALL experiments.
- Delta Time Travel (Day 38) → ALL data state.
- Feature Store immutable (Day 43) → ALL features.

Сфотографуй mind-map. **Прикріпи на стіну до defense day.**

## 🎤 Блок 5: Teach-it-back (15 хв)
Запиши (голосом ~15 хв) повне пояснення курсу:

**Скелет (поясни у такому порядку):**

1. **(2 хв) Foundation:** "Я класифікую IMDb рецензії на 3 класи через DistilBERT fine-tuning з simulated oracle."

2. **(2 хв) AL motivation:** "Замість labeling 50K рецензій ($5K human), я використовую Active Learning — query 5000 informative examples, achieve same accuracy."

3. **(3 хв) AL strategies сравнение:** "Я compared 5 стратегій: Random baseline, Margin/Entropy uncertainty, CoreSet diversity, BADGE hybrid (uncertainty + diversity through gradient embeddings + k-means++). BADGE wins: 8.5× label efficiency at 90% F1."

4. **(3 хв) Production infrastructure:** "Implemented на Databricks Medallion architecture — Bronze raw, Silver cleaned + AL state, ML MLflow runs, Gold PhD-tables. Delta Lake Time Travel для bit-by-bit reproducibility."

5. **(2 хв) Statistics rigor:** "Bootstrap CI з 3 seeds, paired t-test з Bonferroni K=4 correction, AULC + LE як money numbers. P < 0.001 для BADGE vs Random."

6. **(2 хв) Modern context:** "Я positioning vs 2024 frontiers: LLM-as-oracle (Bansal 2024), contrastive AL (Margatina 2021), prompt-AL (Margatina 2023). Naša methodology applicable до всіх через caching layer + Feature Store swap."

7. **(1 хв) Contributions:** "3 contributions: empirical comparison на 3-class IMDb, Databricks reference implementation, simulated oracle methodology."

**Критерій успіху:** вкладаєшся у 15 хв, не плутаєш ім'я BADGE з CoreSet, можеш recite headline number "BADGE 8.5× LE at 90% F1" без вагання.

## 🔥 Слабкі місця → план

- [ ] 🔴 cards → завтра вранці перш ніж Day 53.
- [ ] Найслабша тема → перечитати конкретний файл сьогодні вночі 20 хв.
- [ ] Якщо плутаєш `cudnn.deterministic` vs `benchmark=False` → передивись Day 51.
- [ ] Якщо не пам'ятаєш `CUBLAS_WORKSPACE_CONFIG=:4096:8` → Day 51, recite 3 рази.
- [ ] Якщо не пам'ятаєш headline number "8.5×" → Day 49, повтори headline result.
- [ ] Якщо не recite `set_deterministic` за 90 секунд → Day 51 + practice 10×.
- [ ] Якщо плутаєш Bonferroni K vs α_corrected → Day 35 + Day 50.
- [ ] Якщо не пам'ятаєш Medallion 4 layers → Day 37.

**Червоні прапорці:**
- Понад 30 🔴 → проходь Days 43-51 заново (9 днів × 1 год = 1 weekend).
- Не recite headline result без підглядання → practice 5× per day до Day 54.
- Не recite `set_deterministic` → practice on whiteboard 3× per day.
- Не можеш пояснити "what's new" у 30 секунд → re-read Day 49.

## 🎓 PhD-зв'язок

Day 52 — **завершальна консолідація** перед Day 53 (Defense Q&A) та Day 54 (Final project — master flashcards). На цьому етапі ти повинен:

1. **Recite headline result** verbatim ("BADGE 8.5× LE @90% F1, $60-99 USD, bit-by-bit reproducible на Databricks").
2. **Recite `set_deterministic`** функцію на whiteboard.
3. **Recite 3 contributions** у 1 реченні кожне.
4. **Назвати 10 типових defense questions** і дати 30-60 секундні відповіді.
5. **Намалювати mind-map курсу** на A3 без підглядання.

Якщо ВСІ 5 — defense ready. Якщо хоч одне fails → focus на цей gap до Day 54.

**Slides paper'у з coverage у Days 43-51:**

- **Methods → Infrastructure:** Feature Store + MLflow + Workflows + Clusters → Days 43-46.
- **Methods → Reproducibility:** 18-item checklist + determinism flags → Days 47, 51.
- **Related Work:** Modern AL frontiers (LLM-oracle, contrastive, prompt, foundation) → Day 48.
- **Contributions:** 3-5 contributions framing → Day 49.
- **Results → Main Figure:** learning curves + CI bands → Day 50.
- **Results → Main Table:** AULC + LE + p-value + significance markers → Day 50.
- **Defense Q&A:** усі 10 типових питань → Day 53 (наступний).

---

> **Готовий до Day 53 (Defense Q&A) і Day 54 (Final project)?** Перед тим:
> - (а) recite 3 contributions verbatim без вагання?
> - (б) recite headline result із 4 quantified numbers ("8.5×", "$60-99", "bit-by-bit", "3-class")?
> - (в) recite `set_deterministic` функцію на whiteboard за 90 секунд?
> - (г) намалював mind-map A3 без підглядання?
> - (д) пройшов 10 defense questions у Block 3 за <10 хв total?
>
> Якщо ВСЕ — **defense ready** → Day 53. Якщо ні — добери gaps перед Day 53.

**Phase 6 progress:**
- ✅ Days 48-51 нової теорії (Modern AL, PhD contribution, Paper figures, PyTorch determinism).
- ✅ Day 52 (REVIEW-5) — 90 flashcards consolidated.
- ⏭ Day 53 — Defense Q&A (30+ questions, STAR-format answers).
- ⏭ Day 54 — Final project (master flashcards CSV + defense rehearsal).

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Days 1-51 (весь курс). Особливо: Day 8, 19, 31, 42 (попередні reviews) — top-10 cards звідти у Block 2. Days 43-51 — full coverage.
- 🔜 **Розвивається у:** Day 53 (`53_defense_qa.md`) — 30+ defense Q&A з STAR-format; Day 54 (`54_project_master_review.md`) — master flashcards CSV з усіх 53 днів + final assessment.
- 🎓 **PhD-зв'язок:** Day 52 — **критичний break-point** перед defense. Без нього ти підеш на захист з fragmented knowledge — конкретні теми пам'ятаєш, але **зв'язки між ними** size. З Day 52 — **integrated picture**: course як ОДИН ПРЕДМЕТ, contributions як ОДНА HISTORY, defense як ОДНА CONVERSATION. Це **integration signal** для комісії.
