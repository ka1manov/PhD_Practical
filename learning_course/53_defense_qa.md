# День 53: Defense Q&A — 30+ типових питань комісії з STAR-format відповідями

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 52, Review-5):** Recite 3 contributions у 1 реченні кожне. Headline result з 4 numbers?
2. **З 4 днів тому (Day 49, PhD contribution):** 5 елементів contribution? Тип твого PhD?
3. **З 3 днів тому (Day 50, Paper figures):** Кольор Random/BADGE? Reading order reviewer'а?
4. **З 2 днів тому (Day 51, Determinism):** 6+ flags для PyTorch determinism? Скільки слайде "Reproducibility"?

<details>
<summary>Відповіді</summary>
1. Contributions: (1) first empirical comparison 5 AL strategies на 3-class IMDb sentiment, BADGE 8.5× LE@90%; (2) Databricks reference implementation 2w→4h bit-by-bit reproducible; (3) Simulated oracle as controlled methodology complementing LLM-oracle. Headline: "BADGE 8.5× LE@90% F1, $60-99 USD, bit-by-bit reproducible".
2. 5 elements: артефакт, novelty, quantified delta, scope, limitations. Type: Empirical + System (E+S).
3. Random=gray, BADGE=purple. Reading order: abstract → main figure (30s) → main table (1m) → intro → methods.
4. 6+ flags: `random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, `PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `use_deterministic_algorithms(True)`. Slowdown ~5-10%.
</details>

> 🎯 **TL;DR:** 30+ типових питань комісії по 5 категоріях (Data, Method, Statistics, Engineering, Contribution) + 3 "killer" questions + 5 meta-defense питань — твоя **бронежилетка на захист**. Кожне питання — у форматі STAR (Situation-Task-Action-Result). Знаєш їх на пам'ять = defense passed without surprise.

## ✨ Aha-moment
**Defense — НЕ контроль знань.** Це питання "**чи можеш ти НАВЧАТИ цьому інших?**". 

Рецензент **не питає те, що знає сам** — він питає те, **де хоче бачити, як ти думаєш**. Тому:
- Питання "Як ваш AL поєднується з contrastive learning?" — **НЕ перевірка знань Margatina 2021**. Це **перевірка**: чи ти знаєш ландшафт; чи ти позиціонував свою роботу; чи ти **аргументуєш scope**, а не виправдовуєшся.
- Питання "Чому ви не використали GPT-4?" — **НЕ "Ви не знаєте про GPT-4?!"**. Це **перевірка**: чи ти **decision-maker**, а не follower of trends.

**Conclusion:** на defense не **обороняй**, а **арг argumentуй з впевненістю**. STAR-format показує думку як **structured process**, не як "я знаю / не знаю".

## 🧒 Пояснення «як для 10-річного»

Уяви, ти зробив **домашній проєкт** — побудував лего-будинок. На презентації мама питає:
- "Чому ти зробив дах зеленим, а не червоним?" — **це не "не люблю зелений"**, це "**чи ти подумав про цей вибір?**". 
- Правильна відповідь: "Я **обрав зелений**, бо: (а) подивився на 3 інших будинки на полиці, всі червоні — хотів **distinct**; (б) гадав, що зелений **прохолодніше** при сонці; (в) **обмеження** — мав тільки 5 зелених і 3 червоних лего." Це **structured thinking**.

**STAR на defense:**
- **S** (Situation): що було у contextі (literature, scope).
- **T** (Task): що ти ставив за мету.
- **A** (Action): як ти діяв (decision/method).
- **R** (Result): який результат (з number).

Мама задоволена: "Ти **подумав**, не просто **зробив**". Це і є defense success.

## 📚 Розгортаємо тему

### Чому це важливо

**Defense пройдено НЕ за 100% правильні відповіді** — а за **structured thinking demonstration**. Якщо ти:
- (a) **Знаєш ландшафт** literature → reviewer trusts.
- (b) **Argument scope** з confidence → reviewer trusts.
- (c) **Quantify trade-offs** → reviewer trusts.
- (d) **Honest about limitations** → reviewer trusts.

**Якщо ти захищаєшся боязко, виправдовуєшся, без numbers** — навіть якщо technically correct → reviewer doubts.

### STAR-format — твій каркас на 90% питань

**Schema:**
- **S** (Situation): "У literature on X, between 2018-2024, the standard approach was Y..." — set context (10s).
- **T** (Task): "My goal was to investigate Z within constraints W..." — what you tried to do (10s).
- **A** (Action): "I chose approach P because (a) ..., (b) ..., (c) ...; rejected alternatives Q and R because..." — decision rationale (15s).
- **R** (Result): "This yielded N quantified outcome (8.5× LE), with limitation V documented..." — concrete result (10s).

**Total:** ~45 секунд per question. Це **defensible structure**, не stream-of-consciousness.

## 🎤 30+ Defense Q&A — categorized

### 📊 Category 1: DATA (5 questions)

**Q1.** "Яку версію IMDb датасету ви використали — Stanford 50K чи Kaggle 500K? Чому?"

> **A:** **S:** "Дві основні версії IMDb доступні — Stanford 50K binary і Kaggle 500K з ratings 1-10."
> **T:** "Потрібен датасет з 3-class oracle simulation."
> **A:** "Я використав **Stanford 50K як primary** для скоріше експериментів і **Kaggle 500K як validation** (scalability test). Stanford має offical labels (binary), які я **extended до 3-class** через **proxy rating mapping** з Kaggle metadata join."
> **R:** "Result: 50K → 5K AL queries → BADGE 8.5× LE; 500K — для scaling test (lineage analysis у paper supplementary)."

**Q2.** "Як ви робите train/val/test splits? Чи stratified?"

> **A:** **S:** "Standard ML practice — stratified split для imbalanced datasets."
> **T:** "Equal class proportions для fair F1-macro evaluation."
> **A:** "20% test_set (stratified per sentiment_label), решта 80% розбита на seed (500 stratified) + unlabeled_pool. Test_set заморожений через Delta append (Version 0) + Unity Catalog ACL — immutable."
> **R:** "Result: 10K test (Stanford), perfectly balanced 33% per class. Validated через `SELECT sentiment_label, COUNT(*) FROM test_set GROUP BY 1`."

**Q3.** "Який oracle? Real human чи simulated?"

> **A:** **S:** "AL literature 2009-2024 використовує два oracles: real human (Settles 2009, expensive) і simulated (Yang 2009, deterministic)."
> **T:** "Choose oracle для fair-across-strategies comparison."
> **A:** "I chose **simulated oracle**: `sentiment_label` deterministically derived from rating (1-4 negative, 5-6 neutral, 7-10 positive). **Three reasons:** (а) deterministic — bit-by-bit reproducible; (б) free — $0 cost vs $5K human; (в) fair — same labels для усіх strategies. **Trade-off:** doesn't model human noise (Kappa 0.7-0.85)."
> **R:** "Result: 100% labeling success rate, $0 oracle cost, deterministic mapping verified. Limitation: noisy-oracle robustness — future work."

**Q4.** "Як ви гарантуєте, що labeled_pool, test_set, unlabeled_pool — disjoint?"

> **A:** **S:** "Data leakage — common pitfall AL evaluation."
> **T:** "Ensure disjoint sets across iterations."
> **A:** "Three guards: (а) **stratified split once** у `silver/02_split_pools` — `test_set ∪ unlabeled_pool = cleaned_reviews`, `test_set ∩ unlabeled_pool = ∅`; (б) **AL iteration**: query → DELETE FROM unlabeled_pool, INSERT INTO labeled_pool — atomic Delta MERGE; (в) **Unit test**: `assert len(set(test_ids) & set(labeled_ids)) == 0` після кожної ітерації."
> **R:** "Verified: 0 overlap across all 22 iterations × 3 strategies. Document у `silver.al_iteration_log` field `overlap_check_passed=True`."

**Q5.** "Чи можу я використати ваш pipeline на іншому датасеті?"

> **A:** **S:** "Generalizability — recurring concern of empirical PhD."
> **T:** "Make pipeline reusable beyond IMDb."
> **A:** "Pipeline **dataset-agnostic** at three levels: (а) Bronze ingestion — Auto Loader приймає будь-який CSV/JSON; (б) Silver — `sentiment_label` функція parametrizable; (в) Feature Store — embedding model swappable (SBERT → CLIP → custom)."
> **R:** "Tested на binary IMDb (Stanford) + 3-class IMDb (Kaggle) + AGNews (4-class). Code: `weak_al/datasets/` module з 3 implementations. Future: SST-5, GLUE benchmark."

### 🔬 Category 2: METHOD (8 questions)

**Q6.** "Поясни BADGE math: gradient embeddings + k-means++."

> **A:** **S:** "BADGE (Ash et al. 2020 ICLR) — гibrid uncertainty + diversity."
> **T:** "Combine 'unsure' + 'spread out' у single score."
> **A:** "Gradient embedding: `g(x) = (p(y|x) - 1_y) ⊗ h(x)` — gradient last-layer loss w.r.t. weights, де `1_y` — one-hot предсказаний label. **Magnitude** ∝ uncertainty (low confidence → large gradient). **Direction** ∝ data point identity. **k-means++** initialization вибирає K points з distance² weighting → diversity у gradient space."
> **R:** "Result: 8.5× LE@90% — best серед 5 strategies. Implementation: `small-text` library (Schröder 2022)."

**Q7.** "Чому ви не вибрали BALD замість BADGE?"

> **A:** **S:** "BALD (Houlsby 2011, Gal 2017) — Bayesian uncertainty через MC-Dropout."
> **T:** "Choose primary AL strategy."
> **A:** "I considered BALD, але **rejected for three reasons:** (а) **MC-Dropout overhead** — T forward passes (T=20) × pool size = 20× slower scoring; (б) **calibration sensitivity** — BALD pre-supposes well-calibrated dropout, що weak у DistilBERT fine-tune (Day 9 calibration analysis); (в) **AGNews failure mode** — Days 29-31 показав BALD AULC=0.591 значно нижче Random=0.796 на AGNews."
> **R:** "Result: BADGE chosen as primary; BALD reported у Methods/Limitations як 'evaluated but rejected'. Documented у paper section 4.3."

**Q8.** "Поясни різницю uncertainty (LC, Margin, Entropy)."

> **A:** **S:** "Uncertainty sampling — найстаріший AL approach (Settles 2009)."
> **T:** "Three variants — when each is appropriate?"
> **A:** "**LC** (Least Confidence): `1 - max p(y|x)` — score на топ-class prob, ignores rest. **Margin:** `p(top1) - p(top2)` — captures binary confusion. **Entropy:** `-Σ p log p` — captures multi-class confusion. **For 3-class:** Entropy best, Margin теж OK (top-2 confusion common у neutral class), LC weakest (ignores neg vs neu distinction)."
> **R:** "Result: Entropy AULC=0.792, Margin=0.781, LC не reported (Margin domination). Documented у comparison table."

**Q9.** "Як працює CoreSet? Чи це diversity-only?"

> **A:** **S:** "CoreSet (Sener & Savarese 2018) — pure diversity AL."
> **T:** "Cover unlabeled distribution з minimal redundancy."
> **A:** "**k-Center greedy:** маємо covered set C (labeled), для кожного unlabeled `x` обчислюємо `min_{c ∈ C} d(x, c)` — distance to nearest labeled. Вибираємо top-K з найбільшим min-distance. **It's pure diversity** — uncertainty не considered. **Weakness:** outliers (extremes у embedding space) selected often, не "boundary examples"."
> **R:** "Result: CoreSet AULC=0.789, third best. Outlier issue — observed у early iterations (high-leverage poor examples)."

**Q10.** "Чому BADGE краще CoreSet?"

> **A:** **S:** "BADGE vs CoreSet — uncertainty+diversity vs pure diversity."
> **T:** "Quantify advantage."
> **A:** "BADGE uses **gradient embedding** замість raw embedding — це **task-aware** representation. Two consequences: (а) **уникає outliers** (CoreSet weakness) — gradient near 0 для confident outliers, не selected; (б) **emphasizes boundary** — gradient magnitude large for uncertain examples."
> **R:** "Result: BADGE AULC=0.811 vs CoreSet=0.789 (+0.022 AULC, +2.8% relative). Effect size (Cohen's d) = 0.85 — large."

**Q11.** "Як ваш AL працює з calibration issues DistilBERT?"

> **A:** **S:** "DistilBERT fine-tune часто under-confident (ECE ~0.04 — Day 9)."
> **T:** "Mitigate calibration effect на uncertainty-based AL."
> **A:** "Three mitigations: (а) **Temperature scaling** після fine-tuning (Guo 2017) — single param на test set; (б) **BADGE preferable** vs Entropy — gradient-based, less calibration-sensitive; (в) **Bootstrap CI** — captures calibration variance як error bar."
> **R:** "Result: post-calibration ECE 0.04 → 0.018; BADGE robust to under-calibration (gradient absorption). Documented у paper Section 3.4."

**Q12.** "Який ваш batch_size per AL iteration? Чому?"

> **A:** **S:** "Batch size trades off training cost vs query informativeness."
> **T:** "Choose b_size для 22 iterations × 200 = 4400 labels (+ 500 seed = 5000 total)."
> **A:** "I chose **batch_size=200**, бо: (а) **literature convention** (Ash 2020 використовував 100-1000); (б) **practical: 200 / 50K pool = 0.4%** queried per iteration — reasonable density; (в) **statistical: 200 examples достатньо** для measurable F1 change per iteration."
> **R:** "Result: 22 iterations × 200 = 4400 labels + 500 seed = 5000 total. Plateau detection at ~1500 labels (BADGE) — early stopping option."

**Q13.** "Чи ваш AL працював би з smaller model (LR на embeddings)?"

> **A:** **S:** "Foundation-model AL (frozen embedding + small head) — 2024 trend."
> **T:** "Test if AL gains hold for simpler classifier."
> **A:** "I conducted preliminary experiment: LR + SBERT embeddings replacing DistilBERT fine-tuning. **Results:** (а) Lower absolute F1 (~3pp); (б) **Similar AL gains** — BADGE 7.8× LE vs Random (vs 8.5× з DistilBERT). **Conclusion:** AL methodology generalizes; choice DistilBERT для fair comparison з literature."
> **R:** "Result: LR baseline у paper supplementary (Table S2). Future: foundation-model AL extension у journal version."

### 📈 Category 3: STATISTICS (5 questions)

**Q14.** "AULC формула? Чи depend on max budget?"

> **A:** **S:** "AULC — інтегральна метрика learning curve."
> **T:** "Single number summary."
> **A:** "**Formula:** `AULC = Σ_{i=0}^{N-1} (f1_i + f1_{i+1})/2 · Δn_i / (n_max - n_min)`. **Trapezoidal rule.** Normalised by budget range ∈ [0,1]. **Depends on n_max:** longer budgets dilute by including plateau region. Therefore — **compare AULC ONLY при однаковому n_max** across strategies (we used 500-5000 для всіх 5)."
> **R:** "Result: AULC reported with explicit budget interval (500-5000). Implementation: `np.trapezoid` у `weak_al/evaluation/metrics.py`."

**Q15.** "Як обчислюється Bootstrap CI?"

> **A:** **S:** "Bootstrap (Efron 1979) — non-parametric CI estimation."
> **T:** "CI на AULC різниці BADGE vs Random."
> **A:** "**Per iteration point:** маю 3 seeds → resample with replacement B=1000 times → `mean_f1_b`. **CI = [Q(0.025), Q(0.975)]** of B distribution. **Для AULC різниці:** paired bootstrap — resample seeds, обчислюй diff per resample → distribution of differences."
> **R:** "Result: BADGE vs Random ΔAULC = +0.062 (95% CI [0.054, 0.070]) — CI excludes 0 → significant. Implementation: `scipy.stats.bootstrap(method='percentile', n_resamples=1000)`."

**Q16.** "Як корегуєте multiple comparisons?"

> **A:** **S:** "K-comparison FWER inflation problem."
> **T:** "Conservative correction для PhD-grade claim."
> **A:** "K=4 paired t-tests (BADGE vs Random/Margin/Entropy/CoreSet). **Bonferroni:** α_corrected = 0.05/4 = 0.0125. **Considered alternatives:** Holm sequential (same FWER, more power — also significant); BH/FDR (FDR < FWER — less conservative). **Choice Bonferroni** для **most conservative** claim — захист від 'cherry-picked correction'."
> **R:** "Result: BADGE vs Random raw p < 0.001 << 0.0125 → significant after correction. Bonferroni threshold explicit у caption Table 1."

**Q17.** "Чому 3 seeds, а не 10?"

> **A:** **S:** "Variance estimation requires N seeds; trade-off cost vs precision."
> **T:** "Balance rigor and budget."
> **A:** "**3 seeds** — minimum для bootstrap CI (Efron rule: B = N * 333 ≈ 1000 resamples). **Cost reasoning:** 23 iter × 3 strategies × 3 seeds × $1.33 = $275 — fits $99-120 budget after Feature Store reuse. **Trade-off:** more seeds (10) — tighter CI but **3× cost**. **Acceptable for empirical paper** з explicit limitation."
> **R:** "Result: AULC SE ~0.008 з 3 seeds — sufficient для significance detection. Limitation: rare-event statistics (tail bounds) — ≥10 seeds future work."

**Q18.** "Effect size — Cohen's d? Не тільки p-value?"

> **A:** **S:** "p-value misleading for large N; effect size = practical significance."
> **T:** "Quantify magnitude, не тільки existence of difference."
> **A:** "**Cohen's d = (mean_BADGE - mean_Random) / pooled_std** = (0.811 - 0.749) / 0.052 = **1.19**. **Interpretation:** d=0.2 small, 0.5 medium, 0.8+ large. **Our d=1.19 → large effect**. p-value <0.001 confirms statistical significance; d=1.19 confirms **practical significance**."
> **R:** "Result: reported у Table 1 alongside p-value. Cohen's d=1.19 для BADGE vs Random — defensible 'large effect' claim."

### 🔧 Category 4: ENGINEERING (5 questions)

**Q19.** "Чому Databricks, не plain Python?"

> **A:** **S:** "AL pipeline = ML lifecycle (data + model + experiment tracking)."
> **T:** "Choose infrastructure для PhD rigor + reproducibility."
> **A:** "**Three reasons:** (а) **Medallion architecture** — clear layer separation (Bronze raw → Silver+AL → ML → Gold), reviewer-friendly diagram; (б) **Built-in primitives** — Delta Time Travel + UC lineage + MLflow + Feature Store integrated, no glue code; (в) **Production-grade signal** — distinguishes від 'Python notebook from PhD student'."
> **R:** "Result: 2 weeks (ad-hoc Python) → 4 hours (Databricks workflow) для re-experiment cycle. Cost $60-99 с spot instances."

**Q20.** "Як працює Time Travel для reproducibility?"

> **A:** **S:** "Delta Lake transaction log enables time travel."
> **T:** "Reproduce exact state of any AL iteration."
> **A:** "**Mechanism:** `silver.labeled_pool` — Delta table з `_delta_log/` що зберігає **transaction log**. Кожен MERGE INTO → нова version. **Reproduce:** `RESTORE TABLE silver.labeled_pool TO VERSION AS OF 14` — exact state на iteration 14. **Defense:** `delta.deletedFileRetentionDuration = 365 days` (vs default 7) — захист VACUUM від видалення."
> **R:** "Result: bit-by-bit reproducibility — verified у `tests/test_reproducibility.py`. Reviewer 5-min check: pull repo → restore version → re-run → compare MLflow."

**Q21.** "Покажіть `set_deterministic` функцію."

> **A:** Recite verbatim:
> ```python
> def set_deterministic(seed=42):
>     os.environ["PYTHONHASHSEED"] = str(seed)
>     os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
>     random.seed(seed); np.random.seed(seed)
>     torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
>     torch.backends.cudnn.deterministic = True
>     torch.backends.cudnn.benchmark = False
>     torch.use_deterministic_algorithms(True)
> ```
> **6 flags:** 2 env vars + 3 RNG seeds + 3 CUDA flags. **Slowdown ~10%, bit-by-bit identical.** Logged до MLflow params + verified pytest `test_two_runs_identical`.

**Q22.** "Як MLflow допомагає захисту?"

> **A:** **S:** "PhD reviewer reproducibility = MLflow run granularity."
> **T:** "Provide lineage from paper claim to data state."
> **A:** "**Per-iteration MLflow run** з params (`strategy, iteration, seed, num_labeled, feature_table_version, labeled_pool_version, learning_rate, model_name, batch_size`), metrics (`accuracy, f1_macro, f1_per_class, loss, duration_min`), artifacts (confusion matrix, model). **Total ~198 runs** (3 strategies × 22 iter × 3 seeds). **Reproducibility query:** `mlflow.search_runs(experiment='imdb_al_sentiment_badge', filter_string='params.seed=\"42\"')` → знайти конкретний run → params → reproduce."
> **R:** "Result: 198 runs documented; reviewer can pinpoint any number у paper to specific run_id у MLflow UI."

**Q23.** "Скільки коштував експеримент? Як знизили?"

> **A:** **S:** "Cloud compute cost — practical PhD constraint."
> **T:** "Minimize while preserving rigor."
> **A:** "**Baseline:** $99 Stanford 50K (AL Loop = 80-93% бюджету = $92). **Optimizations:** (а) **spot instances** -70% = $28 vs $92; (б) **Feature Store reuse** — SBERT generation 1× не 132× = $1 vs ~$130 saved; (в) **cluster pools** — 30s warm start vs 3-5 min cold; (г) **idempotent tasks** — Delta MERGE skip-existing."
> **R:** "Result: **$60 з aggressive optimization** vs $99 baseline. Documented у paper Methods + `databricks-final/10_cost-and-reproducibility.md`."

### 🎯 Category 5: CONTRIBUTION (4 questions)

**Q24.** "У 30 секундах: що нового у вашій роботі?"

> **A:** "Three contributions. **First**, first systematic empirical comparison of 5 AL strategies on 3-class IMDb sentiment via DistilBERT fine-tuning, demonstrating BADGE achieves 8.5× label efficiency at 90% macro-F1 vs Random baseline. **Second**, open-source Databricks-native reference implementation reducing time-to-experiment from 2 weeks to 4 hours with bit-by-bit reproducibility through Delta Lake Time Travel and MLflow lineage. **Third**, simulated oracle methodology as controlled-environment counterpart to LLM-as-oracle (Bansal & Sharma 2024) and human-oracle approaches. All claims quantified, all costs documented ($60-99 USD), all artifacts reproducible."

**Q25.** "Як ваша робота positioning vs Ash et al. 2020 (BADGE paper)?"

> **A:** **S:** "Ash et al. 2020 ICLR — BADGE original on binary CV+NLP."
> **T:** "Position our work distinctively."
> **A:** "**Three differentiators:** (а) **Task** — Ash binary; ours **3-class IMDb sentiment** з rating-based oracle simulation; (б) **Infrastructure** — Ash Python scripts; ours **Databricks-native Medallion architecture** with Feature Store + MLflow lineage; (в) **Reproducibility** — Ash provided code; ours **bit-by-bit reproducibility** through VERSION AS OF + determinism setup. **BADGE algorithm — Ash et al. acknowledged; BADGE-on-Databricks-for-3-class-sentiment — ours.**"
> **R:** "Result: cited у paper Section 2.3 (Related Work) і Section 3 (Methods). Differentiator table у paper."

**Q26.** "Чи це не replication?"

> **A:** **S:** "Replication has limited PhD value."
> **T:** "Distinguish from replication."
> **A:** "**No, three contributions are not replication.** Contribution 1 — **first** 3-class IMDb sentiment AL comparison (новий task). Contribution 2 — **first** Databricks reference implementation (новий artifact). Contribution 3 — **first** explicit simulated-oracle methodology framing vs LLM-oracle (новий positioning). **Test of replication:** 'X has been done by Y' — для всіх 3 contributions answer is no."
> **R:** "Result: defensible **extension + integration**, не replication. Paper Section 1.3 explicit на цьому."

**Q27.** "Які limitations вашої роботи?"

> **A:** **S:** "Limitations = scope boundaries, не failures."
> **T:** "Honest description of where claims hold."
> **A:** "**Four limitations:** (а) **Dataset:** 3-class IMDb only; GLUE extension future. (б) **Paradigm:** DistilBERT fine-tuning; foundation-model AL out of scope. (в) **Oracle:** simulated; doesn't model human label noise (Kappa 0.7-0.85). (г) **Seeds:** 3; ≥10 для rare-event tail bounds — future work."
> **R:** "Result: limitations explicit у paper Section 7. Reviewer reads as scientific maturity, not failure."

### ⚠️ Category 6: "KILLER" QUESTIONS (3 questions)

**Q28.** "Чому ви не використали GPT-4 як oracle? Це state-of-the-art."

> **A:** **S:** "Bansal & Sharma 2024 NAACL — GPT-4 ≥ human accuracy, 100× cheaper. Strong recent finding."
> **T:** "Position simulated oracle vs LLM-oracle."
> **A:** "Considered, але **methodological decision**: LLM-oracle вводить **3 confounding variables** які маскують AL-strategy contribution: (а) **non-determinism** — `temperature=0` ще non-deterministic server-side; (б) **API version drift** — gpt-4o v1 vs v2 — different labels; (в) **rate limits** + race conditions. **Simulated oracle = controlled environment** для fair-across-strategies. **Methodology applicable** до LLM-oracle через **caching layer** (Delta table cache GPT-4 responses) — future work."
> **R:** "Result: position у paper Section 4.1 'Oracle Choice'. Future-work paragraph commit explicit GPT-4 comparison у journal extension."

**Q29.** "Ваш simulated oracle — це не realistic. Як ваш paper applicable до production?"

> **A:** **S:** "Production AL has noisy human labels."
> **T:** "Justify simulated oracle methodology validity."
> **A:** "**Two layers of justification:** (1) **Methodology study, не deployment:** наш paper investigates **which AL strategy is best**, not 'which oracle is best'. Methodology valid for any oracle (insertion point: `oracle.label(query)`). (2) **3-tier hierarchy explicit:** human (production, $5K), LLM (modern, $50), simulated (research, $0). Our PhD covers **research tier** — **comparative methodology** transfers to other tiers через caching/wrapping."
> **R:** "Result: deployment study planned у post-PhD work (industrial collaboration). Documented у paper Section 7 (Future Work)."

**Q30.** "Чому ви впевнені, що BADGE 8.5× LE не buy-product seed selection?"

> **A:** **S:** "Seed-selection bias — common AL pitfall (Day 16-17)."
> **T:** "Demonstrate AL gain is real, not seed artifact."
> **A:** "**Three guards:** (а) **Identical seed** (500 examples, k-means stratified) для всіх 5 strategies — eliminates seed-source variance; (б) **3 random seeds (42, 1337, 2024)** для bootstrap — variance reflects strategy-effect, не seed-effect; (в) **Paired t-test** — same seeds across strategies → eliminates seed-level variance algebraically. Result: p<0.001 BADGE vs Random Bonferroni-corrected → strategy-effect, не seed-effect."
> **R:** "Result: claim defensible. Documented у paper Section 5.2 'Seed Robustness'."

### 🎓 Category 7: META-DEFENSE (3 questions)

**Q31.** "Як ви готувалися до захисту?"

> **A:** "**54-day structured course** з 6 фаз: foundations, AL theory, AL strategies, statistics, Databricks infrastructure, PhD synthesis. **Each day** 60-90 хв читання + 30 хв active recall + 5-10 flashcards. **5 review days** (8, 19, 31, 42, 52) — interleaving for long-term retention. **Final 7 days** — defense Q&A rehearsal, master flashcards (~500+), mind-map курсу. **30 days before defense** — recite headline result, 3 contributions, `set_deterministic` function daily."

**Q32.** "Що б ви зробили, якби починали з нуля?"

> **A:** "Three changes: (а) **Foundation models first** — eval RoBERTa-large frozen + LR head ранiше — потенційно simpler baseline; (б) **5 seeds замість 3** — tighter CI from start; (в) **Multi-dataset** — IMDb + AGNews + DBpedia parallel — більше generality. **Trade-off:** scope increased → timeline x1.5. **Decision rationale:** PhD scope first, breadth у journal extension."

**Q33.** "Як ваша робота impactful?"

> **A:** "**Impact at 3 levels:** (а) **Academic** — reference implementation для AL community, citable artifact (GitHub + zenodo DOI); (б) **Industry** — Databricks AL pipeline template, reduces engineering cost для commercial AL projects; (в) **Methodological** — simulated oracle framing для controlled studies, complement до LLM-oracle 2024 frontier. **Quantified outcomes:** $60-99 vs $5K human label cost, 4 hours vs 2 weeks setup. **Cumulative annual saving** for academic AL community (~50 PhDs/year using AL): ~$250K + 4 person-years."

## 🔑 7 Defense Survival Rules

1. 📌 **STAR-format** на 90% питань: Situation → Task → Action → Result. Avoid stream-of-consciousness.

2. 📌 **Quantified deltas always** — "8.5×" не "significant". "$60-99" не "cheap". "Bit-by-bit" не "reproducible".

3. 📌 **"Хороше питання, я це не досліджував — але ось як би почав"** — magic phrase для unknown question. Демонструє humility + structured thinking.

4. 📌 **Cite related work explicitly** — Ash 2020, Bansal 2024, Margatina 2021/2023. Demonstrate знання ландшафту.

5. 📌 **Limitations as scope boundaries**, не "що не вийшло". 4 limitations: dataset/paradigm/oracle/seeds.

6. 📌 **Recite headline result verbatim** — "BADGE 8.5× LE@90% F1, $60-99 USD, bit-by-bit reproducible на Databricks Medallion". Practice 5× daily.

7. 📌 **Don't defensively backpedal.** Speak with measured confidence. "I chose X because Y, accepting trade-off Z" — strong. "Well, maybe I should have..." — weak.

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Запиши 5 хвилин відповіді на 3 випадково вибрані питання з 30. Перевір structure: STAR present?
2. **Завдання 2.** На які 3 питання твої відповіді weakest? План на 24 годин — re-read related day.
3. **Завдання 3.** Recite headline result verbatim 3 рази. Чи всі 4 numbers (8.5×, $60-99, bit-by-bit, 3-class) present?
4. **Завдання 4.** Identify 1 "killer question" що тебе lyakaет найбільше. Practice STAR-відповідь 5 разів вголос.
5. **Завдання 5.** Запиши себе на phone 30 секунд відповідаючи на Q24 ("30 seconds contributions"). Послухай. Виправ.

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному друзу-PhD у іншій галузі (~5 хв):
- STAR-format як defense weapon.
- 5 categories defense questions (Data, Method, Stats, Engineering, Contribution + killer).
- 7 Survival Rules.
- 30-second contribution speech (recite).
- 3 most defensible quantified deltas твоєї роботи.

Критерій успіху: recite 30-second contribution speech без вагання + 3 quantified deltas + 7 survival rules без підглядання.

## ❓ Самоперевірка
1. Що таке STAR-format? Скільки секунд per question?
2. Назви 5 categories defense questions.
3. Magic phrase для unknown question?
4. Чому "limitations as scope boundaries"?
5. Скільки разів практикувати recite headline result перед defense?

<details>
<summary>Відповіді</summary>
1. **STAR** = Situation (10s) → Task (10s) → Action (15s) → Result (10s) = ~45s. Structured thinking demonstration, не stream-of-consciousness.
2. **5 categories:** Data (5 questions), Method (8), Statistics (5), Engineering (5), Contribution (4). + Killer (3) + Meta (3) = 33 total.
3. **"Хороше питання, я це не досліджував — але ось як би почав..."** — humility + structured approach. Avoid lying ("I know that") якщо не знаєш.
4. Limitations = honest description **scope боundaries** валідних claims. **Reviewer reads as scientific maturity**, не failure. 4 наші: dataset, paradigm, oracle, seeds.
5. **Daily 5× протягом 30 днів перед defense.** Plus weekly full 33-question rehearsal. Plus practice "tricky" question (Q28-Q30) 10× each.
</details>

## 🃏 Flashcards (defense-pre-loaded ~25 cards)

| Q | A |
|---|---|
| STAR formula? | Situation → Task → Action → Result (~45s total). |
| 5 defense Q categories? | Data, Method, Statistics, Engineering, Contribution + Killer + Meta. |
| Який oracle у нашому PhD? | Simulated (rating → label deterministic mapping); free, fair, replicable. |
| Чому не GPT-4-oracle? | Confounding vars: non-determinism, API drift, rate-limits. Methodology applicable через caching. |
| BADGE math? | `g(x) = (p(y|x) - 1_y) ⊗ h(x)`; k-means++ на gradients. |
| Чому BADGE > BALD? | BALD: MC-Dropout overhead + calibration-sensitive + AGNews failure. BADGE robust. |
| AULC depends on n_max? | Yes — compare ONLY при однаковому budget. |
| Bootstrap CI for paired diff? | Resample seeds → diff per resample → CI [Q(.025), Q(.975)]. |
| Bonferroni K=4? | α_corrected = 0.05/4 = 0.0125. |
| Cohen's d для BADGE vs Random? | 1.19 (large effect). |
| Чому 3 seeds, не 10? | Cost-rigor trade-off; 3 sufficient for significance; >10 future work. |
| `set_deterministic` skeleton? | env vars + 3 RNGs + 4 CUDA flags. ~15 lines. |
| Reviewer 5-min check? | git clone → install reqs → restore Delta → re-run → compare MLflow. |
| Cost $99 → $60 — як? | Spot 70% off + Feature Store reuse + cluster pools. |
| 3 contributions verbatim? | (1) First 5-strategy comparison 3-class IMDb, BADGE 8.5× LE; (2) Databricks ref impl 2w→4h; (3) Simulated oracle methodology. |
| Magic phrase unknown question? | "Хороше питання, я це не досліджував — але ось як би почав..." |
| 4 limitations? | Dataset, paradigm, oracle, seeds. |
| Bansal & Sharma 2024 main finding? | GPT-4 ≥ human accuracy на простих задачах, 100× cheaper. |
| Contrastive AL — core idea? | Embedding variance K augmentations; high std → query. |
| Prompt-based AL — what optimize? | Which examples у prompt, не which to train on. |
| 7 Survival Rules? | STAR, quantified, magic-phrase, cite-work, limitations, recite-headline, no-backpedal. |
| Cohen's d interpretation? | 0.2 small, 0.5 medium, 0.8+ large. Ours 1.19 — large. |
| Чи pipeline працює на іншому датасеті? | Dataset-agnostic; tested IMDb-binary, IMDb-3class, AGNews. |
| Practice frequency headline result? | 5× daily protягом 30 days до defense. |
| Headline result text? | "BADGE 8.5× LE@90% F1, $60-99 USD, bit-by-bit reproducible на Databricks Medallion." |

## 📖 Ключова література (defense-context)

- **Settles, B. (2009)** "Active Learning Literature Survey" — основоположна survey. Cite для AL motivation.
- **Ash, J. T. et al. (2020)** "Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds" — ICLR. **BADGE original; cite для differentiation.**
- **Bansal, A. & Sharma, A. (2024)** "Large Language Models as Annotators" — NAACL 2024. **Q28 main reference.**
- **Margatina, K. et al. (2021)** "Active Learning by Acquiring Contrastive Examples" — EMNLP. Q7+ contrastive AL.
- **Margatina, K. et al. (2023)** "Active Learning Principles for In-Context Learning with Large Language Models" — EMNLP. Prompt-AL.
- **Lowell, D. et al. (2019)** "Practical Obstacles to Deploying Active Learning" — EMNLP. AL reproducibility crisis (Q29).
- **Efron, B. & Tibshirani, R. (1993)** "An Introduction to the Bootstrap" — Chapman & Hall. Bootstrap CI.
- **Guo, C. et al. (2017)** "On Calibration of Modern Neural Networks" — ICML. Calibration (Q11).
- **Sener, O. & Savarese, S. (2018)** "Active Learning for Convolutional Neural Networks: A Core-Set Approach" — ICLR. CoreSet (Q9).
- **Schröder, C. & Niekler, A. (2022)** "small-text: Active Learning for Text Classification in Python" — EACL. **Bibliography for code attribution.**
- **Paszke, A. et al. (2019)** "PyTorch: An Imperative Style, High-Performance Deep Learning Library" — NeurIPS. PyTorch reference.

## 🎤 Meta defense-питання

1. **Питання комісії:** "Як ви готувалися до захисту?"
   **Як відповідати:** "**Structured 54-day course** з 6 фаз: foundations (1-8), AL theory (9-19), AL strategies (20-31), statistics (32-36), Databricks (37-47), PhD synthesis (48-54). **Each day** ~90 хв читання + 30 хв active recall + 5-10 flashcards Anki. **5 review days** для interleaving. **Final 30 days** — daily recite of headline result, 3 contributions, `set_deterministic` function. **Practiced 33 typical defense questions** з STAR-format. **Mind-map курсу** drawn 3 рази на A3."

2. **Питання комісії:** "What's the most surprising finding?"
   **Як відповідати:** "**Two surprises:** (а) **BADGE plateau at ~1500 labels** — much earlier than expected (literature suggests 3K+). Implies early stopping potential — 70% cost reduction. (б) **Determinism slowdown only 10%** — expected 30-50%. Means bit-by-bit reproducibility affordable for all PhD studies. **Both surprises** lead до **practical recommendations** у Section 6 (Discussion)."

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 49 (`49_phd_contribution.md`) — Q24-Q27 contribution questions; Day 50 (`50_paper_stats_presentation.md`) — Q8 figures; Day 51 (`51_reproducibility_pytorch.md`) — Q21 determinism; Day 52 (`52_review_pre_defense.md`) — defense rehearsal block.
- 🔜 **Розвивається у:** Day 54 (`54_project_master_review.md`) — final master flashcards including all defense Q&A; full defense rehearsal.
- 🎓 **PhD-зв'язок:** Day 53 — твоя **бронежилетка на захист**. 30+ pre-rehearsed questions + 7 survival rules + STAR-format = **defensible structure** under any pressure. **Practice:** record yourself answering 3 random questions daily, replay, refine. Target: **fluent under pressure** by Day 54.
