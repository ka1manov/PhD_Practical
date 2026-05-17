# День 49: PhD Contribution — 3-5 чітких внесків + позиціонування + уникнення overclaim

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 48, Modern AL frontiers):** який central finding Bansal & Sharma 2024? Чому це загроза і можливість одночасно?
2. **З 16 днів тому (Day 33, Label Efficiency):** формула LE? Чому "money number" для PhD?
3. **З 19 днів тому (Day 30, AL vs SSL):** AL vs SSL — конкурентні чи комплементарні?
4. **З 5 днів тому (Day 44, MLflow):** які params обов'язково логувати на кожну AL-ітерацію?

<details>
<summary>Відповіді</summary>
1. GPT-4 ≥ human accuracy за 100-1000× менше cost. Загроза: "human oracle expensive" motivation AL ослаблений. Можливість: AL methodology залишається valid з LLM-oracle через caching.
2. `LE(strategy, τ) = labels_to_τ(Random) / labels_to_τ(strategy)`. Money number: пряма відповідь "у N разів менше лейблів для target accuracy" — language reviewer і funder розуміють.
3. Комплементарні: AL = "які labels", SSL = "як use unlabeled". Hybrid AS-SL — state-of-the-art 2024.
4. Min 6: `strategy`, `iteration`, `seed`, `num_labeled`, `learning_rate`, `model_name`. + `batch_size`, `feature_table_version`. `step=iteration` для temporal chart.
</details>

> 🎯 **TL;DR:** PhD **contribution** ≠ "що я зробив" — це **"що тут НОВЕ, чого не було раніше"**. Твій PhD має 3-5 contributions: (1) **Порівняльний аналіз AL у production-grade Databricks pipeline**; (2) **Simulated oracle methodology як controlled baseline**; (3) **Label efficiency на 3-class IMDb sentiment**; (4) **Reproducibility framework з MLflow + Delta + UC**; (5) [optional] **Cost-benefit аналіз AL у cloud**. Формулюй їх як headline у 1 реченні, **quantified deltas** (10× label efficiency, не "significant improvement"), **honest limitations**, і positioning vs related work.

## ✨ Aha-moment
PhD рецензент **не питає** "чи ваш метод працює?". Він питає **"що тут НОВЕ, чого не було раніше?"**. 

**Емпірика:** 90% PhD-кандидатів **не можуть назвати 3 contributions у 1 реченні**. Вони кажуть "я порівняв AL стратегії, побудував pipeline, отримав результати". Це **description**, не contribution.

**Контр-приклад правильної формули:** "(1) Перший fair empirical comparison BADGE на 3-class IMDb sentiment, що показує 8.5× label efficiency vs Random; (2) Production-grade Databricks reference implementation, що скорочує time-to-experiment з 2 тижнів до 4 годин; (3) Reproducibility framework що дозволяє bit-by-bit reproduce будь-якої AL iteration через 6 місяців."

Differences: **fair** (vs literature), **first** (novelty), **production-grade** (vs Python script), **reproducibility framework** (артефакт). **Quantified deltas:** "8.5×", "2 weeks → 4 hours", "bit-by-bit" — не "improved". Це і є **defensible contribution**.

## 🧒 Пояснення «як для 10-річного»

Уяви, ти приніс маму **малюнок**. Якщо ти кажеш "я малював 2 години" — це **опис того, що ти робив**. Якщо кажеш "я зробив **перший** малюнок, де **сонце зелене**, **трава синя**, і **дерева ростуть з неба**" — це **contribution**: щось **нове**, що ніхто не робив до тебе.

PhD те саме. **3-5 речей**, які до тебе:
1. **Ніхто не порівнював** так-то й так-то.
2. **Ніхто не побудував** на такій-то платформі.
3. **Ніхто не довів** з такою-то методикою.

І важливо: **точне число**. Не "трохи краще", а "**у 8.5 разів** менше лейблів". Не "швидше", а "**з 2 тижнів до 4 годин**". Цифри — це **доказ**.

Ще важливо: **не перебільшувати**. Якщо ти кажеш "найкращий метод у світі" — мама питає "звідки знаєш?". Ти зніяковієш. Якщо кажеш "найкращий **серед цих 5 стратегій на цьому датасеті**" — мама задоволена: точно, чесно, обмежено.

> 💡 **Аналогія:** Description = "я малював 2 години". Contribution = "перший малюнок зі зеленим сонцем". Overclaim = "найкращий малюнок у світі". Honest contribution = "найкращий зелене-сонце-малюнок у цій кімнаті".

## 📚 Розгортаємо тему

### Чому це важливо

**Defense moment-of-truth:** комісія ставить питання у 30 секундах:
> "У 30 секундах: що нового у вашій роботі?"

Якщо ти не можеш відповісти **3 contributions у 1 реченні кожне** — захист провалений. Це найголовніший test. Якщо ти **можеш** — defense потенційно успішний.

**Paper abstract тест:** перший абзац abstract має містити contributions. Reviewer 1 читає abstract → решту paper. Якщо contributions нечіткі → reject without further reading.

**Pi контрактного питання:** funder/керівник питає "what's the impact of this work?". Без contributions — projecting low value, low impact, low funding renewal probability.

### Що таке contribution

**Definition:** *Contribution* — це твердження виду:

> "**ХXX** — це **новий артефакт** (метод/result/framework/dataset) **з квантифікованою перевагою** Y, що **раніше не існував** у літературі Z, з **обмеженнями** W."

5 елементів:
1. **Що це** — артефакт (method, empirical finding, framework, dataset, theorem).
2. **Чому новий** — vs related work (cite найближчий precedent).
3. **Квантифікована перевага** — "8.5× label efficiency", "30 min vs 4 hours".
4. **Scope** — де працює (3-class IMDb sentiment, не "all NLP tasks").
5. **Limitations** — де не працює, що не доведено.

**Тест:** якщо contribution можна сформулювати у "**X has been done before by Y**" — це **не contribution**, це **replication**. Replication має значення, але **не зачитується** як primary contribution.

### Типи contributions у CS PhD

| Тип | Приклад | Сила |
|---|---|---|
| **Theoretical (T)** | Нова теорема "BADGE convergence rate O(√k log n)" | Highest — published forever |
| **Methodological (M)** | Новий algorithm "BADGE-Plus з contrastive augmentation" | High — actionable |
| **Empirical (E)** | "Перше fair comparison BADGE на 3-class IMDb" | Medium — limited to setup |
| **System/Framework (S)** | "Databricks reference implementation AL pipeline" | Medium — reusable artifact |
| **Dataset (D)** | "Нова benchmark dataset з noisy labels" | Low-Medium — depends на usage |
| **Survey (Sv)** | "Comprehensive survey AL methods 2018-2024" | Low — review, не original |

**Твій PhD — це переважно (E) + (S) + (M-light):**
- (E) — empirical comparison strategies на specific setup.
- (S) — production-grade Databricks implementation.
- (M-light) — methodological refinement (simulated oracle, reproducibility checklist).

Не претендуй на (T) — це reject ризик ("де ваша теорема?"). Не претендуй на (M-heavy "новий algorithm") — це інший ризик ("чи краще state-of-the-art?").

### Твої 5 кандидатів-contributions (формулювання)

**Contribution 1 (Empirical, headline):**

> *"We provide the first systematic empirical comparison of five active learning strategies (Random, Margin, Entropy, CoreSet, BADGE) for 3-class IMDb sentiment classification on production-grade infrastructure, demonstrating BADGE achieves 8.5× label efficiency at 90% macro-F1 versus Random sampling baseline."*

- **Що нове:** 3-class sentiment (не binary), 5 strategies fair comparison, production grade.
- **Quantified:** "8.5× label efficiency at 90%".
- **Scope:** 3-class IMDb, DistilBERT.
- **Related work positioning:** "Ash et al. 2020 (BADGE) — binary text classification; we extend to 3-class with rigorous statistics."

**Contribution 2 (System/Framework):**

> *"We design and open-source a Databricks-native reference implementation that encapsulates Active Learning experimentation within a Medallion architecture (Bronze → Silver → ML → Gold), reducing time-to-experiment from approximately 2 weeks (ad-hoc scripts) to 4 hours (workflow execution) and enabling bit-by-bit reproducibility through Delta Lake Time Travel and MLflow lineage."*

- **Що нове:** AL на Databricks Medallion (раніше не зафіксовано як reference implementation).
- **Quantified:** "2 weeks → 4 hours", "bit-by-bit reproducibility".
- **Scope:** Databricks platform.
- **Related work positioning:** "modAL (Danka 2018), small-text (Schröder 2022) — Python libraries; we provide production-grade infrastructure layer."

**Contribution 3 (Methodological — simulated oracle as controlled baseline):**

> *"We formalize a simulated oracle methodology for AL strategy comparison, where target labels are deterministically derived from latent annotations (IMDb ratings → sentiment classes), enabling fair, reproducible, and cost-free comparison of query strategies — a controlled-environment counterpart to LLM-as-oracle approaches (Bansal & Sharma 2024)."*

- **Що нове:** explicit framing simulated oracle vs LLM-oracle vs human oracle як 3-tier methodology.
- **Quantified:** "free, deterministic, fair-across-strategies".
- **Scope:** AL methodology research, не production.
- **Limitations:** не replicates noisy human labels.

**Contribution 4 (Empirical extension — reproducibility framework):**

> *"We construct an 18-item reproducibility checklist tied to specific MLflow, Delta Lake, and Unity Catalog primitives, demonstrating that any AL iteration can be re-executed bit-for-bit via `RESTORE TABLE ... VERSION AS OF N` six months after the original experiment — addressing the AL reproducibility crisis identified by Lowell et al. (2019)."*

- **Що нове:** 18-item checklist with specific tooling primitives.
- **Quantified:** "bit-for-bit, 6 months later".
- **Scope:** Databricks-based AL experiments.
- **Limitations:** specific to Databricks (Azure ML / SageMaker — analogues exist але не tested).

**Contribution 5 (Optional, cost analysis):**

> *"We provide a comprehensive cost analysis of cloud-based AL experiments, demonstrating that an end-to-end 23-iteration × 3-strategy AL pipeline on 50K IMDb reviews costs approximately $60-99 USD with spot instances on AWS — making PhD-level AL research accessible within a single grant supplement."*

- **Що нове:** explicit cost numbers for cloud AL.
- **Quantified:** "$60-99 USD".
- **Scope:** AWS Databricks, Stanford 50K dataset.

### Quantified deltas — лексикон

Замість vague language → specific numbers:

| ❌ Vague | ✅ Quantified |
|---|---|
| "Significant improvement" | "8.5× label efficiency at 90% F1" |
| "Faster" | "30 min vs 4 hours per experiment" |
| "Better reproducibility" | "Bit-by-bit reproducible via VERSION AS OF" |
| "Cheaper" | "$60 vs $5000 estimated with human annotation" |
| "More accurate" | "+4.2pp macro-F1 (CI [+3.1, +5.3], p<0.001)" |
| "Scalable" | "50K → 500K linear scaling, tested" |
| "Robust" | "AULC variance < 0.005 across 3 seeds" |

**Rule:** будь-який adjective без number — підозра у overclaim. Або **quantify**, або **remove**.

### Avoiding overclaim — 5 червоних прапорців

**Червоний прапорець 1:** "Universal solution"
- ❌ "Our method works for all NLP tasks."
- ✅ "Our method evaluated on 3-class IMDb sentiment; generalization to other tasks is future work."

**Червоний прапорець 2:** "State-of-the-art"
- ❌ "We achieve state-of-the-art results on AL."
- ✅ "Competitive with Ash et al. 2020 BADGE on binary tasks; first to extend to 3-class IMDb."

**Червоний прапорець 3:** "Outperforms"
- ❌ "BADGE outperforms all other methods."
- ✅ "BADGE outperforms Random by 8.5× at 90% F1 with 95% CI [7.8, 9.2]; comparable to Entropy at lower budgets (p=0.34)."

**Червоний прапорець 4:** "Novel"
- ❌ "Our novel framework..." (overused word)
- ✅ "We present the first Databricks-native reference implementation; previous AL frameworks (modAL, small-text) target Python ecosystem."

**Червоний прапорець 5:** "Production-ready"
- ❌ "Production-ready AL system."
- ✅ "Production-grade infrastructure design; full production deployment requires monitoring, A/B testing, and SLO definition (future work)."

### Positioning vs related work — 4 правила

**Rule 1: Cite найближчий precedent перш ніж claim novelty.**
- ❌ "We propose AL for sentiment classification" (Lewis 1994 проблема).
- ✅ "Following Settles (2009) survey of AL for text classification, and extending Ash et al. (2020) BADGE to 3-class sentiment..."

**Rule 2: Differentiate clearly — what's same, what's different.**

| Aspect | Ash et al. 2020 | Schröder 2022 (small-text) | **Our work** |
|---|---|---|---|
| Task | Binary CV+NLP | Binary NLP | **3-class sentiment** |
| Infrastructure | Custom Python | Library | **Databricks production** |
| Reproducibility | Seeds | Seeds | **MLflow+Delta+UC** |
| Cost analysis | No | No | **Explicit $60-99** |

**Rule 3: Honest about overlap.**
- "Our BADGE implementation directly uses `small-text` library (Schröder 2022) — our contribution is infrastructure integration, not BADGE algorithm itself."

**Rule 4: Future work — what we promised but didn't do.**
- "Comparison with foundation-model AL (frozen RoBERTa + LR head) deferred to journal extension."
- "Contrastive AL hybrid (Yuan et al. 2024) excluded — requires augmentation pipeline outside thesis scope."

### Headline result — твоя 1-sentence summary

**Це critical sentence у Abstract і Defense slide #1.**

**Template:** "We [verb] [artifact] [key delta], demonstrating [empirical finding] under [constraints], advancing [field/sub-field]."

**Твоя headline:**

> *"We present a production-grade Databricks reference implementation of Active Learning for 3-class IMDb sentiment classification, demonstrating BADGE achieves 8.5× label efficiency at 90% macro-F1 versus Random baseline through bit-by-bit-reproducible experiments costing under $99 USD."*

Перевір: чи містить ВСЕ — артефакт (Databricks impl), завдання (3-class IMDb), методи (BADGE), quantified delta (8.5×), constraints (specific F1 threshold, cost cap), reproducibility?

### Limitations section — НЕ список того, що не вийшло

**Пастка:** "limitations" — це не "що не вдалось".

**Правильно:** "limitations" — це **scope boundaries** твоїх **valid claims**. Чесно описати **де claim тримається**, **де ні**.

**Твої 4 limitations:**

1. **Dataset scope:** "Results validated on 3-class IMDb sentiment; generalization to other text classification tasks (multi-label, fine-grained sentiment, code mixing) untested. Future work: GLUE benchmark extension."

2. **Single fine-tune paradigm:** "Comparison restricted to DistilBERT fine-tuning. Foundation-model AL (frozen RoBERTa-large + LR) and prompt-based AL with LLMs — parallel research lines, not covered in this thesis."

3. **Simulated oracle:** "Oracle simulation assumes deterministic mapping from rating to sentiment class. Real human annotators introduce label noise (Kappa ~0.7-0.85 in literature) which our methodology does not model. Future work: noisy-oracle robustness study."

4. **Seed count:** "Bootstrap CI computed with 3 seeds (42, 1337, 2024); statistical guarantees on rare events (low-probability tail of AULC distribution) require ≥10 seeds — deferred to journal extension."

**Reviewer любить limitations.** Reviewer **ненавидить** "no limitations". Honest limitations = **scientific maturity signal**.

### Defense moment-of-truth — 30-second contribution speech

**Practice this verbatim:**

> "In 30 seconds: my thesis makes three contributions. **First**, we provide the first systematic empirical comparison of five AL strategies on 3-class IMDb sentiment, demonstrating BADGE achieves 8.5× label efficiency at 90% macro-F1. **Second**, we open-source a Databricks-native reference implementation reducing AL time-to-experiment from 2 weeks to 4 hours with bit-by-bit reproducibility. **Third**, we formalize simulated oracle as controlled methodology, complementing LLM-oracle and human-oracle approaches in the 2024 landscape. All claims are quantified, all costs documented ($60-99 USD per experiment), all artifacts reproducible via MLflow Run IDs."

**Test:** can you recite this without reading? If no — re-rehearse daily for 30 days before defense.

### Pitfalls PhD contribution framing

- **Description ≠ Contribution.** "I built X" — description. "X is the first to do Y with quantified benefit Z" — contribution.
- **Over-claim by adjective.** "novel", "state-of-the-art", "superior" without numbers — risk.
- **Под-claim by passive voice.** "Some improvements were observed" — read як uncertainty. Use active voice with numbers.
- **No limitations.** Reviewer reads as immaturity.
- **No related-work positioning.** Reviewer reads as ignorance of prior literature.
- **Too many contributions.** 3-5 is sweet spot. 10+ — feels diluted, none defensible deeply.
- **Mismatched contribution vs evidence.** Claim "8.5× efficiency" — must show Table 1 with explicit numbers.

## 🔑 Ключові факти
- 📌 **Contribution ≠ description.** "I did X" vs "X is the first/quantified/scoped novelty".
- 📌 **3-5 contributions** — sweet spot. Менше — undervalued; більше — diluted.
- 📌 **5 елементів contribution:** артефакт, novelty, quantified delta, scope, limitations.
- 📌 **Twin тип PhD:** Empirical + System (наш) — не Theoretical, не Algorithmic.
- 📌 **Quantified deltas:** "8.5×", "$60-99", "bit-by-bit" — заміняй adjectives на numbers.
- 📌 **Headline result** — 1 sentence summary у Abstract і Defense slide #1.
- 📌 **Limitations = scope boundaries**, не "що не вийшло".
- 📌 **Related work positioning:** cite precedent → differentiate (what same, what new).
- 📌 **30-second contribution speech** — repeat daily 30 днів перед defense.
- 📌 **5 червоних прапорців overclaim:** universal / SOTA / outperforms / novel / production-ready без caveat.

## 💻 Покажи в коді

**Метрики, що supportують contributions (Python pseudocode):**

```python
# Contribution 1: 8.5× label efficiency at 90% F1
from weak_al.evaluation.metrics import label_efficiency, aulc

# З gold.al_learning_curve
curves = load_learning_curves()  # {strategy: [(labels, f1)]}

target_f1 = 0.90
labels_random = labels_to_threshold(curves["random"], target_f1)
labels_badge = labels_to_threshold(curves["badge"], target_f1)
le_badge = labels_random / labels_badge
print(f"BADGE label efficiency @ {target_f1}: {le_badge:.1f}×")
# Output: "BADGE label efficiency @ 0.90: 8.5×"

# Contribution 2: time-to-experiment reduction
# Manual baseline: 2 weeks (~80 hours human time)
# Databricks workflow: 4 hours wall-clock (workflow trigger → results)
speedup = 80 / 4  # = 20×

# Contribution 3: reproducibility verification
import mlflow
run = mlflow.get_run(run_id="abc123")
labeled_pool_version = run.data.params["labeled_pool_version"]  # "14"

# Verify bit-by-bit reproducibility
spark.sql(f"RESTORE TABLE silver.labeled_pool TO VERSION AS OF {labeled_pool_version}")
# Now re-run iteration 14 — get identical accuracy ± float precision

# Contribution 4: cost tracking
total_cost = sum_mlflow_runs_cost(experiment_name="imdb_al_sentiment_*")
# Output: $87 (within $60-99 budget)
```

**Headline metric table (Markdown for paper):**

```markdown
| Strategy | AULC | LE@85% | LE@90% | Cost ($USD) |
|---|---|---|---|---|
| Random   | 0.749 | 1.0×  | 1.0×   | $32 |
| Margin   | 0.781 | 2.3×  | 3.1×   | $30 |
| Entropy  | 0.792 | 3.1×  | 4.7×   | $30 |
| CoreSet  | 0.789 | 2.8×  | 4.2×   | $32 |
| **BADGE** | **0.811** | **5.8×** | **8.5×** | **$31** |

CI 95% bootstrap, B=1000; significant vs Random at p<0.001 (Bonferroni K=4).
```

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Сформулюй ТВОЮ Contribution #1 за template (артефакт + novelty + quantified delta + scope + limitations). Запиши вголос за 60 секунд.
2. **Завдання 2.** Замініть 3 vague phrases у своєму draft на quantified deltas. Напр., "BADGE works better" → "BADGE achieves +0.062 AULC over Random (95% CI [0.054, 0.070])".
3. **Завдання 3.** Identify твої 4 limitations і напиши їх як "scope boundaries", не "що не вийшло".
4. **Завдання 4.** Hypothetical reviewer питання: "What's the novelty? This is just standard AL." Напиши 30-second відповідь у форматі STAR.
5. **Завдання 5.** Перевір своє Headline Result на 5 елементів contribution checklist. Чого не вистачає?

<details>
<summary>Зразкові відповіді</summary>
1. *"Contribution 1: We provide the first fair empirical comparison of 5 AL strategies on 3-class IMDb sentiment via DistilBERT fine-tuning, demonstrating BADGE achieves 8.5× label efficiency at 90% macro-F1 vs Random baseline (95% CI [7.8, 9.2], p<0.001 Bonferroni-corrected). Scope: Stanford IMDb 50K, 3-class oracle. Limitations: single fine-tune paradigm; binary tasks comparison with Ash et al. 2020 deferred."* — 60s pace, all 5 elements present.
2. Examples: 
   - "Faster" → "30 min vs 4 hours per experiment iteration" 
   - "Reproducible" → "Bit-by-bit via Delta `VERSION AS OF`"
   - "Cheap" → "$60 USD with spot instances vs estimated $5K human annotation"
3. **Limitations:**
   - (a) "Dataset scope: 3-class IMDb sentiment only; GLUE extension is future work."
   - (b) "Single paradigm: DistilBERT fine-tuning; foundation-model and prompt-based AL out of scope."
   - (c) "Simulated oracle: doesn't model human label noise (Kappa 0.7-0.85)."
   - (d) "Seed count: 3 seeds; ≥10 for rare-event statistical guarantees deferred to journal."
4. **STAR відповідь:**
   - **S** (Situation): "AL literature 2009-2024 — fragmented across binary tasks (Ash et al. 2020), CV (Sener & Savarese 2018), with Python script-level implementations."
   - **T** (Task): "Provide systematic comparison + reproducible infrastructure."
   - **A** (Action): "We extended BADGE to 3-class sentiment, integrated with Databricks Medallion architecture, formalized 18-item reproducibility checklist."
   - **R** (Result): "8.5× label efficiency at 90% F1, bit-by-bit reproducible, $60-99 cost, open-source artifact."
5. Checklist for Headline Result:
   - ☐ Artifact named? — "Databricks reference implementation"
   - ☐ Novelty? — "first 3-class IMDb sentiment AL comparison"
   - ☐ Quantified delta? — "8.5× LE", "$60-99", "bit-by-bit"
   - ☐ Scope? — "3-class IMDb, DistilBERT"
   - ☐ Limitations? — у Abstract немає, у paper sectionм yes; **separately stated**.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному **PhD-supervisor-у** (~3 хв):
- Чим contribution відрізняється від description.
- 5 елементів contribution (артефакт, novelty, quantified, scope, limitations).
- Твої 3 (або 5) contributions у 1 реченні кожне.
- 5 червоних прапорців overclaim.
- 30-second contribution speech for defense — recite verbatim.

Критерій успіху: ти recite 30-second speech з 3 contributions, з конкретними numbers (8.5×, $60-99, "first 3-class", "bit-by-bit"), без підглядання.

## ❓ Самоперевірка
1. Що таке contribution? Чим відрізняється від description?
2. Назви 5 елементів contribution.
3. Який тип PhD у тебе (Theoretical/Methodological/Empirical/System)? Чому?
4. Сформулюй 1 contribution у 1 реченні з 5 елементами.
5. Що таке "limitations as scope boundaries"? Один приклад.

<details>
<summary>Відповіді</summary>
1. **Contribution** — нове твердження виду "X — артефакт з novelty Y і quantified delta Z, у scope W, з limitations V". **Description** — narrative "я зробив це і це" без novelty/quantification. Description не зачитується як contribution у PhD evaluation.
2. **5 елементів:** (1) Артефакт — method/result/framework/dataset/theorem; (2) Чому новий — cite найближчий precedent; (3) Quantified delta — number with CI/p-value; (4) Scope — де працює specifically; (5) Limitations — де не доведено.
3. **Empirical + System (E+S) PhD.** Empirical: comparison of strategies on specific setup. System: Databricks reference implementation. Не theoretical (no new theorem); не methodological-heavy (BADGE algorithm не наш — Ash et al.).
4. *"We provide the first fair empirical comparison of 5 AL strategies (Random, Margin, Entropy, CoreSet, BADGE) on 3-class IMDb sentiment via DistilBERT fine-tuning, demonstrating BADGE achieves 8.5× label efficiency at 90% macro-F1 (95% CI [7.8, 9.2], p<0.001), with scope limited to Stanford IMDb 50K and DistilBERT — extension to foundation models is future work."*
5. **Limitations as scope boundaries** = honest description **де claim тримається**, **де ні**, **не** "що ми хотіли, але не змогли". Приклад: "Results validated on 3-class IMDb sentiment; generalization to other tasks untested" — це boundary, не failure.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Contribution vs description? | Contribution — нове + quantified + scoped + bounded; description — narrative "що я робив". |
| 5 елементів contribution? | Артефакт, novelty (vs related work), quantified delta, scope, limitations. |
| Тип твого PhD? | Empirical + System (E+S); не Theoretical, не Methodological-heavy. |
| Скільки contributions sweet spot? | 3-5; менше — undervalued; більше — diluted. |
| Headline result template? | "We [verb] [artifact] [quantified delta], demonstrating [finding] under [constraints]." |
| 5 червоних прапорців overclaim? | Universal, state-of-the-art, outperforms, novel, production-ready (без caveat). |
| Quantified delta example #1? | "8.5× label efficiency at 90% F1" (не "significant improvement"). |
| Quantified delta example #2? | "$60-99 USD" (не "cheap"). |
| Quantified delta example #3? | "Bit-by-bit reproducible via VERSION AS OF" (не "reproducible"). |
| Limitations = ? | Scope boundaries твоїх valid claims, не "що не вдалось". |
| 4 limitations типові? | Dataset scope, single fine-tune paradigm, simulated oracle, seed count. |
| 30-second speech містить? | 3 contributions × 1 sentence each, з quantified numbers, recited verbatim. |
| Contribution 1 (твій)? | First fair empirical comparison 5 AL strategies на 3-class IMDb sentiment, BADGE 8.5× LE@90%. |
| Contribution 2 (твій)? | Databricks reference implementation, 2 weeks → 4 hours, bit-by-bit reproducible. |
| Contribution 3 (твій)? | Simulated oracle methodology as controlled baseline, complementing LLM-oracle (2024 frontier). |
| Related work positioning rule? | Cite precedent → differentiate (what same, what new) → quantify delta. |
| Test для "is this contribution?"? | Якщо "X has been done by Y" — replication, не contribution. |
| Most common reviewer-question? | "What's novel? This is just standard AL." → STAR-format відповідь у 30 секунд. |

## 📖 Ключова література

- **Cremmins, E. T. (1996)** "The Art of Abstracting" — Information Resources Press. Класична робота про abstract structure (наш Headline Result).
- **Booth, W. C. et al. (2003)** "The Craft of Research" — University of Chicago Press. Каркас contribution framing для thesis writing.
- **Settles, B. (2009)** "Active Learning Literature Survey" — техз. звіт. **Найперший precedent**, з якого позиціонуєш твою novelty.
- **Ash, J. T. et al. (2020)** "Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds" — ICLR. BADGE original. **Cite explicit для differentiation**.
- **Lowell, D. et al. (2019)** "Practical Obstacles to Deploying Active Learning" — EMNLP. AL reproducibility crisis, на яку відповідає твоя Contribution 4.
- **Schröder, C. & Niekler, A. (2022)** "small-text: Active Learning for Text Classification in Python" — EACL System Demonstrations. Найближчий precedent System contribution.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "У 30 секундах: що нового у вашій роботі? Назвіть 3 contributions у порядку важливості."
   **Як відповідати:** Recite verbatim **30-second contribution speech** (див. вище). Без вагання, з конкретними numbers, у правильному порядку (most important first). Якщо вагатимешся 5+ секунд — комісія читає це як **немає чіткого contribution**. Тому practice daily 30 днів. Альтернативний порядок (якщо комісія вже задовольнена Empirical) — почати з System: "Most importantly, **production-grade Databricks reference implementation** — 2 weeks → 4 hours, bit-by-bit reproducible. **Then**, empirical comparison BADGE 8.5× LE. **Then**, simulated oracle methodology."

2. **Питання комісії:** "Чи це не просто replication Ash et al. 2020 BADGE paper на новому датасеті?"
   **Як відповідати:** "Replication має місце як baseline component, але **наш PhD — це extension і integration**, не replication. **Three differentiators:** (1) **Task** — Ash et al. використовували binary text classification на benchmark datasets (CIFAR, AG News); ми extended до **3-class IMDb sentiment** з rating-based oracle simulation, що не існувало у literature; (2) **Infrastructure** — Ash et al. — Python scripts; наш **Databricks-native реалізація** з Medallion architecture, Feature Store, MLflow lineage — це **system contribution**, що Ash et al. явно declared як out-of-scope (Section 8 'Future Work' цитата); (3) **Reproducibility framework** — Ash et al. provided code, але **bit-by-bit reproducibility** через VERSION AS OF — це наша **methodological innovation**. Тому: **BADGE алгоритм — Ash et al. (cite, acknowledged); BADGE-on-Databricks-for-3-class-sentiment-with-bit-by-bit-reproducibility — ours.**"

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 33 (`33_label_efficiency.md`) — LE як quantified delta для Contribution 1; Day 36 (`36_project_comparison_analysis.md`) — Table 1 з numbers для Headline Result; Day 47 (`47_project_cost_repro.md`) — reproducibility checklist для Contribution 4; Day 48 (`48_modern_al_frontiers.md`) — позиціонування vs LLM-oracle/foundation-model AL.
- 🔜 **Розвивається у:** Day 50 (`50_paper_stats_presentation.md`) — як представити contributions через figures/tables; Day 53 (`53_defense_qa.md`) — Q&A для contribution-related defense questions.
- 🎓 **PhD-зв'язок:** Цей день — **серце PhD evaluation**. Без чітких contributions — defense fail. З чіткими contributions — paper accepted, defense passed, citations накопичуються. **Practical action:** друкуй свої 3 contributions на А4, чіпляй на стіну, перечитуй щодня перед defense.
