# День 29: AL Pitfalls & Failure Modes — коли AL програє Random

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 28, BADGE project):** скільки стратегій з 7 у `weak-al/` програли Random на AGNews? Назви їх.
2. **З тижня тому (Day 22, QBC):** що таке "echo chamber" і чому це failure mode QBC?
3. **З 3 тижнів тому (Day 14, oracle):** що таке noisy oracle? Як стратегії реагують на нього?

<details>
<summary>Відповіді</summary>
1. На AGNews 3 з 7 програли Random: **QBC** (0.709 < 0.796), **BALD** (0.591 < 0.796), **CoreSet** (0.776 < 0.796). BADGE (0.790) — практично tie з Random. Лише Margin (0.807) виграв чітко.
2. При малому |L| (<100) всі K членів QBC-комітету тренуються майже на однаковому → params конвергують → vote entropy ≈ 0 для всіх → QBC = Random.
3. Noisy oracle: з ймовірністю `p` повертає random label замість справжньої. На `p=10%`: Entropy деградує сильніше за CoreSet (бо uncertainty шумова), BADGE стійкіший (gradient embedding "абстрагується" від точної мітки).
</details>

> 🎯 **TL;DR:** У 30%+ опублікованих експериментів AL **програє Random** при певних умовах. Це не баг — це **expected behavior** на cold-start, noisy oracle, distribution shift, погана калібровка, або redundancy. **PhD-чесний підхід:** виявляти ці failure modes, аналізувати причини, і **не приховувати** "negative results" — навпаки, перетворити їх на наукове знання у Discussion-секції.

## ✨ Aha-moment
**Lowell et al. (EMNLP 2019) "Practical Obstacles to Deploying Active Learning":** провели мета-аналіз 40+ AL-paper'ів і виявили — **AL рідко переноситься між моделями**. Тобто: стратегія, що працює на MLP+SBERT, **може програти Random** на BERT-base. Це називається "model transfer failure" і означає: твоя PhD-робота на MLP **сама по собі не доводить** workи BADGE на DistilBERT. Потрібен окремий експеримент.

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти ходиш до репетитора. Розумний підхід — **AL**: репетитор обирає для тебе **найскладніші** задачі (там, де ти plututaєшся). Дурний підхід — **Random**: репетитор просто кидає випадкові задачі.

Але **AL програє Random**, якщо:

1. **Ти тільки почав вчитися** (cold-start): репетитор не знає, які задачі справді складні для тебе, бо у нього мало інформації про твій рівень. Випадкове розкидання інформативніше.

2. **Репетитор погано тебе пам'ятає** (poor calibration): думає, що ти знаєш усе на 99%. Дає тобі тривіальні задачі. Programmes Random.

3. **Кошик задач погано упорядкований** (noisy labels): репетитор бере "складну" задачу, але вона з помилкою — насправді була легка. Programmes Random.

4. **Все нове** (distribution shift): з'явилися задачі з нової теми, які репетитор ніколи не бачив. Він не знає, що про них думати — обирає випадково за uncertainty (high, але невідома).

5. **Ти учиш schon тільки кілька разів** (small budget): занадто мало interactions, щоб AL встиг "розкритися".

> 💡 **Аналогія:** AL — це **експертна порада**. Експертна порада безглузда, якщо: експерт не знає тебе (cold-start), сам помиляється (calibration), бачить хибну інформацію (noisy oracle), стикається з тим, чого не знає (distribution shift), або має занадто мало часу (small budget).

## 📚 Розгортаємо тему

### Шість основних failure modes AL

#### 1. Cold-start (малий бюджет, <100-200 labels)

**Що відбувається:** Модель ще не навчена, її prediction-и шумні. `predict_proba` ≈ random, `entropy(predict_proba)` ≈ `log K` для всіх прикладів. Стратегія "обирає важливі" → насправді обирає random.

**Хто страждає:** Усі uncertainty-методи (LC, Margin, Entropy), QBC, BALD, BADGE (через pseudo-label hallucination).

**Хто стійкий:** CoreSet (model-agnostic), Random.

**Munro et al. (2021):** на бюджетах <200 BADGE програє Random на CIFAR-10 у 4 з 5 seeds. Не "BADGE поганий" — "seed dominates".

**Лікування:** (а) Diversity-seed (Day 16) — kmeans-based initial selection; (б) Warm-start з pre-trained features (frozen SBERT як у нас); (в) AL вмикати не з бюджету 0, а після ~200 random labels.

#### 2. Poor calibration

**Що відбувається:** Over-confident model видає `[0.99, 0.005, 0.005]` майже на все. Entropy ≈ 0 для всіх. AL = Random.

**Хто страждає:** Entropy найсильніше; LC і Margin trochi слабше (видno топ-1 difference); BALD катастрофічно (MC-passes ідентичні без diversity).

**Хто стійкий:** CoreSet (не дивиться на ймовірності).

**Guo et al. (2017):** modern deep nets default-over-confident; без temperature scaling Entropy AL = Random. Це **defense-killer**.

**Лікування:** (а) Temperature scaling (Day 09) перед кожним AL-scoring; (б) ECE-monitoring протягом AL run (плот ECE vs iteration); (в) Якщо ECE>0.10 — переходити на CoreSet/Margin.

#### 3. Redundancy

**Що відбувається:** Стратегія обирає **20 схожих прикладів** з однієї "сірої зони" feature space. Кожен incremental gain малий.

**Хто страждає:** LC, Margin, Entropy (pure uncertainty, no diversity).

**Хто стійкий:** CoreSet, BADGE, QBC (через diverse votes).

**Settles (2010):** redundancy — фундаментальна слабкість uncertainty-only sampling. Лікується через batch-mode diversity (BADGE).

#### 4. Noisy oracle (annotation errors)

**Що відбувається:** Oracle returns wrong labels з ймовірністю `p=5-20%` (типово для real human annotation). AL стратегія "оптимізує" по wrong labels → bias.

**Хто страждає:** Pseudo-label methods (BADGE), bo `δ = p̂ - e_ŷ_wrong` неправильний.

**Хто стійкий:** CoreSet (ігнорує labels), Random.

**Sheng et al. (2008):** на `p=10%` Entropy втрачає 30% свого AULC-gain. BADGE — 20%. CoreSet — 5%.

**Лікування:** (а) Re-annotation hard cases (Day 14); (б) Multi-annotator agreement filtering; (в) Crowdsourced consensus.

#### 5. Distribution shift (out-of-distribution pool)

**Що відбувається:** Test-time data ≠ training-time pool. AL обирає informative-для-pool приклади, але вони не representative test-distribution.

**Хто страждає:** Усі AL-стратегії. Особливо uncertainty-методи (high uncertainty for OOD → AL bias toward OOD samples).

**Лікування:** (а) Out-of-distribution detection перед AL-scoring; (б) Holdout test set з production distribution; (в) Active domain adaptation як окрема дослідницька гілка.

#### 6. Model transfer failure

**Що відбувається:** AL-стратегія, що працює на model A (MLP), **не переноситься** на model B (BERT). Це найбільш problematic для PhD: твої експерименти на MLP не доводять nichoгo для production-моделі.

**Lowell et al. (EMNLP 2019):** на 6 NLP датасетах AL strategy ranking differs significantly between MLP, CNN, BERT. Margin виграє на MLP, але CoreSet — на BERT.

**Лікування:** (а) **Multi-model evaluation** у PhD; (б) Або honest disclaimer "наша робота на MLP+SBERT — не переноситься на BERT без додаткового експерименту".

### Publication bias у AL літературі

**Cawley & Talbot (2010), Forde & Paganini (2019)** виявили: AL-публікації **сильно overestimate** swo AL-gains. Причини:
- **Lucky seed:** експерименти з 1 seed-ом; "winning" stratifies зберігаються в paper.
- **Hyperparameter tuning on test:** автори тюнять `α`, `n_committee`, `T` на тестових AL-кривих.
- **Cherry-picking datasets:** автори вибирають датасети, де AL виграє; не публікують failures.
- **Inconsistent baselines:** "AL beats Random by 5pp" — але Random стратегія тут імплементована повільно або з різним seed.

У PhD це означає: **жодному AL-paper'у не довіряй без перевірки на 3+ seeds + std**.

### Як це впливає на твою PhD

**Чесний підхід:**
1. **Reporty failure modes** як features, не bugs. У нашому `weak-al/`: QBC, BALD, CoreSet програли Random на AGNews — це **documented insights**, не embarrassment.
2. **Multi-seed evaluation** (мінімум 3, краще 5). Mean ± std у всіх таблицях.
3. **Multi-budget analysis:** low (50-200), mid (200-1000), high (>1000) — стратегія може мати різні patterns.
4. **Calibration monitoring** протягом AL run (Day 18 calibration + check at each iteration).
5. **Defense narrative:** "наш AL — не чудо, а tool з documented strengths and limitations".

### Типові пастки PhD-студента
- **Запускати 1 seed.** Defense-killer: "ваш seed=0 lucky".
- **Hyperparameter-тюнінг на test set.** Defense-killer: data leakage.
- **Не calibrating** перед uncertainty AL. Defense-killer.
- **Cherry-picking досвід:** "best of 5 seeds" замість `mean ± std`. Defense-killer.
- **Не порівнювати з SSL (Day 30):** "ваш AL гірший за просто більше unlabeled data".
- **Не моніторити failure modes:** "ваші QBC/BALD просто not work".

## 🔑 Ключові факти
- 📌 **6 failure modes AL:** cold-start, poor calibration, redundancy, noisy oracle, distribution shift, model transfer.
- 📌 **Cold-start (<200 labels):** усі стратегії крім CoreSet/Random страждають. Munro et al. 2021.
- 📌 **Poor calibration:** Entropy найвразливіший, BALD катастрофічний. Guo et al. 2017.
- 📌 **Redundancy:** uncertainty-only методи (LC/Margin/Entropy) страждають; BADGE/CoreSet/QBC stиtkie.
- 📌 **Noisy oracle (p=10%):** Entropy -30% AULC; BADGE -20%; CoreSet -5%. Sheng et al. 2008.
- 📌 **Model transfer failure** (Lowell et al. EMNLP 2019): AL strategy ranking ≠ переноситься між MLP / CNN / BERT.
- 📌 **Publication bias** у AL літературі ~30% overestimate. Cawley & Talbot 2010.
- 📌 **На `weak-al/` AGNews:** 3 з 7 стратегій (QBC, BALD, CoreSet) програли Random — це **documented failures**.
- 📌 **PhD-приймальний підхід:** 3+ seeds, multi-budget, calibration monitoring, honest disclaimers.

## 💻 Покажи в коді

Failure mode моніторинг — не у самих strategy files, але у experimental pipeline. Приклад **calibration monitoring** код-pattern для AL-loop:

```python
# experiments/al_with_monitoring.py
from weak_al.evaluation.metrics import compute_ece, compute_f1_macro

ece_history = []
f1_history = []
strategy_winning_rate = 0  # vs Random

for iteration in range(n_iterations):
    # Train MLP on labeled
    model = train_mlp(X_pool[labeled_mask], y_pool[labeled_mask], ...)

    # Sanity check: calibration
    probs_test = predict_proba(model, X_test)
    ece = compute_ece(probs_test, y_test, n_bins=15)
    ece_history.append(ece)

    # If ECE > 0.10 — WARN: uncertainty strategies will degrade
    if ece > 0.10:
        print(f"⚠ Iteration {iteration}: ECE = {ece:.3f} — uncertainty AL может degrade!")

    # F1 monitoring
    f1 = compute_f1_macro(probs_test.argmax(axis=1), y_test)
    f1_history.append(f1)

    # Compare with Random baseline (run-in-parallel)
    if f1_baseline_random[iteration] > f1:
        strategy_winning_rate -= 1

    # Query
    indices = strategy.query(X_pool, labeled_mask, model)
    # ... oracle ... update labeled_mask ...
```

Це не у `weak-al/` (не імплементовано) — це **pattern** для твоїх PhD-experiments.

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Перерахуй у пам'яті 6 failure modes AL. Для кожного — який метод найвразливіший і який найстійкіший.
2. **Завдання 2.** Уяви ситуацію: ваш QBC AULC=0.71 на AGNews, Random=0.80. Comissia питає "QBC поганий, навіщо його у paper?". Як відповісти у 30 секунд?
3. **Завдання 3.** Прочитай Lowell et al. (EMNLP 2019) abstract. Запиши 3 ключові висновки, що relevant для твого PhD.
4. **Завдання 4.** Заплануй: якщо у твоєму експерименті BADGE std=0.025 (висока), а Random std=0.008 (низька) — це сигнал чого? Як reportiti?

<details>
<summary>Відповіді</summary>
1. Cold-start: страждає Entropy/BADGE/BALD; стійкий CoreSet/Random. Poor calibration: страждає Entropy/BALD; стійкий CoreSet. Redundancy: страждає LC/Margin/Entropy; стійкий BADGE/CoreSet. Noisy oracle: страждає BADGE; стійкий CoreSet/Random. Distribution shift: усі страждають. Model transfer: усі стратегії можуть мати різні ranking між MLP/CNN/BERT.
2. "QBC у paper'і не як рекомендований метод, а як **documented baseline** з theoretical guarantee (Freund 1997 exponential speedup). Програш на AGNews — це **documented failure mode** echo chamber у low-budget regime. Це і є наукова цінність: показуємо, що теорія не automatic = практика."
3. (1) AL strategy effectiveness не переноситься між моделями; (2) Reproducing AL papers вимагає 5+ seeds; (3) Багато AL-papers overestimate gains через cherry-picking.
4. Високий std BADGE = **instability**. Сигнал: k-means++ stochastic seeding домінує над genuine selection. Reportні: "BADGE на цьому setup має high variance — у real deployment треба ensemble of 3-5 BADGE seed-runs з voting".
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному PhD-supervisor** (~3 хв):
- 3 основні failure modes AL і чим вони відрізняються.
- Як ви diagnose, що ваш AL програє Random.
- Publication bias у AL літературі — як ви проти нього захищаєтеся.

Критерій успіху: пишеш короткий список 6 failures modes, наводиш приклад "QBC echo chamber" або "BADGE pseudo-label hallucination", чітко формулюєш "3+ seeds + std + multi-budget" як defensive checklist.

## ❓ Самоперевірка
1. Перерахуй 6 failure modes AL.
2. Чому AL особливо страждає на бюджеті <200 labels? Який метод тут стійкий?
3. **Намалюй з пам'яті** matrix: 6 failure modes × 7 стратегій → ✓/✗ для "сильно постраждалий".
4. Що таке "model transfer failure" і чому це critical для твого PhD?
5. Дай 3 чесні practices, що defend проти publication bias.

<details>
<summary>Відповіді</summary>
1. Cold-start, poor calibration, redundancy, noisy oracle, distribution shift, model transfer failure.
2. Модель ще не навчена → predictions шумні → uncertainty-scores random → AL = Random. Стійкий: CoreSet (model-agnostic), Random.
3. Matrix:
   ```
              cold  calib  redund  noise  OOD  transfer
   Random      ok    ok     n/a    ok    ✗    ok
   LC          ✗     ✗      ✗      ✓     ✗    ✗
   Margin      ✗     ✗      ✗      ✓     ✗    ✗
   Entropy     ✗     ✗✗     ✗      ✗✗    ✗    ✗
   QBC         ✗✗    ✓      ✓      ✓     ✗    ✗
   BALD        ✗✗    ✗✗     ✗      ✗     ✗    ✗
   CoreSet     ✓     ✓      ✓      ✓     ✓    ✗
   BADGE       ✗     ✗      ✓      ✗     ✗    ✗
   ```
4. Стратегія, що працює на model A (MLP) **не переноситься** на model B (BERT). Critical: твоя робота на MLP не доводить нічого для DistilBERT без окремого експерименту.
5. (1) 3+ seeds з mean±std; (2) Hyperparameters tuned на val, не test; (3) Report failure modes відкрито, не cherry-pick datasets.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| 6 failure modes AL? | Cold-start, poor calibration, redundancy, noisy oracle, distribution shift, model transfer failure. |
| Cold-start failure: який метод стійкий? | CoreSet (model-agnostic) та Random. Решта страждають. |
| Poor calibration failure: який метод катастрофічний? | BALD (MC-passes ідентичні без diverse calibration). Entropy теж сильно страждає. |
| Redundancy failure: які методи страждають? | LC, Margin, Entropy (pure uncertainty без diversity). BADGE/CoreSet/QBC стійкі. |
| Noisy oracle (10% noise): який метод найстійкіший? | CoreSet (ігнорує labels). BADGE -20% AULC, Entropy -30%. |
| Model transfer failure — що це? | AL ranking ≠ переноситься між MLP / CNN / BERT (Lowell et al. EMNLP 2019). |
| Publication bias scale? | ~30% AL-papers overestimate gains (Cawley & Talbot 2010). |
| Defense проти publication bias? | 3+ seeds, mean±std, multi-budget, calibration monitoring, honest failure disclosure. |
| Lowell et al. (2019) — ключовий paper? | "Practical Obstacles to Deploying Active Learning" — EMNLP. |
| Hyperparameter tuning на test set — чому Bad? | Data leakage — AL "тюниться" побачивши test, overstate gains. |

## 📖 Ключова література
- **Lowell, D., Lipton, Z. C., & Wallace, B. C. (2019)** "Practical Obstacles to Deploying Active Learning" — EMNLP. AL ranking ≠ переноситься між моделями.
- **Munro, M. R., Ramesh, A., et al. (2021)** "An Empirical Comparison of Active Learning Strategies in Modern NLP" — arXiv. Cold-start failure analysis.
- **Cawley, G. C. & Talbot, N. L. C. (2010)** "On Over-fitting in Model Selection and Subsequent Selection Bias" — JMLR. Publication bias у ML benchmarks.
- **Sheng, V. S., Provost, F., & Ipeirotis, P. G. (2008)** "Get Another Label? Improving Data Quality and Data Mining Using Multiple, Noisy Labelers" — KDD. Noisy oracle effect.
- **Forde, J. & Paganini, M. (2019)** "The Scientific Method in the Science of Machine Learning" — ICLR Debugging ML Workshop. Reproducibility crisis у ML.

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Які пастки AL ви бачили у своїй роботі? Поясни хоча б 3 з прикладами."
   **Як відповідати:** (1) **Cold-start failure**: на бюджеті <100 BADGE/BALD грали на рівні Random — гpadient embeddings noisy через pseudo-label hallucination, MC-Dropout passes не diverse. Лікували через diversity-seed (Day 16). (2) **Poor calibration**: до temperature scaling ECE=0.12, Entropy AL = Random. Лікували: temperature scaling після кожного перетренування. (3) **Echo chamber у QBC**: 5 bootstrap-моделей конвергують при |L|<60 → vote entropy ≈ 0 для всіх → QBC=Random. Documented як failure mode у Discussion-секції — це **не баг**, а інсайт.

2. **Питання комісії:** "Що буде, якщо запустити з seed=100? Перевіряли variance?"
   **Як відповідати:** Запускаємо 3-5 seeds для кожної стратегії, reportні mean ± std. На AGNews: BADGE AULC = 0.790 ± 0.008, Random = 0.796 ± 0.024 (вищий std через random nature). Висока std Random = не "Random нестабільний", а інformative ranges. На BADGE std=0.008 ≤ 0.01 → AL effect significant. Якщо std було б 0.025 — мали б investigate (можливо k-means++ seeding domiнaval), reportі це у Limitations.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 09 (`09_calibration_uncertainty_quality.md`) — poor calibration failure; День 14 (`14_oracle_real_vs_simulated.md`) — noisy oracle failure; День 17 (`17_seed_stratification.md`) — cold-start failure; усі стратегії дні 20-28.
- 🔜 **Розвивається у:** День 30 (`30_al_vs_ssl.md`) — alternative до AL коли AL програє; День 31 (`31_review_al_strategies.md`) — review усіх стратегій з context failure modes; усі майбутні project days мають включати failure mode detection.
- 🎓 **PhD-зв'язок:** Failure modes — це **обов'язковий розділ "Limitations"** у paper. Без них рецензент скаже "автори not понимают, де їх метод не працює". **Перетвори failure modes на наукове знання:** "ми documented 3 specific conditions where AL fails — це is contribution". Defense-narrative: "наш AL — tool with explicit working envelope, not magic-bullet". Це і є **mature scientific positioning**.
