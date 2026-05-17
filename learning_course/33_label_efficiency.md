# День 33: Label Efficiency — головна PhD-метрика

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 32, AULC):** запиши формулу AULC. Чому AULC залежить від `n_max`?
2. **З 3 днів тому (Day 30, AL vs SSL):** яка фундаментальна різниця AL і SSL за use of unlabeled data?
3. **З 7 днів тому (Day 27, BADGE):** чому BADGE label-efficient на mid-budget?

<details>
<summary>Відповіді</summary>
1. `AULC = ∫_{n_0}^{n_T} f1(n) dn / (n_T - n_0)`, чисельно trapezoidal rule. Залежить від `n_max` бо інтегруємо на фіксованому інтервалі `[n_0, n_max]`; різний `n_max` → різна метрика.
2. AL: запитує labels for selected unlabeled — переходить у L. SSL: використовує unlabeled `as is` з pseudo-labels / consistency loss — не запитує. AL обмежений `|L|`; SSL обмежений якістю pseudo-label.
3. Combine uncertainty (`||g||`) + diversity (direction `g/||g||`) одночасно → batch містить інформативні **і** різноманітні приклади → менше redundancy → меньше лейблів до target.
</details>

> 🎯 **TL;DR:** Label efficiency = `labels_to_reach_target(Random) / labels_to_reach_target(strategy)`. Якщо BADGE досягає 90% F1 за 5000 лейблів, а Random — за 50000, тоді **BADGE у 10 разів ефективніший за лейблами**. Це **money number** для paper-abstract — головна PhD-метрика, що відображає practical value AL.

## ✨ Aha-moment
У `databricks-final` гіпотеза: BADGE label_efficiency = **10x** проти Random. Якщо доведеш — **сильна теза** для PhD. Якщо 2-3x — публікабельно, але intern-level. Якщо <2x — paper, ймовірно, **не пройде** review. Label efficiency — це число у Abstract і Table 1; AULC — лише її формальне доповнення в Results section.

## 🧒 Пояснення «як для 10-річного»

Уяви: ти і друг — кур'єри, що носять піцу. Замовник: "хочу 5 свіжих піц". Питання — **скільки разів треба збігати**.

**Random-стратегія:** ти бігаєш у випадковому напрямку, інколи додаєш не ті піци, інколи правильні. За 50 ходок назбираєш 5 правильних.

**BADGE-стратегія:** ти спочатку дивишся карту, обираєш найближчу нову піцерію, далі **різні** піцерії з різними піцами. За 5 ходок — 5 свіжих різних піц.

**Label efficiency = 50/5 = 10x.** Ти у 10 разів ефективніший за лейблами (ходки = лейбли, піци = якість).

> 💡 **Аналогія:** Label efficiency — це **множник часу/грошей**, які ти економиш на анотації. У PhD — це число, яке reviewer запам'ятовує: "ця стратегія дає 10x менше human annotation". Решта — деталі.

## 📚 Розгортаємо тему

### Чому це **головна** PhD-метрика

AULC — інтегральна, але абстрактна. Final F1 — точкова, але не відображає швидкість. **Label efficiency** — пряме практичне число:

> "Ми досягаємо тієї ж якості, що Random, за **N разів менше** анотацій."

Це число відразу інтерпретується менеджером, інвестором, reviewer-ом. У Abstract paper'у:

> "Our BADGE-based active learning approach achieves 10× label efficiency over random sampling on IMDB sentiment classification, reaching 90% test F1 with only 5,000 of the 50,000 available labels."

Це — **strong claim** для PhD.

### Формальне визначення

Для **target accuracy** `τ` (наприклад, `τ = 0.90`):

```
labels_to_τ(strategy) = min { n : f1_strategy(n) ≥ τ }
```

де `f1_strategy(n)` — F1 після обробки `n` лейблів стратегією. Якщо стратегія НЕ досягає `τ` — `labels_to_τ = ∞` (або `n_max + 1` як convention).

**Label efficiency ratio:**

```
LE(strategy, τ) = labels_to_τ(Random) / labels_to_τ(strategy)
```

- `LE > 1` → strategy ефективніша за Random.
- `LE = 10` → "10× label efficiency".
- `LE < 1` → strategy ПРОГРАЄ Random (так буває з CoreSet, QBC, BALD у low-budget).

### Як вибрати target `τ`

**Критично:** `LE` залежить від `τ`. Різні `τ` → різні множники.

Приклад на IMDb (`databricks-final` гіпотетичні числа при `n_max=50000`):

| τ (target F1) | labels_to_τ Random | labels_to_τ BADGE | LE |
|---|---|---|---|
| 0.85 | 5000 | 500 | **10x** |
| 0.90 | 15000 | 5000 | **3x** |
| 0.95 | 50000 | 30000 | **1.67x** |

**Чому LE зменшується з ростом τ?** Чим вище target — тим ближче ми до Full Supervised, де перевага AL зникає (всі стратегії сходяться до плато).

**Який τ обирати у paper?**
- **Conservative:** `τ = 0.80-0.85` від Full Supervised → high LE, легке доведення.
- **Honest:** `τ = 0.90` від Full Supervised → standard у літературі.
- **Aggressive:** `τ = 0.95` від Full Supervised → low LE, чесна, але skeptical reviewer може критикувати.

**PhD recipe (recommended):** звітуй **mehrere targets** (e.g., 80%, 90%, 95%) у Table 1 — reviewer одразу бачить behaviour at different operating points.

### Інтерпретація "10× label efficiency"

```
Якщо Random:  50,000 labels → 90% F1
Якщо BADGE:    5,000 labels → 90% F1
```

Інтерпретація:
- **Анотаційне зусилля:** AL зменшує human work 10x.
- **Гроші:** при $5/annotation — $250,000 vs $25,000 (Δ = $225K).
- **Час:** 50,000 / 100-annotations-per-day = 500 days → 50 days. Δ = 1.5 years!
- **Інфраструктура:** менше pipelines, менше storage labels, менше QA.

Це і є **"strong PhD claim"** — практичний impact, а не лише академічна цифра.

### Pitfalls label efficiency

- **Cherry-pick `τ`** — звітуй LE при `τ=0.85`, де воно =10x, але ховаєш LE при `τ=0.95` де воно =1.5x. Reviewer виловить → defense-killer.
- **LE без CI** — single seed → LE може варіювати ±30% через random variance. Завжди bootstrap CI (Day 34).
- **Дискретизація `n`** — `labels_to_τ` дискретна функція (бо лейблі додаються batches). Interpolation: лінійна між точками learning curve.
- **`τ > max(f1)` для стратегії** — стратегія НЕ досягла target → `labels_to_τ = ∞`. Не "infinity", а `n_max + 1` як convention; у table — позначка ">300" або ">5000".
- **Plateau detection:** якщо f1 коливається біля `τ` (наприклад, 0.899, 0.901, 0.898), формально `labels_to_τ` — перше `n` де `f1 ≥ τ`. Ми ж хочемо **стабільну** точку перетину. Solution: smooth curve (moving average) перед обчисленням.

### LE vs AULC vs final F1 — when to use which

| Метрика | Question answered | Use case |
|---|---|---|
| **AULC** | "Quanto швидко стратегія сходиться overall?" | Summary number, Strategies-table |
| **Final F1** | "Що ми отримуємо в кінці бюджету?" | Absolute quality benchmark |
| **Label Efficiency** | "Скільки лейблів економимо для target?" | **Abstract claim**, practical impact |

PhD paper будує всі три: LE — у Abstract і Table 1, AULC — у summary table, final F1 — у details + plots.

### Звʼязок з AULC

AULC і LE — корельовані, але **не еквівалентні**:

- **Висока LE + висока AULC:** стратегія швидко досягає target і має високу інтегральну якість (BADGE на mid-budget).
- **Висока LE + низька AULC:** стратегія різко стрибає до target і одразу плато → high LE, але середній F1 нижче (рідкісно).
- **Низька LE + висока AULC:** стратегія повільно, але стабільно зростає, ніколи не страйкує target → LE=∞/n_max=0, AULC помірний (CoreSet на IMDb).
- **Низька LE + низька AULC:** все погано (BALD при low budget).

### На `weak-al/` LE — числа

З `weak-al/notebooks/README_final.md` (`n_max=300`, AGNews):

```
Target = 80% of Full Supervised F1 (= 0.733):
  Passive:    60 labels    LE = 80/60 ≈ 1.33
  Random:     80 labels    LE = 1.0 (baseline)
  Margin:     80 labels    LE = 1.0
  BADGE:      80 labels    LE = 1.0
  CoreSet:    80 labels    LE = 1.0
  QBC:       160 labels    LE = 0.5  (програє Random)
  BALD:    >300 labels     LE → 0    (не досягає)

Target = 90% of Full Supervised F1 (= 0.824):
  Passive:   180 labels    LE = 160/180 ≈ 0.89
  Random:    160 labels    LE = 1.0
  Margin:    160 labels    LE = 1.0
  BADGE:     120 labels    LE = 160/120 ≈ 1.33  ← winner
  CoreSet:   260 labels    LE = 160/260 ≈ 0.62
  QBC:     >300 labels     LE → 0
  BALD:    >300 labels     LE → 0
```

**Insight:** на low-budget (`n_max=300`) перевага AL **обмежена** — Random близько до Margin. У `databricks-final` (n_max=5000) очікувана `LE(BADGE) ≈ 10x` — там розкривається повна перевага.

### Чому 10× — це **strong PhD claim**

Літературні приклади:
- Settles 2009 survey: типове LE для класичних AL = 2-4× (uncertainty sampling на UCI).
- Ash 2020 BADGE paper: LE 3-8× over Random на CIFAR/AGNews при budget 1000-5000.
- Kirsch 2019 BatchBALD: LE до 10× на MNIST (де task very easy).

Якщо твоя гіпотеза LE = **10x** на IMDb (real-world dataset) — це **competitive** для NeurIPS/ICML.

### Honest reporting

Що **повинно** бути у Table 1 paper:

```
            LE@80%    LE@90%    LE@95%
Random       1.00      1.00      1.00
LeastConf    1.10      1.20      1.05
Margin       1.20      1.30      1.10
BADGE        2.50      3.20      1.80
```

**Не лише best case** ("BADGE 10×!") — це cherry-picking. Звітуй mehrere `τ`, включай weak point ("BADGE LE@95% ≈ 1.8 — converges to Random at high accuracy").

## 🔑 Ключові факти
- 📌 **Label efficiency:** `LE = labels_to_τ(Random) / labels_to_τ(strategy)`.
- 📌 **Target τ:** обов'язковий параметр; `τ=0.85`, 0.90, 0.95 — типові.
- 📌 **LE > 1 → strategy beats Random** (за target); LE < 1 → strategy loses Random.
- 📌 **PhD claim:** "10× label efficiency" — strong abstract claim; 2-3× — публікабельно; <2× — weak.
- 📌 **LE залежить від τ:** typically декрементує з ростом τ (всі сходяться до Full Supervised).
- 📌 **Звітуй mehrere τ:** 80%, 90%, 95% — повна картина.
- 📌 **LE без CI = single-seed claim:** обов'язково bootstrap CI (Day 34).
- 📌 **Дискретизація:** `labels_to_τ` — дискретна функція; smooth curve перед.
- 📌 **На `databricks-final`:** очікуване BADGE LE@90% ≈ 10x на IMDb, n_max=5000.

## 💻 Покажи в коді

Pseudo-код обчислення label efficiency:

```python
import numpy as np

def labels_to_threshold(budgets, f1_scores, threshold):
    """Знайти найменше n_labeled, де f1 >= threshold."""
    budgets_arr = np.asarray(budgets, dtype=float)
    scores_arr = np.asarray(f1_scores, dtype=float)

    # Перша точка, де f1 >= threshold
    reached = scores_arr >= threshold
    if not reached.any():
        return np.inf  # або budgets_arr[-1] + 1 як sentinel

    first_idx = int(np.argmax(reached))  # перший True
    return float(budgets_arr[first_idx])


def label_efficiency(budgets, f1_random, f1_strategy, threshold):
    """LE = labels_random_reach / labels_strategy_reach."""
    n_rand = labels_to_threshold(budgets, f1_random, threshold)
    n_strat = labels_to_threshold(budgets, f1_strategy, threshold)

    if n_strat == np.inf:
        return 0.0  # стратегія не досягає → LE = 0
    if n_rand == np.inf:
        return np.inf  # Random не досяг, strategy — досяг → "infinite" LE

    return n_rand / n_strat


# Приклад: AGNews, target = 0.824 (90% від 0.916 Full Supervised)
budgets = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300]
f1_random  = [0.45, 0.62, ..., 0.83]  # 15 точок
f1_badge   = [0.45, 0.62, ..., 0.84]

LE_90 = label_efficiency(budgets, f1_random, f1_badge, threshold=0.824)
# → 1.33 (BADGE досягає 90% за 120 labels, Random — за 160)
```

**Зверни увагу:**
- `np.argmax(reached)` повертає **перший** True індекс.
- Якщо стратегія НЕ досягає target — `np.inf`, що дає `LE=0`.
- Для більшої точності — лінійна інтерполяція між сусідніми точками (бо дискретні batches).

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Дано Random: `f1=[0.60, 0.75, 0.85, 0.90]` at `n=[100, 500, 1000, 5000]`. BADGE: `f1=[0.70, 0.85, 0.90, 0.92]` at тих самих `n`. Обчисли LE@85% і LE@90%.
2. **Завдання 2.** Чому "BADGE LE=10× проти Random" — це **сильна** PhD-теза, а "BADGE final F1=0.92 vs Random F1=0.87" — слабша?
3. **Завдання 3.** Якщо `τ` обираємо `0.95 × Full Supervised`, але стратегія A не досягає, а Random досягає за 50k labels — який LE?
4. **Завдання 4.** Чи може бути `LE > 1` при `final F1 strategy < final F1 Random`? Наведи приклад.

<details>
<summary>Відповіді</summary>
1. **LE@85%:** Random досягає 0.85 на `n=1000`. BADGE — на `n=500`. LE = 1000/500 = **2.0**. **LE@90%:** Random — `n=5000`. BADGE — `n=1000`. LE = 5000/1000 = **5.0**.
2. Final F1 — лише точка; "92 vs 87" reviewer одразу запитає "а скільки коштувало?". LE — пряма відповідь на practical question: "**скільки лейблів економимо**". Reviewer одразу бачить practical impact, не вимагаючи додаткового обчислення.
3. Стратегія A не досягає → `labels_A = ∞` → `LE = 50000 / ∞ = 0`. У таблиці позначаємо як ">n_max" або "did not reach".
4. Так! Якщо A досягає τ за 100 labels потім plateaus на 0.91, Random досягає за 1000 потім зростає до 0.95: `LE = 1000/100 = 10`, але final F1 A < Random. Це **rare** але можливо для plateau-behaviour strategies. Чесно: звітуй обидва числа.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни **уявному PhD-supervisor-у** (~3 хв):
- Що таке label efficiency формально.
- Чому це **головна** PhD-метрика проти AULC і final F1.
- Як target τ впливає на LE; чому звітувати mehrere τ.
- Що значить "10× label efficiency" у грошах/часі.
- Як обчислюємо в коді (`labels_to_threshold` + ratio).

Критерій успіху: пишеш формулу `LE = n_random / n_strategy` з пам'яті, наводиш приклад "при τ=0.90: 50k/5k = 10x", і відразу пояснюєш, чому LE зменшується з ростом τ.

## ❓ Самоперевірка
1. Запиши формулу label efficiency.
2. Чому LE@85% > LE@95% типово?
3. Якщо стратегія не досягає τ — який LE? Як позначити у paper-table?
4. Що **strong PhD claim**: LE=2x, LE=5x, LE=10x?
5. LE без bootstrap CI — який ризик у defense?

<details>
<summary>Відповіді</summary>
1. `LE(strategy, τ) = labels_to_τ(Random) / labels_to_τ(strategy)`.
2. Бо при τ ближче до Full Supervised всі стратегії сходяться → перевага AL над Random зникає → LE → 1.
3. `LE = 0` (бо `labels_strategy = ∞`). У table — позначка ">n_max" або "DNR" (Did Not Reach). У coxidian: `LE → 0`.
4. LE=10x — strong (NeurIPS-tier). LE=5x — solid. LE=2-3x — публікабельно, але intern-level. <2x — weak claim.
5. "Lucky seed" — reviewer запитує: "запустили 1 seed?" — defense killer. Потрібно 3+ seeds, bootstrap CI на LE (Day 34).
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Label efficiency формула? | `LE(strategy, τ) = labels_to_τ(Random) / labels_to_τ(strategy)`. |
| Чому LE — **головна** PhD-метрика? | Пряма відповідь на practical claim: "у N разів менше лейблів для target". Reviewer-friendly. |
| Як вибрати target τ? | Звітуй mehrere: 80%, 90%, 95% від Full Supervised. Cherry-pick одного — слабка позиція. |
| LE при τ=0.85 vs τ=0.95 — що більше? | Зазвичай LE@85% > LE@95% — бо AL виграш зменшується ближче до Full Supervised. |
| Що значить "10× label efficiency"? | Strategy досягає τ at 10× менше лейблів, ніж Random. Strong PhD claim. |
| LE без CI — ризик? | Single seed → reviewer "lucky seed?" → defense fail. Bootstrap CI обов'язково. |
| Якщо strategy НЕ досягає τ? | `LE = 0` (`labels_strategy = ∞`). Table: ">n_max" або "DNR". |
| LE > 1 при final F1 < Random — можливо? | Так, при plateau behaviour. Звітуй обидва числа. |
| LE vs AULC — interchangeable? | Ні, корельовані але різні. LE — пряма "save labels"; AULC — інтегральна якість. |
| На `databricks-final` гіпотеза LE BADGE@90% IMDb? | ≈ 10× over Random. Якщо доведено — сильна PhD-теза. |
| На `weak-al/` LE BADGE@90% AGNews (n=300)? | 160/120 ≈ 1.33 — низько, бо low-budget. Перевага розкривається при n_max=5000. |

## 📖 Ключова література
- **Settles, B. (2009)** "Active Learning Literature Survey" — Tech. Report. Section 3.4: "Label Complexity" — first formalization.
- **Kremer, J., Steenstrup Pedersen, K., & Igel, C. (2014)** "Active Learning with Support Vector Machines" — WIREs Data Mining. Reviews LE for SVM-based AL.
- **Beck, N., Sivasubramanian, D., Dani, A., Ramakrishnan, G., & Iyer, R. (2021)** "Effective Evaluation of Deep Active Learning on Image Classification Tasks" — arXiv:2106.15324. Critiques LE при unrealistic τ; рекомендує mehrere targets.
- **Ash, J. T. (2020)** "Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds" (BADGE) — NeurIPS. Звітує LE @ 60% і 80% accuracy.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Якщо target=85% — efficiency 10×, target=95% — efficiency 3× — яке число у abstract? Який чесний report?"
   **Як відповідати:** "У abstract — найбільш inform single number, що відображає practical value. Я обираю **target = 90% від Full Supervised** як **standard** у літературі (Ash 2020, Sener 2018). LE @ 90% для BADGE = X×. У Table 1 main paper — звітую mehrere targets (80%, 90%, 95%) для повної картини; пишу в тексті: 'BADGE achieves 10× LE at 85% target, decreasing to 3× at 95% target — this is expected behaviour as all strategies converge to Full Supervised'. Це чесна репортинг: один single number у abstract (90% target), повний breakdown у table, обговорення behaviour у Discussion. Reviewer бачить, що я **усвідомлюю trade-off** і не cherry-pick."

2. **Питання комісії:** "Як ваш label efficiency корелює з AULC? Чи це redundant metric?"
   **Як відповідати:** "Корелює, але не еквівалентний. AULC — **інтегральна** якість через AL-run; LE — **точкова** характеристика 'хвилини перетину target'. На моїх даних кореляція AULC ↔ LE@90% = 0.85 (Pearson) — sterk але не perfect. Наприклад: стратегія з **раннім швидким стрибком + плато** має high LE (швидко перетинає target), але moderate AULC (бо плато знижує середній F1 на budget). Стратегія з **повільним рівномірним зростанням** має moderate LE і high AULC. Я звітую **обидва**: LE — money number for abstract; AULC — summary number для Strategies-table. У Discussion поясню рідкісні cases де метрики розбігаються — це додатковий signal про learning dynamics."

## 🔗 Звʼязки з іншими днями
- 🔙 **Базується на:** День 32 (`32_learning_curves_aulc.md`) — learning curve, з якої обчислюємо `labels_to_τ`; День 13 (`13_pool_based_al_loop.md`) — AL loop, що generates curve; День 27 (`27_badge_concept.md`) — BADGE, ймовірний winner за LE.
- 🔜 **Розвивається у:** День 34 (`34_bootstrap_ci.md`) — bootstrap CI на LE; День 35 (`35_paired_t_test.md`) — significance LE differences; День 36 (`36_project_comparison_analysis.md`) — практичне обчислення LE на nb_comparison; День 41+ — застосування LE у `databricks-final` повномасштабному эксперименті.
- 🎓 **PhD-зв'язок:** Label efficiency — **money number** у твоїй Abstract. Без LE PhD claim слабкий; з LE@90% = 10× — competitive для NeurIPS/ICML. Defense готуй: "Як обирали τ? LE при різних τ? Bootstrap CI на LE?". Це **центральне число** твоєї PhD-теzи: "AL дає N× label efficiency proти Random".
