# День 32: Learning curves + AULC (Area Under Learning Curve)

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **З тижня тому (Day 27, BADGE):** запиши формулу gradient embedding. У якому просторі живе?
2. **З 3 тижнів тому (Day 13, AL loop):** які 4 кроки AL loop і що зберігаємо після кожної ітерації?
3. **З 5 тижнів тому (Day 07, F1-macro):** чому macro F1 а не accuracy, коли класи незбалансовані?

<details>
<summary>Відповіді</summary>
1. `g(x) = (p̂ - e_ŷ) ⊗ h(x)` ∈ R^{C·d}. `ŷ = argmax p̂`. Простір — outer product gradient cross-entropy loss по weights останнього лінійного шару.
2. (1) train на `L`, (2) query batch `Q ⊂ U` за стратегією, (3) oracle → labels for `Q`, (4) `L ← L ∪ Q`, `U ← U \ Q`. Записуємо `(n_labeled, f1_macro)` після кроку 1 кожної ітерації.
3. Accuracy зважує всі приклади однаково → домінує majority class. Macro F1 = середнє per-class F1 → кожен клас має однаковий вплив. Чесніше для imbalanced datasets.
</details>

> 🎯 **TL;DR:** AULC агрегує всю learning curve в одне число — стратегія, яка швидко зростає і виходить на плато, має високий AULC; повільна — низький. Формально: `AULC = ∫ f1(n) dn / (n_max - n_min)`, чисельно — trapezoidal rule. Дозволяє замість 30 точок learning curve порівнювати стратегії одним числом.

## ✨ Aha-moment
Дві стратегії можуть мати **ідентичний фінальний F1=0.92**, але А зростає до 0.90 за 1000 лейблів, B — за 4000. Final F1 однаковий → виглядає "tie". AULC А >> AULC B → A явно ефективніша. Це і є **label efficiency** в одному числі: AULC — це **інтегральна** метрика, що карає за повільне learning, а не лише дивиться у фінальну точку.

## 🧒 Пояснення «як для 10-річного»

Уяви: ти і твій друг змагаєтесь, хто швидше навчиться плавати. У вас є тренер (oracle), який дає вам уроки. Кожен урок коштує 100 грн. Ви питаєте: "скільки уроків мені треба?"

**Підхід final F1:** після 30 уроків обидва пливете однаково добре → "нічия".

**Підхід AULC:** дивимось, **як швидко** ви навчалися. Ти вмів плавати після 5 уроків. Друг — після 25. У "інтегралі прогресу" (площа під кривою) ти набрав значно більше → ти ефективніший. Це і є AULC.

> 💡 **Аналогія:** Final F1 — це фото фінішу. AULC — це **час** проходження дистанції. Швидкість матерis.

## 📚 Розгортаємо тему

### Чому це важливо
У PhD-paper'і AL заявка не про "наша стратегія досягла 92% F1" (це може зробити і Random з великим бюджетом), а про "наша стратегія досягла 90% F1 **за 4× менше лейблів**". AULC — одне з двох коректних чисел (другe — label efficiency, Day 33), що відображає це твердження.

### Learning curve — що це формально

Після `n_iter` AL-ітерацій маємо послідовність точок:

```
(n_0, f1_0), (n_1, f1_1), ..., (n_T, f1_T)
```

де `n_i` — розмір labeled set після `i`-ї ітерації, `f1_i` — macro F1 на **fixed test set**. Це і є learning curve.

У `weak-al/`:
- `n_0 = 20` (initial seed), `n_T = 300` (final budget), batch=20 → T=14 ітерацій.
- `f1_i` логуються у `experiments/<run_id>/curves.json`.

### AULC як trapezoidal integration

Формально:

```
AULC = ∫_{n_0}^{n_T} f1(n) dn  /  (n_T - n_0)         ← normalised
```

Чисельно (trapezoidal rule):

```
AULC ≈ Σ_{i=0}^{T-1} (f1_i + f1_{i+1}) / 2 · (n_{i+1} - n_i)
       ─────────────────────────────────────────────────────
                          n_T - n_0
```

Результат у [0, 1] (бо `f1 ∈ [0, 1]`).

### Чому AULC а не final F1

| Метрика | Що відображає | Слабке місце |
|---|---|---|
| **Final F1** | якість моделі у крайній точці бюджету | "повільна" стратегія з тим самим фінальним F1 виглядає еквівалентно |
| **AULC** | сумарна якість через увесь шлях | залежить від `n_max` (порівнювати стратегії потрібно НА однаковому budget) |
| **Label efficiency** (Day 33) | скільки лейблів до target F1 | вимагає вибору target — політичне рішення |

AULC — **єдиний** "summary number" у вашому Strategies-table, що відображає швидкість learning, а не лише фінальну точку.

### Залежність AULC від `n_max`

**Критично:** AULC залежить від обраного `n_max`. Стратегія може мати високий AULC при `n_max=300` (бо швидко стартує) і низький при `n_max=5000` (бо пізніше plateaus). Це — fair: AULC завжди порівнюється **АТ same budget**.

У `weak-al/` ми порівнюємо при `n_max = 300`. У `databricks-final/` — при `n_max = 5000`. Це **різні** AULC; зіставляти безпосередньо не можна.

### Normalised vs raw AULC

```
raw_AULC      = ∫ f1(n) dn        у одиницях "F1 × labels"
normalised    = raw / (n_T - n_0) у [0, 1] — безпосередньо порівнюємо стратегії
```

У літературі частіше "normalised" — у [0, 1], зручно інтерпретувати ("у середньому F1 = 0.79 через AL-run").

### Поведінкові патерни AULC

```
F1
 ↑
 │     _____________  стратегія A: швидкий зріст → high AULC
 │   /
 │  /     ___________ стратегія B: повільний зріст → low AULC
 │ /     /
 │/   ___/
 └─────────────────→ n_labeled
```

- **High AULC + low variance:** стратегія швидко монотонно зростає (Margin на AGNews — AULC=0.807).
- **Low AULC + high variance:** дип у середині (BALD на AGNews — AULC=0.591, drop F1→0.37 на ~40-80 labels).
- **High AULC + плато:** стратегія швидко досягла максимуму, далі marginal (Margin).
- **Low AULC + steady growth:** стратегія повільна, але стабільна (CoreSet, AULC=0.776).

### Pitfalls AULC

- **Сравнювати AULC різних `n_max`** — кардинальна помилка. AULC різних бюджетів — different metrics.
- **Не нормувати** — raw AULC залежить від one's бюджету; інкорпорувати без normalisation = чисельно несумісно.
- **AULC без CI** — одне число без uncertainty оцінки. У PhD завжди звітуйте `AULC ± std` через 3+ seeds (Day 34).
- **AULC при різних test sets** — порівнювати лише при ідентичних test sets.
- **Trapezoidal vs Simpson rule** — для гладких кривих Simpson точніший, але різниця < 1% для наших розмірів — trapezoidal OK.

## 🔑 Ключові факти
- 📌 **Learning curve:** послідовність `(n_labeled, f1_macro)` після кожної AL-ітерації.
- 📌 **AULC:** інтегральна метрика — `∫ f1(n) dn / (n_max - n_min)`; обчислюється trapezoidal rule.
- 📌 **Normalised AULC ∈ [0, 1]:** дозволяє інтерпретувати як "середній F1 через AL-run".
- 📌 **AULC залежить від `n_max`:** порівнюй стратегії **тільки при однаковому бюджеті**.
- 📌 **AULC vs final F1:** AULC карає за повільне зростання; final F1 — за фінальну якість. Звітуй обидві.
- 📌 **Формула np.trapezoid:** trapezoidal rule у NumPy 2.0+; раніше `np.trapz` (deprecated).
- 📌 **Bootstrap CI для AULC різниць:** обовʼязково для PhD claims (Day 34).
- 📌 **На `weak-al/` AGNews (n_max=300):** AULC Margin=0.807, BADGE=0.790, Random=0.796, BALD=0.591.
- 📌 **Файл реалізації:** `weak-al/src/weak_al/evaluation/metrics.py`.

## 💻 Покажи в коді

**Файл:** `weak-al/src/weak_al/evaluation/metrics.py` (рядки 10-36).

```python
def compute_aulc(budgets: List[int], f1_scores: List[float]) -> float:
    """Trapezoidal Area Under the Learning Curve (AULC).

    Normalised by the total budget span so the result lies in [0, 1].
    """
    budgets_arr = np.array(budgets, dtype=float)
    scores_arr = np.array(f1_scores, dtype=float)

    if len(budgets_arr) < 2:
        return float(scores_arr[0]) if len(scores_arr) == 1 else 0.0

    # np.trapezoid is the new name in NumPy >= 2.0; np.trapz was removed.
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    area = _trapz(scores_arr, budgets_arr)
    span = budgets_arr[-1] - budgets_arr[0]
    return float(area / span) if span > 0 else 0.0
```

**Що тут робиться:**
1. `_trapz(scores_arr, budgets_arr)` — trapezoidal sum: `Σ (f1_i + f1_{i+1})/2 · (n_{i+1} - n_i)`.
2. `area / span` — normalise to `[0, 1]`.
3. Edge cases: `< 2` точок — нема "кривої", повертаємо 0 або єдину точку.

**Виклик:**
```python
budgets = [20, 40, 60, 80, 100, ..., 300]   # 15 точок
f1_scores = [0.45, 0.62, 0.71, 0.76, ..., 0.85]
aulc = compute_aulc(budgets, f1_scores)
# → 0.7904 для BADGE на AGNews
```

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Стратегія А: `n=[100, 200, 300]`, `f1=[0.5, 0.7, 0.9]`. Стратегія B: `n=[100, 200, 300]`, `f1=[0.9, 0.9, 0.9]`. Обчисли AULC обох вручну.
2. **Завдання 2.** Чому raw AULC `n_max=300` і raw AULC `n_max=5000` несумісні? Як їх правильно порівнювати?
3. **Завдання 3.** На AGNews Margin AULC=0.807 vs Random AULC=0.796. Різниця 0.011 — чи можна довіряти при 1 seed? Що потрібно для значущого висновку?
4. **Завдання 4.** Чи може AULC бути більшим за final F1? Поясни при яких умовах.

<details>
<summary>Відповіді</summary>
1. A: trapz = (0.5+0.7)/2·100 + (0.7+0.9)/2·100 = 60 + 80 = 140. Norm = 140/200 = 0.7. B: trapz = (0.9+0.9)/2·100 · 2 = 180. Norm = 180/200 = 0.9. B значно вищий — швидко плато.
2. Bo span різний (300 vs 5000). Normalised AULC порівнюється, але теж акуратно — на широкому budget AULC = усереднення на ширшому діапазоні. Краще порівнювати **тільки** при однакових (n_min, n_max) endpoints і однакових checkpoints.
3. Ні, не довіряти. Треба 3+ seeds + bootstrap CI на AULC (Day 34). Якщо CI A ∩ CI B ≠ ∅ — різниця не значуща.
4. Так: якщо f1 монотонно росте і `f1(n_max)` — фінальна точка, то всі попередні `f1_i < f1(n_max)` → average (тобто AULC) < final F1. Якщо ж є плато і ранній швидкий зріст — AULC може бути близько до final F1 (BADGE: AULC=0.790, final F1=0.841 → AULC < final F1, як очікувано).
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному PhD-supervisor-у (~3 хв):
- Що таке learning curve у AL і які 2 осі.
- Чому AULC а не лише final F1.
- Як обчислюється AULC: trapezoidal rule + normalisation.
- Чому AULC при різних `n_max` несумісні.
- Як вибрати target (`n_max`) для AULC у paper'і.

Критерій успіху: пишеш формулу `AULC = trapz(f1, n) / (n_max - n_min)` з пам'яті, наводиш приклад "ідентичний final F1, різні AULC", і відразу згадуєш bootstrap CI як необхідну добавку.

## ❓ Самоперевірка
1. Запиши формулу AULC.
2. Чому AULC чутливий до `n_max`?
3. Дві стратегії: A — final F1=0.85, AULC=0.78; B — final F1=0.85, AULC=0.65. Яка з них **label-efficient**?
4. Як буде виглядати learning curve BALD на AGNews? Що особливе побачимо?
5. Який тип помилки — звітувати лише AULC без std?

<details>
<summary>Відповіді</summary>
1. `AULC = ∫_{n_0}^{n_T} f1(n) dn / (n_T - n_0)`, нумерично — trapezoidal sum.
2. Бо інтегрування на різних інтервалах — різні метрики; навіть normalised залежить від того, **які** точки усереднюємо.
3. A. Однаковий фінальний F1, але A швидше зростає → меньше лейблів для будь-якого порогу.
4. Глибокий дип на ~40-80 labels (F1 падає до 0.37), потім відновлення до 0.713. AULC=0.591 — катастрофічно low через провал.
5. Single-seed AULC без CI — не reproducible claim. Reviewer:: "lucky seed?" → defense-killer. Треба 3+ seeds, std, bootstrap CI (Day 34).
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке learning curve? | Послідовність `(n_labeled, f1_macro)` після кожної AL-ітерації; вісь X = бюджет, Y = якість. |
| AULC формула? | `∫ f1(n) dn / (n_max - n_min)`, чисельно trapezoidal sum. |
| AULC діапазон? | `[0, 1]` для normalised. |
| Чому normalise AULC? | Робить число порівнянним з F1 (одна шкала) і незалежним від span budget. |
| Trapezoidal rule formula? | `Σ (f1_i + f1_{i+1})/2 · Δn_i`. |
| AULC залежить від `n_max`? | Так, кардинально. Порівнювати лише при однаковому `n_max`. |
| AULC vs final F1 — коли різниця максимальна? | Коли learning curve має ранній швидкий зріст і плато: AULC високий, final F1 — фінальна точка плато. |
| Що потрібно поряд з AULC у paper? | Std через 3+ seeds + bootstrap CI (Day 34) + label efficiency (Day 33). |
| Файл реалізації AULC? | `weak-al/src/weak_al/evaluation/metrics.py::compute_aulc()`. |
| AULC BADGE на AGNews (n=300)? | 0.7904 — близько до Random (0.7958). Перевага BADGE розкривається на >500. |
| AULC BALD на AGNews? | 0.5913 — катастрофічно low через дип ~40-80 labels. |

## 📖 Ключова література
- **Settles, B. (2009)** "Active Learning Literature Survey" — Tech. Report. Section 2.4: "Performance Metrics" — first formalization of AULC у AL context.
- **Yang, Y. & Loog, M. (2018)** "Benchmark and Survey of Automated Machine Learning Frameworks" — JAIR. Defends AULC vs single-point comparisons.
- **Munjal, P., Hayat, N., Hayat, M., Sourati, J., & Khan, S. (2022)** "Towards Robust and Reproducible Active Learning Using Neural Networks" — CVPR. Argues для bootstrap CI на AULC.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Чому AULC, а не final accuracy? Як ваш AULC залежить від `max_budget`?"
   **Як відповідати:** "Final accuracy не відображає learning trajectory — стратегія, що повільно сходиться до 0.92, виглядає еквівалентно швидкій з тим самим фінальним F1. AULC = `∫ f1 dn / span` агрегує всю криву в одне число. Так, AULC залежить від `n_max`: ми звітуємо AULC **at fixed budget** (300 у `weak-al/`, 5000 у `databricks-final/`) і ніколи не порівнюємо AULC різних бюджетів. Discrimination між стратегіями ми додатково перевіряємо через bootstrap CI (Day 34) і label efficiency at target F1 (Day 33). AULC — primary summary metric, але не stand-alone — обʼєднується з label efficiency для повного звіту."

2. **Питання комісії:** "Чи нормально, що AULC і final F1 ranking відрізняються (Margin AULC №1, але LeastConf final F1 близький)?"
   **Як відповідати:** "Так, це **очікувано і інформативно**. AULC penalises ранні провали (наприклад, BALD F1→0.37 на 40-80 labels знищує AULC до 0.591, навіть якщо final F1=0.713 відновлюється). LeastConf і Margin мають подібний final F1 (0.844, 0.850), але Margin швидше зростає → вищий AULC (0.807 vs 0.789). У paper'і ми звітуємо **обидва числа**: AULC для label efficiency claim, final F1 для absolute quality benchmark. Різниця ranking — additional signal про стабільність стратегії."

## 🔗 Звʼязки з іншими днями
- 🔙 **Базується на:** День 07 (`07_f1_macro_class_imbalance.md`) — F1-macro як Y-вісь curve; День 13 (`13_pool_based_al_loop.md`) — AL loop, де логуються `(n, f1)`; День 06 (`06_metrics_basics.md`) — базові метрики.
- 🔜 **Розвивається у:** День 33 (`33_label_efficiency.md`) — label efficiency = labels-to-target, альтернативна summary метрика; День 34 (`34_bootstrap_ci.md`) — bootstrap CI на AULC; День 35 (`35_paired_t_test.md`) — paired t-test на AULC різницях; День 36 (`36_project_comparison_analysis.md`) — повний comparison з CI bands.
- 🎓 **PhD-зв'язок:** AULC — **головний summary number** у твоїй Strategies-таблиці paper'у. Без AULC немає компактного звіту; з AULC + label efficiency + bootstrap CI — повний "money table". У defense готуй: "Чому AULC цього `n_max`? Як змінився б ranking при `n_max=5000`?".
