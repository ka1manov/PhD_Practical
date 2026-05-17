# День 13: Pool-Based AL loop — 5 кроків, retraining, stopping

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (День 12, AL intro):** Які 4 типи AL існують, і чому саме Pool-Based підходить для IMDb?
2. **З тижня тому (День 09, калібровка):** Що означає `ECE = 0.05` і чому без temperature scaling Entropy-Sampling деградує до Random?
3. **З 3 тижнів тому (День 11, k-means):** Чим k-means++ відрізняється від k-Center greedy і які стратегії AL їх використовують?

<details>
<summary>Відповіді</summary>
1. Pool-Based, Stream-Based, Query Synthesis, Membership Query. Pool-based — бо IMDb статичний (50K-100K фіксованих рецензій), є чітко визначений unlabeled pool.
2. `ECE = 0.05` — модель в середньому помиляється на 5% при оцінці своєї впевненості (acceptable threshold для PhD). Без калібровки модель видає `[0.99, 0.005, 0.005]` майже на все → ентропія всіх прикладів ~однакова → Entropy = Random.
3. k-means++ — стохастичний seeding пропорційно квадрату відстані до найближчого вже-обраного центру (BADGE). k-Center greedy — детерміністичний: на кожному кроці беремо максимально віддалену точку (CoreSet).
</details>

> 🎯 **TL;DR:** Pool-Based AL loop — 5 кроків (`train → score pool → select batch → query oracle → augment labeled set`), що повторюються до досягнення `budget`, `plateau` чи `target`. Кожна стратегія (Random / Entropy / BADGE / CoreSet) "вмикається" на кроці 2 — scoring. Решта кроків — спільна інфраструктура.

## ✨ Aha-moment
У production-pipeline AL loop може йти **22 ітерації × 10-30 хв retraining на GPU = 4-11 GPU-годин на ОДИН прогон**. Якщо у тебе 7 стратегій × 5 seed'ів = 35 повних AL-експериментів — це **140-385 GPU-годин**. Один баг у scoring-функції (наприклад, забув `softmax` перед entropy) = два дні роботи в смітник. Тому **тести інваріантів на mini-pool до full-run обов'язкові** — це не зайвий перфекціонізм, це гроші і час.

## 🧒 Пояснення «як для 10-річного»

Уяви фабрику, де ти збираєш машинки:

1. **Train:** з наявних деталей (labeled pool) збираєш робочу машинку (model).
2. **Score Pool:** береш кошик з усіма зайвими деталями (unlabeled pool) і оглядаєш кожну: "наскільки ця деталь зробила б машинку кращою?"
3. **Select top-K:** береш топ-200 найкорисніших деталей з кошика.
4. **Query Oracle:** йдеш до інженера-наставника (oracle), він каже, до якого типу належить кожна.
5. **Augment Labeled:** додаєш ці 200 деталей із зрозумілими типами до твоєї робочої тумбочки.
6. Повертаєшся до кроку 1 — збираєш нову машинку, але вже з 700 деталями замість 500.

Стоп — коли (а) інженер сказав 5000 разів і втомився (budget), (б) три ітерації поспіль машинка не стає кращою (plateau), або (в) машинка вже їздить ідеально (target).

> 💡 **Аналогія:** AL loop = виробничий конвеєр. Стратегія — це інспектор, який каже "беремо цю деталь, а не іншу". Без інспектора (Random) — теж щось буде, але потрібно у 5× більше деталей.

## 📚 Розгортаємо тему

### Чому це важливо
**AL loop — це "control flow" всього проєкту.** Усі AL-стратегії (Day 20-27) — це різні реалізації одного інтерфейсу `query(X_pool, labeled_mask, model) → indices`. Без чіткого loop'у порівняння стратегій нечесне: одна може використовувати warm-start, інша cold; одна перевчатися 3 епохи, інша 50; одна оцінюватися кожну ітерацію, інша рідше. **Loop фіксує усе, крім самої стратегії**, щоб різниця в результатах була атрибутована саме стратегії.

### Mermaid-діаграма AL loop

```mermaid
graph TD
    Init[Initialize: stratified seed<br/>L = 500, U = N-500] --> A[1. Train model on L]
    A --> B[2. Score Unlabeled Pool U<br/>via strategy φ]
    B --> C[3. Select top-K=200 indices Q]
    C --> D[4. Query Oracle<br/>labels = oracle Q]
    D --> E[5. Augment: L ← L ∪ Q, U ← U \ Q]
    E --> F{Stopping criterion?<br/>budget OR plateau OR target}
    F -->|Continue| A
    F -->|Stop| G[Final evaluate + log AULC]
```

### Як це працює (формально)

**Pseudocode (відповідає `weak-al/src/weak_al/al_loop.py:ALRunner.run`):**

```python
def run(strategy, oracle, X, y, X_test, y_test,
        budget=500, batch_size=20, initial_seed=20, epochs=50):
    # === Step 0: ініціалізація стратифікованим seed ===
    labeled_mask = stratified_initial_mask(y, initial_seed)
    budgets, f1_scores = [], []

    # === Перший evaluate з seed-моделлю ===
    model = train_mlp(X[labeled_mask], y[labeled_mask], epochs=epochs)
    f1 = evaluate(model, X_test, y_test)["f1_macro"]
    budgets.append(labeled_mask.sum())
    f1_scores.append(f1)

    acquired = 0
    while acquired < (budget - initial_seed):
        # === Step 2: score + Step 3: select ===
        query_idx = strategy.query(X, labeled_mask, model,
                                    y_pool=y, num_classes=num_classes)

        # === Step 4: oracle reveals labels ===
        labels = oracle.query(query_idx)

        # === Step 5: augment ===
        labeled_mask[query_idx] = True
        acquired += len(query_idx)

        # === Step 1 next iter: retrain (COLD-START) ===
        model = train_mlp(X[labeled_mask], y[labeled_mask], epochs=epochs)
        f1 = evaluate(model, X_test, y_test)["f1_macro"]
        budgets.append(labeled_mask.sum())
        f1_scores.append(f1)

    aulc = compute_aulc(budgets, f1_scores)
    return {"budgets": budgets, "f1_scores": f1_scores, "aulc": aulc}
```

### Retraining inline block: cold vs warm у деталях

Як і обговорено в Day 12, у `weak-al/` обрано **cold-start**: `train_mlp(...)` створює новий MLP кожну ітерацію. Це важливо саме у Pool-Based loop:

| Аспект | Cold-start | Warm-start |
|---|---|---|
| Час на ітерацію (`weak-al/` MLP) | ~30с | ~5с (1-2 epoch'и fine-tune) |
| Час на ітерацію (DistilBERT GPU) | 10-30 хв | 1-5 хв |
| Накопичений bias | Ні | Так (особливо на ранніх ітераціях) |
| Path-dependency | Ні | Так — результат залежить від порядку додавання батчів |
| Зручність порівняння стратегій | **Висока** | Низька — змішує strategy-effect і path-dependency |
| GPU-вартість на повний прогон | Висока | Низька |

Для PhD-дослідження cold-start — методологічно "чисте" рішення. Якщо комісія питає "як ваші результати зміняться при warm-start?" — це окремий **ablation**, не main result.

### Stopping criteria — три варіанти

1. **Budget exceeded:** `labels_used ≥ budget`. Найпростіший і найчастіший stop. У `databricks-final/` — `budget = 5000`; у `weak-al/` defaults — `budget = 500` (для unit-tests і швидких dev-прогонів).
2. **Performance plateau:** `f1_macro` не зростає більше ніж на `ε = 0.003` (0.3%) протягом `K = 3` послідовних ітерацій. Економить лейбли: якщо BADGE вийшов на 92% F1 і завмер — нема сенсу витрачати ще 2000 лейблів.
3. **Target reached:** `f1_macro ≥ 0.93`. Якщо досягли цільового рівня раніше budget'у — стоп. Корисно для production: "досягли SLA — хватить мітити".

У `weak-al/al_loop.py` реалізовано лише **budget-based** stop (`while acquired < (budget - initial_seed)`). Plateau і target — потенційні расширення, але для PhD-paper budget-based достатньо: рівні `f1_macro vs labels_used` на однаковому budget — найчесніше порівняння.

### Batch size як trade-off

| `batch_size` | Якість AL | GPU-вартість | Коли використовувати |
|---|---|---|---|
| 1 (sequential AL) | Найкраща (теоретично) | Катастрофічна — `budget` retrains | Лише академічні дослідження на крихітних датасетах |
| 20-50 | Висока | Висока — `budget/batch` retrains | `weak-al/` defaults для швидких dev-експериментів |
| 100-200 | Хороша (індустріальний стандарт) | Помірна | `databricks-final/` production: 22 ітерації на 5000 budget |
| 500-1000 | Знижена — batch-redundancy | Низька | Швидкі baselines, прототипи |

**Trade-off:** мала batch_size → модель перенавчається частіше → AL-сигнал свіжіший → краще обираємо. Велика batch_size → менше retrains → дешевше, але якщо стратегія не враховує diversity (Entropy), у батчі будуть дуже схожі приклади (всі "на межі"). BADGE/CoreSet вирішують цю проблему через diversity-aware вибір (Day 26-27).

### Labeled / Unlabeled tracking

У `weak-al/` усе зберігається через **boolean mask** (`labeled_mask: np.ndarray[bool]` довжини N):

- `labeled_mask[i] == True` → приклад `i` у labeled pool.
- `labeled_mask[i] == False` → приклад `i` ще в unlabeled pool.
- `~labeled_mask` дає unlabeled, `np.where(labeled_mask)[0]` — індекси labeled.

Альтернатива — підтримувати два окремих масиви `X_labeled`, `X_unlabeled`. Гірше: на кожній ітерації треба `concat / split`, O(N) overhead на копіювання. Mask — O(1) на оновлення, O(N) на запит — оптимальний компроміс.

### Test set never touched

**Інваріант:** test set фіксується **до** запуску AL і **ніколи** не використовується ні в seed, ні у scoring. У `ALRunner.__init__` `X_test, y_test` — окремі аргументи; у `query()` стратегії бачать тільки `X_train` + `labeled_mask`.

Якщо рецензент знайде, що test set хоч раз "просочився" у scoring — це **defense-killer**: уся exp-частина дискваліфікована. Тримай в голові: test set — це **swimming pool за склом**, ти на нього дивишся (final evaluate), але не торкаєшся.

### Типові пастки
- **Перезаписати `labeled_mask` копією** (`labeled_mask = ...`) замість in-place (`labeled_mask[idx] = True`) → у Python `mask` стає локальною змінною, оригінал не оновлюється. У `al_loop.py:140` спеціально in-place: `labeled_mask[query_idx] = True`.
- **Не оновити `acquired`** після query → нескінченний цикл. Перевіряй: `acquired += len(query_idx)`.
- **Останній батч може бути меншим за `batch_size`** якщо `budget - initial_seed` не ділиться націло. Розв'язок у `al_loop.py:120, 124-126`: `remaining_budget = min(batch_size, ...)` + тимчасова заміна `strategy.batch_size`.
- **Випадково score'ити вже-розмічені** приклади → стратегія обере дублікати. Перевір: у BaseStrategy має бути перевірка `valid_idx = np.where(~labeled_mask)[0]` перед `top_K`.
- **`epochs=3` на маленькому seed** — недонавчена модель, scoring шумний. У `weak-al/` defaults `epochs=50` для MLP над frozen SBERT — достатньо для convergence.

## 🔑 Ключові факти
- 📌 **5 кроків AL loop:** Train → Score → Select top-K → Query Oracle → Augment Labeled.
- 📌 **Стратегія "вмикається" на кроці 2 (Score)** — решта кроків спільна для всіх AL-методів.
- 📌 **3 stopping criteria:** budget, plateau, target. У `weak-al/al_loop.py` — лише budget.
- 📌 **Test set never touched** — фіксується до запуску, не входить ні в seed, ні в score. Інваріант.
- 📌 **Labeled tracking через boolean mask** — O(1) update, O(N) query. Стандарт.
- 📌 **batch_size trade-off:** малий → дорого, але якісно; великий → дешево, але batch-redundancy.
- 📌 **Cold-start retraining у weak-al/** — `train_mlp` створює новий MLP щоразу (рядок 161-167).

## 💻 Покажи в коді
**Файл:** `weak-al/src/weak_al/al_loop.py:94-157` — метод `ALRunner.run()`.

Ключові фрагменти (з реальними рядками):

**Ініціалізація seed і перший eval (94-117):**
```python
def run(self) -> Dict[str, Any]:
    labeled_mask = self._stratified_initial_mask()       # рядок 104
    budgets: list[int] = []
    f1_scores: list[float] = []

    n_iterations = max(1, (self.budget - self.initial_seed) // self.batch_size)
    pbar = tqdm(total=n_iterations + 1, desc=...)

    # ---- First evaluation with initial seed ----
    model = self._train(labeled_mask)                    # рядок 112 (Step 1)
    result = self._evaluate(model, labeled_mask)
    budgets.append(int(labeled_mask.sum()))
    f1_scores.append(result["f1_macro"])
    pbar.update(1)
```

**Основний цикл (118-150):**
```python
    acquired = 0
    while acquired < (self.budget - self.initial_seed):  # рядок 119: stopping
        remaining_budget = min(self.batch_size, self.budget - self.initial_seed - acquired)
        if remaining_budget <= 0 or self._unlabeled_count(labeled_mask) == 0:
            break                                         # safe stop on empty pool

        original_bs = self.strategy.batch_size
        self.strategy.batch_size = remaining_budget       # рядки 124-126: останній батч

        query_kwargs: dict = {
            "y_pool": self.y_train,
            "num_classes": self.num_classes,
        }
        query_idx = self.strategy.query(                  # рядок 132: Step 2+3
            self.X_train, labeled_mask, model, **query_kwargs
        )

        self.strategy.batch_size = original_bs

        # Oracle reveals labels (AutoOracle just looks up ground truth)
        _ = self.oracle.query(query_idx)                  # рядок 139: Step 4
        labeled_mask[query_idx] = True                    # рядок 140: Step 5 (in-place!)
        acquired += len(query_idx)

        # Retrain and evaluate                            # рядки 143-148: next iter Step 1
        model = self._train(labeled_mask)
        result = self._evaluate(model, labeled_mask)
        budgets.append(int(labeled_mask.sum()))
        f1_scores.append(result["f1_macro"])
        pbar.update(1)
```

**AULC accumulation на виході (152-157):**
```python
    aulc = compute_aulc(budgets, f1_scores)
    return {
        "budgets": budgets,
        "f1_scores": f1_scores,
        "aulc": aulc,
    }
```

**AULC** (Area Under Learning Curve) — головна агрегована метрика для порівняння стратегій; детально на Day 32.

## 🧠 Мікро-завдання (10-15 хв)
1. **Завдання 1:** Перерахуй послідовність викликів у `ALRunner.run()` за одну повну ітерацію (без seed-init). Підпиши, на якому рядку коду знаходиться кожен з 5 концептуальних кроків AL loop.
2. **Завдання 2:** Що зміниться у `labeled_mask` і `acquired` після першої ітерації при `initial_seed=20`, `batch_size=20`, `budget=100`? Скільки ітерацій буде всього?
3. **Завдання 3:** Запропонуй найпростіший спосіб додати **plateau-stop** у `run()`: 3-4 рядки коду + умова. Де вставити в існуючий цикл?

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному PhD-колезі** (~3 хв):
- 5 кроків AL loop і де у цьому циклі "вмикається" стратегія.
- Чому test set ніколи не торкаємось у scoring.
- Які трейдофи між `batch_size = 1`, `batch_size = 200`, `batch_size = 1000`.
- Чому cold-start retraining вибрано для PhD-проєкту.

Критерій успіху: розмалював 5 коробочок з пам'яті, чітко назвав файл `al_loop.py:run`, знаєш `initial_seed`, `batch_size`, `budget` як головні гіперпараметри.

## ❓ Самоперевірка
1. **Намалюй по пам'яті** Mermaid-діаграму AL loop з усіма 5 кроками і умовою зупинки.
2. Який інваріант про test set обов'язковий, і чому його порушення = defense-killer?
3. Якщо `budget = 5000`, `initial_seed = 500`, `batch_size = 200` — скільки повних ітерацій буде у `weak-al/al_loop.py`?
4. Чому in-place `labeled_mask[query_idx] = True` критично, а `labeled_mask = labeled_mask.copy(); ...` зламає loop?
5. Чим plateau-stop вигідний відносно budget-stop у production AL?

<details>
<summary>Відповіді</summary>
1. Init seed → 1. Train → 2. Score Pool (strategy φ) → 3. Select top-K → 4. Query Oracle → 5. Augment Labeled → check stopping → repeat or stop. Стрілка з 5 повертається до 1.
2. Test set ніколи не входить у seed, scoring, retraining. Якщо `query()` бачить `X_test` — strategy може обрати приклад з нього → leakage → AL не "вгадує" що корисно, а "вчиться на іспиті". Уся exp-частина дискваліфікована.
3. `(5000 - 500) / 200 = 22.5 → 22 повних ітерацій + 1 часткова з batch=100`. Loop робить 22 батчі по 200, потім останній батч `remaining_budget = min(200, 100) = 100`. Усього 23 retraining steps.
4. У Python `labeled_mask = ...` ребіндить локальну змінну — посилання у `query_kwargs` та `oracle.query(...)` теж змінюються, але масив, що передається в `self._train(...)`, може лишатися старим. In-place оновлення гарантовано модифікує існуючий масив, що його бачать усі компоненти.
5. Plateau-stop економить лейбли: якщо стратегія "застрягла" — нема сенсу витрачати решту budget. Виграш — гроші на оракулі (для реального human-annotator) або GPU-час (для simulated). У production-AL стандарт.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| 5 кроків AL loop? | Train → Score Pool → Select top-K → Query Oracle → Augment Labeled. |
| Де у loop "вмикається" стратегія? | На кроці 2 (Score Pool) — `strategy.query(X, labeled_mask, model)`. |
| 3 stopping criteria? | Budget exceeded, performance plateau, target reached. |
| Який stop реалізовано у `weak-al/`? | Лише budget-based (`while acquired < budget - initial_seed`). |
| Чому test set never touched? | Інваріант для чесної evaluation; його порушення = defense-killer. |
| Як зберігаємо labeled vs unlabeled? | Через boolean mask `labeled_mask: np.ndarray[bool]` довжини N. |
| Trade-off `batch_size = 1` vs `batch_size = 200`? | 1 — найкраща якість, катастрофічна вартість; 200 — стандарт production, ризик batch-redundancy. |
| Скільки ітерацій при budget=5000, seed=500, batch=200? | 22 повних + 1 часткова з batch=100. |
| Cold-start у `weak-al/` — який метод? | `_train()` викликає `train_mlp()` що створює свіжий MLP щоразу. |
| Чому in-place `labeled_mask[idx] = True`? | Щоб уникнути рестарту посилань і непослідовності між компонентами loop. |
| Що таке AULC? | Area Under Learning Curve — інтеграл `f1_macro` по `labels_used`; головна агрегована метрика AL (Day 32). |

## 📖 Ключова література
- **Settles, B. (2010)** "Active Learning Literature Survey" — розділ 2 (Pool-Based Sampling), формальна постановка loop'у.
- **Ren, P., Xiao, Y., Chang, X., et al. (2021)** "A Survey of Deep Active Learning" — ACM Computing Surveys, vol. 54. https://arxiv.org/abs/2009.00236 — сучасна оглядова, фокус на deep AL, обговорення batch-mode AL і diversity.
- **Sener, O. & Savarese, S. (2018)** "Active Learning for Convolutional Neural Networks: A Core-Set Approach" — ICLR. https://arxiv.org/abs/1708.00489 — паралельно обґрунтовує batch-AL i вводить k-Center geometry (Day 26).

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Яка ваша stopping criterion? Що буде, якщо batch_size = 1 vs batch_size = 200?"
   **Як відповідати:** (а) У `weak-al/` стопимось коли `labels_used ≥ budget` (5000 у production-config); plateau і target — заплановані ablation, не main result. (б) `batch_size = 1` теоретично оптимальний (sequential AL, модель перенавчається після кожного лейблу), але 22 × 5000 = 110K retrainings — нереально на GPU. (в) `batch_size = 200` — індустріальний стандарт, баланс між частотою scoring (свіжість сигналу) і вартістю retrain'ів. (г) При batch_size = 1000 у Entropy-стратегії спостерігається batch-redundancy (200+ дуже схожих прикладів "на межі"); BADGE/CoreSet захищають від цього через diversity.
2. **Питання комісії:** "Як ви гарантуєте, що test set ніколи не використовується у scoring?"
   **Як відповідати:** (а) Архітектурно: `ALRunner.__init__` приймає `X_train, X_test` як окремі параметри; `strategy.query(...)` ніколи не бачить `X_test`. (б) Тести: `tests/test_al_loop_invariants.py` перевіряє, що після `run()` `labeled_mask` має ту саму довжину, що `X_train`, і test indices недоступні. (в) Reproducibility: фіксований `seed` дає однакові `query_idx` при повторному запуску, що easy to audit.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 12 (`12_active_learning_intro.md`) — AL як парадигма; День 09 (`09_calibration_uncertainty_quality.md`) — без калібровки scoring шумний; День 11 (`11_math_kmeans_kcenter.md`) — k-means/k-Center як алгоритми, що "сидять" у кроці Score у BADGE/CoreSet; День 07 (`07_f1_macro_class_imbalance.md`) — `f1_macro` як метрика на learning curve.
- 🔜 **Розвивається у:** День 14 (`14_oracle_real_vs_simulated.md`) — деталі кроку 4 (oracle); День 16-17 (`16_seed_selection.md`, `17_seed_stratification.md`) — деталі ініціалізації seed; Day 20-27 — конкретні `strategy.query(...)` реалізації; Day 32 (`32_learning_curves_aulc.md`) — AULC як аggregation на виході loop'у.
- 🎓 **PhD-зв'язок:** Day 13 — це "Algorithm 1" псевдокод у твоєму paper'і. Mermaid-діаграма — кандидат на Figure 1. Defense: будь готовий розписати кожен крок як одне речення і знати, який саме рядок коду це робить (`al_loop.py:104, 112, 132, 139, 140, 144`).
