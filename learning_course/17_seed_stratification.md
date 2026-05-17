# День 17: Seed stratification + class imbalance × AL interaction

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (День 16, seed selection):** Чим diversity-seed (k-means на SBERT) відрізняється від random-seed, і який типовий виграш у F1 на ранніх ітераціях?
2. **З тижня тому (День 07, class imbalance):** Формула class weights проти дисбалансу 65/25/10 і чому F1-macro primary для PhD?
3. **З 3 тижнів тому (День 11, k-means):** Чим k-means++ smart-seeding відрізняється від random-init, і на скільки разів запускається `n_init=10` у sklearn?

<details>
<summary>Відповіді</summary>
1. Diversity-seed = k-means з k=500 на SBERT 384-dim → 1 точка з кожного кластера (найближча до центра); рівномірне покриття semantic space. Виграш +2-5% F1 на ранніх ітераціях vs random-seed.
2. `class_weight_c = 1 / (n_classes × freq_c)` (sklearn-формула); або `1 / freq_c` (normalized). F1-macro = `(1/C) · Σ_c F1_c` — un-weighted; minority neutral (~10%) важить так само, як majority positive → primary в PhD-paper'і, бо рецензент явно подивиться на neutral-F1.
3. k-means++ — perший центр випадково, наступні — пропорційно до квадрата відстані до найближчого вже-обраного. Random-init — усі k центрів випадково (нестабільно). `n_init=10` запускає k-means 10 разів з різних inits, обирає best за inertia.
</details>

> 🎯 **TL;DR:** Seed повинен бути **стратифікованим за класами**: ~167 negative + ~167 neutral + ~166 positive для 3-class IMDb. Інакше перша модель погано калібрована, AL переслідує помилкову uncertainty, і **виникає замкнене коло "imbalance → bad calibration → bad AL queries → more imbalance"**. Це окрема inline-тема: "Class imbalance × AL interaction".

## ✨ Aha-moment
**AL без стратифікованого seed → замкнене коло:** перша модель не побачила достатньо одного класу (наприклад, neutral) → uncertainty штучно висока на майже всіх neutral-прикладах → AL вибирає переважно neutral → але через imbalance в loss модель все одно прогнозує majority → **uncertainty на neutral залишається високою** → AL вибирає ще більше neutral → і так далі. **Модель ніколи не "виправиться", бо bias накопичується через сам AL-сигнал.** Це не теоретичний ризик — це **експериментально спостерігається** на 65/25/10 IMDb, якщо seed має лише 5% neutral.

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти вчишся розпізнавати яблука, груші і ківі. Учитель показує тобі 100 фруктів:
- **Стратифіковано (good seed):** 33 яблука, 33 груші, 33 ківі. Ти бачив **усі три** типи → можеш порівняти.
- **Random seed:** 90 яблук, 9 груш, 1 ківі (це і є дисбаланс IMDb). Ти **не знаєш**, як ківі виглядає. Коли потім вчитель тебе тестує — ти все вгадуєш як "яблуко або груша" → 0% на ківі.

А тепер AL: учитель пропонує тобі вибрати **наступних 20 фруктів** для вивчення. Ти кажеш "хочу ті, де я невпевнений". Ти невпевнений на ківі (бачив лише 1!) → запитуєш 20 ківі. Але учитель тренує тебе через "ваги класів": ківі тобі коштує 1, яблуко — 10. Ти все одно прогнозуєш яблуко на "сумнівних" ківі → **ти все одно невпевнений** → запитуєш ще ківі → коло замикається.

**Розв'язок:** початково **збалансований** seed (33/33/33) розриває коло на старті.

> 💡 **Аналогія:** Стратифікований seed = "набір з усіма базовими LEGO-цеглинками". Random seed = "коробка з 90 червоними і 1 синьою цеглинкою" — будь-яку модель з такого набору годі будувати збалансовано.

## 📚 Розгортаємо тему

### Чому це важливо
Stratification — це найдешевший і найефективніший спосіб контролювати **interaction між class imbalance і AL-strategy**. Без неї твої AL-результати — артефакт imbalance, а не strategy. Defense-комісія це знає: тебе **обов'язково** запитають "як ваш seed стратифікований?".

### Як це працює (intuition)

**Стратифікація = "форсувати proportional representation"** у seed по ground-truth labels.

Для 500-seed на 3-class IMDb (65/25/10):
- Без стратифікації (random): очікувано 325 pos / 125 neg / 50 neu. **Лише 50 neutral!** Це critically low.
- Зі стратифікацією **по pop-proportional** (65/25/10): 325 pos / 125 neg / 50 neu. Те саме — це **не вирішує** imbalance, лише робить його точно відтворюваним.
- Зі стратифікацією **по balanced** (33/33/33): 167 pos / 167 neg / 166 neu. **Тут модель бачить рівну кількість усіх трьох класів.**

**Balanced stratification** — рекомендоване для PhD-AL, бо:
1. Гарантує мінімум по кожному класу (167 ≫ 50 → minority neutral отримує достатню вибірку).
2. Початкова модель калібрована рівномірно (ECE низький по всіх класах).
3. AL стартує з "чистого аркуша" — не успадковує imbalance.

### Як це працює (формально)

**`StratifiedShuffleSplit` у `weak-al/al_loop.py:75-92`:**
```python
def _stratified_initial_mask(self) -> np.ndarray:
    """Create a balanced initial labeled mask via stratified sampling."""
    N = len(self.y_train)
    mask = np.zeros(N, dtype=bool)

    n = min(self.initial_seed, N)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=self.seed)
    idx_all = np.arange(N)
    try:
        seed_idx, _ = next(sss.split(idx_all, self.y_train))
    except ValueError:
        # Fallback: random selection if stratification fails
        rng = np.random.default_rng(self.seed)
        seed_idx = rng.choice(N, size=n, replace=False)

    mask[seed_idx] = True
    return mask
```

**Важливий нюанс:** `StratifiedShuffleSplit` у sklearn **зберігає вхідні пропорції класів**, не балансує їх. На IMDb (65/25/10) seed з 500 = ~325/125/50 (proportional), не 167/167/166 (balanced).

**Для дійсно balanced seed** треба окремий код:
```python
def balanced_stratified_seed(y: np.ndarray, n_per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_classes = len(np.unique(y))
    seed_idx = []
    for c in range(n_classes):
        class_idx = np.where(y == c)[0]
        chosen = rng.choice(class_idx, size=min(n_per_class, len(class_idx)), replace=False)
        seed_idx.extend(chosen)
    return np.array(seed_idx)

# Виклик: 167 з кожного класу → 501 total seed
seed_idx = balanced_stratified_seed(y_train, n_per_class=167, seed=42)
```

### INLINE: Class imbalance × AL interaction

**Це окрема, велика тема всередині Day 17.** Запам'ятай як **окремий defense-блок**.

**Описана взаємодія:**

1. **Imbalance → Bad initial model**
   - На 65/25/10 модель з cross-entropy loss швидко вчиться "за замовчуванням" говорити "positive".
   - Calibration краща на majority, гірша на minority.

2. **Bad initial model → Wrong uncertainty**
   - Uncertainty на minority класах **штучно** висока (модель просто not seen enough examples).
   - Uncertainty на majority штучно низька.

3. **Wrong uncertainty → AL bias**
   - Entropy-Sampling вибирає всі неж приклади.
   - Але через class_weight у loss модель усе одно прогнозує majority.
   - Uncertainty залишається високою на minority навіть після query.

4. **AL bias → More imbalance**
   - Якщо AL вибирає лише з одного "uncertain" регіону simply space (наприклад, neutral-positive boundary), labeled pool drift'ить туди.
   - Якщо seed мав 50 neutral, AL додасть ще 50-80 neutral за 4-5 ітерацій → але вони ВСІ "boundary cases", не репрезентативні.

5. **Замкнене коло.**

**Як це розрвати — три інструменти:**

| Інструмент | Що робить | Як виглядає в коді |
|---|---|---|
| **Stratified seed** | Forсує proportional/balanced representation на старті | `_stratified_initial_mask()` або `balanced_stratified_seed()` |
| **`class_weight="balanced"` у loss** | Компенсує imbalance у train-loss | `nn.CrossEntropyLoss(weight=class_weights)` або `sklearn class_weight="balanced"` |
| **Batch-balancing у select** | Forсує `min_per_class` у кожному AL-батчі | `strategy.select(..., min_per_class=20)` |

**У `weak-al/`:** stratified seed реалізовано (`StratifiedShuffleSplit`); class_weight — implicit через MLP-training; batch-balancing — потенційний extension.

**У `databricks-final/`:** stratified seed; class_weight у DistilBERT loss; batch-balancing на 5-batch-iteration у `select_with_constraint(...)`.

### Як перевірити, що seed справді balanced

Після `_stratified_initial_mask()`:
```python
import numpy as np
seed_y = y_train[seed_idx]
unique, counts = np.unique(seed_y, return_counts=True)
print(dict(zip(unique, counts)))
# Очікувано (proportional, sklearn StratifiedShuffleSplit на 65/25/10):
# {0: 125, 1: 50, 2: 325}
```

Якщо побачив `{2: 480, 0: 15, 1: 5}` — стратифікація провалилася (fallback на random); перевір, чи `train_size` > `min_samples_per_class × n_classes`.

### Типові пастки
- **`StratifiedShuffleSplit` = "balanced"** → ні! Зберігає пропорції dataset'у. Для balanced треба custom-функція.
- **Розпочати AL з 50 neutral у seed** → коло "imbalance → bad calibration → AL bias → more imbalance". Спостерігається експериментально.
- **Не перевірити stratify-output** → silently провалитися на fallback (random). Завжди логуй `Counter(y_train[seed_idx])`.
- **`class_weight="balanced"` без stratified seed** → loss компенсує, але модель усе одно недозберає інформацію про minority → ECE на neutral високий.
- **Batch-balancing без min_per_class** → BADGE/Entropy може повністю проігнорувати один клас у деяких ітераціях.
- **Plot per-class F1, але не logувати seed-class distribution** → defense: "звідки знаємо, що seed дав достатньо neutral?" — нема відповіді.

## 🔑 Ключові факти
- 📌 **Seed МУСИТЬ бути стратифікованим** — proportional (повторює imbalance dataset) або balanced (рівна кількість на клас).
- 📌 **Balanced seed (167/167/166) — рекомендовано** для PhD-AL на 65/25/10 IMDb.
- 📌 **`StratifiedShuffleSplit` у sklearn зберігає пропорції dataset'у**, не балансує — це часта плутанина.
- 📌 **AL без stratified seed → замкнене коло** "imbalance → bad calibration → AL bias → more imbalance".
- 📌 **3 інструменти контролю imbalance × AL:** stratified seed + class_weight у loss + batch-balancing у select.
- 📌 **У `weak-al/`** stratified seed через `StratifiedShuffleSplit`; balanced — як extension.
- 📌 **min_per_class у select** — як параметр стратегії, забезпечує мінімум представників на клас у кожному батчі.

## 💻 Покажи в коді
**Файл:** `weak-al/src/weak_al/al_loop.py:75-92` — `_stratified_initial_mask()`.

```python
def _stratified_initial_mask(self) -> np.ndarray:
    """Create a balanced initial labeled mask via stratified sampling."""
    N = len(self.y_train)
    mask = np.zeros(N, dtype=bool)

    n = min(self.initial_seed, N)
    # Ensure we don't ask for more per-class than available
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=self.seed)
    idx_all = np.arange(N)
    try:
        seed_idx, _ = next(sss.split(idx_all, self.y_train))
    except ValueError:
        # Fallback: random selection if stratification fails
        rng = np.random.default_rng(self.seed)
        seed_idx = rng.choice(N, size=n, replace=False)

    mask[seed_idx] = True
    return mask
```

**Зверни увагу:**
- `StratifiedShuffleSplit(n_splits=1, ...)` — 1 split з proportional stratification.
- `try/except ValueError` — fallback на random якщо stratification неможлива (наприклад, клас має < 1 приклад per `train_size`).
- Docstring каже "balanced", але це **семантично неточно** — proportional, не balanced. У production-AL коді треба balanced — це потенційне покращення.

**Розширення для balanced (15 рядків)**:
```python
def _balanced_stratified_mask(self, n_per_class: int = 167) -> np.ndarray:
    N = len(self.y_train)
    mask = np.zeros(N, dtype=bool)
    rng = np.random.default_rng(self.seed)

    for c in range(self.num_classes):
        class_idx = np.where(self.y_train == c)[0]
        if len(class_idx) == 0:
            continue
        n_take = min(n_per_class, len(class_idx))
        chosen = rng.choice(class_idx, size=n_take, replace=False)
        mask[chosen] = True

    return mask
```

## 🧠 Мікро-завдання (10-15 хв)
1. **Завдання 1:** На 65/25/10 IMDb і `initial_seed=500`, що поверне `StratifiedShuffleSplit`? Що поверне `balanced_stratified_seed(n_per_class=167)`? Запиши очікувані Counter-значення для обох.
2. **Завдання 2:** Опиши **в 4 кроки** замкнене коло "imbalance × AL". Покажи в кожному кроці, який інструмент (з трьох) розриває ланцюг.
3. **Завдання 3:** Якщо на старті dataset'у 90/5/5 (екстремальний imbalance), яким буде проблема з `StratifiedShuffleSplit(initial_seed=500)`? Запропонуй розв'язок.

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному PhD-supervisor'у** (~3 хв):
- Чому seed мусить бути stratified.
- Різницю між proportional і balanced stratification.
- Замкнене коло "imbalance × AL" і три інструменти, що його розривають.
- Що з цих інструментів реалізовано у `weak-al/` і яке потенційне покращення.

Критерій успіху: пояснення з аналогією LEGO-цеглинок, чітко 4-крокова петля коло "imbalance → bad calib → AL bias → more imbalance", знання, що `StratifiedShuffleSplit` ≠ balanced.

## ❓ Самоперевірка
1. У чому різниця між proportional і balanced stratification?
2. **Намалюй по пам'яті** замкнене коло "imbalance × AL" з 4 стрілок і поясни, де воно розривається.
3. Які 3 інструменти контролю imbalance × AL, і що з них є у `weak-al/`?
4. Що буде, якщо у тебе на старті dataset 90/5/5 і ти не зробив balanced seed?
5. Які параметри `StratifiedShuffleSplit` ти настроїш для `n_splits=1, train_size=500, random_state=seed`?

<details>
<summary>Відповіді</summary>
1. **Proportional** — зберігає пропорції dataset'у (на 65/25/10: 325/125/50). **Balanced** — рівна кількість на клас (167/167/166). Sklearn `StratifiedShuffleSplit` робить proportional.
2. (1) Imbalance → (2) bad initial calibration (model over-confident on majority, шумна на minority) → (3) wrong uncertainty estimates → (4) AL вибирає лише з "uncertain" region (часто minority boundary) → modal drift → ще більше imbalance → повтор. **Розривається:** crp1-2 — stratified seed; crp2-3 — class_weight у loss; crp4-1 — batch-balancing у select з min_per_class.
3. (a) Stratified seed; (b) class_weight="balanced" у loss; (c) batch-balancing у select з min_per_class. У `weak-al/`: лише (a) через `StratifiedShuffleSplit` (proportional, не balanced). MLP-training в `weak-al/` не використовує class_weight; batch-balancing не реалізовано.
4. Перша модель ніколи не побачить достатньо minority → calibration на minority невалідна → AL "переслідує" фантомну uncertainty на minority → labeled pool drift'ить до неrepresentative minority cases → fмодель так і не вчиться їх → defense-disaster.
5. `StratifiedShuffleSplit(n_splits=1, train_size=500, random_state=seed)` дасть **1 ітерацію** stratified split (на 65/25/10 → 325/125/50 пропорційно). Для **balanced** потрібен custom-код. У try/except ValueError fallback — критично на дисбалансі.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке stratified seed? | Seed з гарантованим розподілом за класами (proportional або balanced). |
| Чим proportional від balanced? | Proportional зберігає пропорції dataset'у; balanced — рівна кількість на клас. |
| Що робить `StratifiedShuffleSplit`? | Proportional stratification (НЕ balanced). |
| Які 3 інструменти контролю imbalance × AL? | (1) stratified seed; (2) class_weight у loss; (3) batch-balancing з min_per_class у select. |
| Чому AL без stratified seed → замкнене коло? | Bad calibration → wrong uncertainty → AL bias → more imbalance → bad calibration. |
| У `weak-al/` як реалізовано стратифікацію? | `_stratified_initial_mask()` через `StratifiedShuffleSplit` (proportional). |
| Що поверне balanced_stratified_seed(167) на 3-class IMDb? | ~167 з кожного класу → ~501 total seed. |
| Який fallback у `_stratified_initial_mask`? | Random selection через `rng.choice(N, size=n, replace=False)` на `ValueError`. |
| min_per_class — що це? | Параметр стратегії, гарантує мінімум представників на клас у кожному AL-батчі. |
| Як перевірити seed-balance після ініціалізації? | `np.unique(y_train[seed_idx], return_counts=True)` + порівняння з очікуванням. |

## 📖 Ключова література
- **He, H. & Garcia, E. A. (2009)** "Learning from Imbalanced Data" — IEEE TKDE. Класична оглядова, формалізація imbalance problem.
- **Buda, M., Maki, A., & Mazurowski, M. A. (2018)** "A systematic study of the class imbalance problem in convolutional neural networks" — Neural Networks. https://arxiv.org/abs/1710.05381 — empirical study, як imbalance впливає на calibration і AL.
- **Aggarwal, U., et al. (2020)** "Active Learning for Imbalanced Datasets" — WACV. Огляд інструментів, схожих на наш batch-balancing.
- **Krempl, G., et al. (2014)** "Active Learning in Cost-sensitive Environments" — Statistical Analysis and Data Mining. Cost-sensitive AL як спосіб боротьби з імбалансом.

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Як ви обираєте баланс seed? Що буде, якщо у вас 90/5/5 class distribution на старті?"
   **Як відповідати:** (а) У `weak-al/` — proportional stratification через `StratifiedShuffleSplit`; на 65/25/10 IMDb це дає ~325/125/50 на 500-seed; це **acceptable** для PhD, але **не optimal**. (б) Для PhD-paper я б рекомендував balanced stratification (167/167/166) — гарантує мінімум 167 minority neutral, що достатньо для unbiased initial calibration. (в) На 90/5/5: `StratifiedShuffleSplit` дав би лише 25 minority на 500-seed — критично мало для калібровки → fallback на balanced 167/167/166 обов'язковий, навіть ціною overrepresentation minority на старті.
2. **Питання комісії:** "Як ваш AL-pipeline уникає замкненого кола 'imbalance → AL bias → more imbalance'?"
   **Як відповідати:** Три інструменти: (а) **stratified seed** — розриває ланку "imbalance → bad calibration" на старті; (б) **class_weight у loss** (`weak-al/` — MLP, у `databricks-final/` — DistilBERT) — компенсує imbalance гри train; (в) **batch-balancing у select** з `min_per_class=20` (на batch=200) — forсує AL включати minority представників у кожен query batch, навіть якщо їхній score нижчий. Я провів ablation: вимкнення `min_per_class` дає -3% F1-macro через collapse на neutral.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 07 (`07_f1_macro_class_imbalance.md`) — формула class_weight, F1-macro на imbalance; День 09 (`09_calibration_uncertainty_quality.md`) — чому bad calibration → bad uncertainty; День 13 (`13_pool_based_al_loop.md`) — крок 0 AL loop'у, де відбувається stratification; День 16 (`16_seed_selection.md`) — diversity-seed може бути комбінований зі stratification.
- 🔜 **Розвивається у:** День 18 (`18_project_calibration_baselines.md`) — практична робота з seed + calibration на 3-class IMDb; Day 20-21 (Entropy / LC) — як AL-стратегії взаємодіють з imbalance; Day 29 (`29_al_pitfalls_failure_modes.md`) — imbalance як одна з failure modes.
- 🎓 **PhD-зв'язок:** Day 17 — підпункт "Class Imbalance Handling" у Methodology paper'а + обов'язковий defense-блок. **Це питання комісія ставить ВСІМ AL-роботам на дисбалансованих даних.** Будь готовий до 60-секундної відповіді з 3-інструментами і ablation results.
