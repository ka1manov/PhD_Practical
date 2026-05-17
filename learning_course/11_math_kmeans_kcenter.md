# День 11: Математика — k-means, k-means++, k-Center greedy

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (День 10, ентропія):** Чому максимум Shannon's entropy для 3-class розподілу = `log_2 3 ≈ 1.585` біт, і при якому розподілі він досягається?
2. **З тижня тому (День 04, DistilBERT):** Який стандартний learning rate для fine-tuning BERT/DistilBERT і чому саме такий?
3. **З 3 тижнів тому (День -10):** _Курс ще не охопив 3 тижні тому — порожньо._

<details>
<summary>Відповіді</summary>
1. Бо `H ≤ log_2 K` для K-class розподілу, з рівністю при **рівномірному** розподілі `p = [1/3, 1/3, 1/3]`. Інтуїтивно — рівномірний розподіл максимально невизначений, всі класи однаково "несподівані".
2. `LR = 2e-5` (Devlin et al., 2019). Модель уже знає мову після pretraining → треба лише невелика адаптація. Велика LR (1e-3) призведе до catastrophic forgetting — модель забуде pretrained-знання.
3. —
</details>

> 🎯 **TL;DR:** k-means групує точки в `k` кластерів навколо центроїдів, k-means++ обирає smart-початкові центри (proportional до квадрата відстані), k-Center greedy жадібно вибирає найвіддаленіші точки — кожен метод оптимізує різну "diversity" і використовується у різних AL-стратегіях (BADGE → k-means++, CoreSet → k-Center).

## ✨ Aha-moment
**BADGE використовує k-means++ на градієнтних ембеддінгах. CoreSet використовує k-Center greedy на feature-ембеддінгах.** Це не випадковість і не "довільний дизайн" — це два **різні визначення diversity**: k-means++ балансує "ймовірно віддалених" (стохастичний), k-Center детерміністично мінімізує найгірший радіус покриття. Зрозумієш різницю — зрозумієш, чому BADGE і CoreSet поводяться по-різному на minority-класах.

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти організатор весілля і маєш розсадити 100 гостей за `k = 10` столами.

- **k-means** = "розсади так, щоб кожен гість сидів близько до центру свого стола" (мінімізуй суму квадратів відстаней до центрів столів). Якщо тобі дали випадкові початкові точки розсадки — результат буде нестабільний.
- **k-means++** = "перший стіл постав випадково, кожний наступний — там, де **зараз** найбільше "дірок" у покритті". Це і є smart-seeding: ймовірність обрати точку як новий центр пропорційна квадрату відстані до найближчого вже-обраного центру.
- **k-Center greedy** = "перший стіл постав випадково, кожний наступний — у точку, яка зараз найдалі від усіх інших столів". Це детерміністичний жадібний вибір — на кожному кроці беремо **максимально віддалену** точку.

У AL: ми маємо великий unlabeled pool (10K-100K векторів-рецензій) і `budget = 200` міток на ітерацію. Як обрати ці 200 рецензій, щоб вони "покривали" простір якнайширше? Це і є завдання diversity-AL, і саме тут потрібні алгоритми кластеризації.

> 💡 **Аналогія:** k-means = "розсадити компактно". k-Center = "розсадити, щоб найдальший гість був якомога ближче до свого центру" — це **min-max** замість **середнє**.

## 📚 Розгортаємо тему

### Чому це важливо
**Два центральні AL-алгоритми проєкту базуються на цій математиці:**

| AL-стратегія | Алгоритм | Що ембеддиться | Файл проєкту |
|--------------|----------|----------------|--------------|
| **BADGE** (Ash et al., 2020) | k-means++ | Gradient embeddings (`g_x = ∇_θ L(x)`) | `weak-al/src/weak_al/al_strategies/badge.py` |
| **CoreSet** (Sener & Savarese, 2018) | k-Center greedy | Feature embeddings (SBERT 384-d) | `weak-al/src/weak_al/al_strategies/coreset.py` |

Без розуміння цих алгоритмів ти **не зможеш пояснити BADGE/CoreSet** ні в коді, ні на захисті. Це — фундаментальна сторінка методів кластеризації, на якій будуються modern diversity-AL.

### Як це працює (intuition)

**Lloyd's algorithm (класичний k-means):**
1. **Init:** обери `k` точок як початкові центри (зазвичай випадково).
2. **Assign:** кожен point → найближчий центр (Voronoi-розбиття простору).
3. **Update:** новий центр кожного кластера = середнє точок, які до нього потрапили.
4. **Repeat** 2-3 до збіжності (центри перестали рухатися або < `tolerance`).

Проблема — крок 1 (випадкова ініціалізація) **дуже чутливий**. Запустиш 10 разів — отримаєш 10 різних результатів, деякі з них суттєво гірші. **k-means++** виправляє саме це.

**k-means++ (smart seeding):**
1. Перший центр — випадково з даних.
2. Для кожного наступного центру: обери точку `x` з ймовірністю `P(x) ∝ D(x)²`, де `D(x)` — відстань від `x` до найближчого вже-обраного центру.
3. Повторюй `k-1` разів.
4. Далі звичайний Lloyd's algorithm (assign/update).

Ключова ідея — далекі точки **ймовірніше** стануть центрами, але це не детерміністично; випадковість залишає шанс і "середнім" точкам.

**k-Center greedy (детерміністичний extreme):**
1. Перший центр — випадково.
2. На кожному кроці: обери точку, **максимально віддалену** від найближчого вже-обраного центру: `x* = argmax_x min_c ‖x - c‖`.
3. Повторюй `k-1` разів.

Це **min-max problem** — мінімізує найгірший радіус покриття (на відміну від k-means, що мінімізує **суму** квадратів).

### Як це працює (формально)

**k-means objective** (sum-of-squares loss):
```
J(C, μ) = Σ_i Σ_{x ∈ C_i} ‖x - μ_i‖²
```
де `C_i` — кластер `i`, `μ_i` — його центроїд. NP-hard загалом; Lloyd's — локально-оптимальна евристика.

**k-Center objective** (min-max radius):
```
J_kCenter(C) = max_x min_c ‖x - c‖
```
тобто "найдальша точка до свого центру повинна бути якомога ближче". Теж NP-hard; **greedy** дає **2-approximation** (Gonzalez, 1985) — гарантія не гірша за 2× від оптимуму.

**k-means++ guarantee** (Arthur & Vassilvitskii, 2007):
```
E[J(C_kmeans++)] ≤ 8 (ln k + 2) · J_OPT
```
тобто в очікуванні result **𝒪(log k)-approximation** від глобального оптимуму. Без `++` — гарантії нема, може бути arbitrarily bad.

**Псевдокод k-means++:**
```
Input: data X = {x_1, …, x_n}, k
1. c_1 ← uniform random з X
2. For i = 2, …, k:
3.   For each x ∈ X: D(x) ← min_{c ∈ already_chosen} ‖x - c‖
4.   Sample x ∈ X with probability ∝ D(x)²
5.   Append sampled x to chosen centers
6. Return chosen
```

**Псевдокод k-Center greedy:**
```
Input: data X = {x_1, …, x_n}, k, optionally initial labeled set L
1. centers ← L if provided else {random x}
2. For i = 1, …, (k - |L|):
3.   For each x ∈ X \ centers: D(x) ← min_{c ∈ centers} ‖x - c‖
4.   x* ← argmax_x D(x)
5.   centers ← centers ∪ {x*}
6. Return centers \ L (нові вибрані точки)
```

У CoreSet саме крок "initial labeled set L" — фіча: алгоритм враховує вже-розмічені приклади, не вибирає поряд з ними (зменшує redundancy).

### Типові пастки
- **Не запускати k-means кілька разів** → залежно від random init результат може суттєво відрізнятися. `sklearn.KMeans` за замовчуванням робить `n_init=10` — і це не випадковість.
- **Плутати k-means і k-Center** → різні objective! k-means мінімізує **середній квадрат**, k-Center мінімізує **максимум**. На AL це впливає так: k-Center охоче бере **outlier**-точки (бо вони максимізують min-distance), k-means++ — рідше.
- **Забути про масштаб ознак** → k-means чутливий до scale (відстань домінується найбільшою ознакою). При використанні на raw-ембеддінгах нормуй (`StandardScaler` або L2-norm).
- **k-Center зі шумовим pool** → outliers стають центрами, "корисні" точки ігноруються. У CoreSet це лікують через **robust k-Center** або фільтрацію шумових точок (DBSCAN-like).
- **Очікувати, що `k = n_classes`** → ні! У diversity-AL `k = budget` (наприклад, 200), а не кількість класів. Кластери тут не = семантичні класи.

## 🔑 Ключові факти
- 📌 **k-means (Lloyd's algorithm)** — EM-подібна евристика: E-step (assign) + M-step (update); сходиться локально.
- 📌 **k-means чутливий до ініціалізації** — `sklearn` за замовчуванням робить `n_init=10` (10 рестартів).
- 📌 **k-means++ → 𝒪(log k)-approximation** в очікуванні (Arthur & Vassilvitskii, 2007).
- 📌 **k-Center greedy → 2-approximation** (Gonzalez, 1985); детерміністична (з фіксованим start).
- 📌 **k-means objective: середній квадрат**; **k-Center objective: max радіус** — це різні цілі.
- 📌 **BADGE = k-means++ + gradient embeddings**; **CoreSet = k-Center + feature embeddings**.
- 📌 **У AL `k = budget`**, а не `k = num_classes`. Кластери ≠ класи.

## 💻 Покажи в коді
**Файл:** `weak-al/src/weak_al/al_strategies/` (BADGE та CoreSet з'являться у Дні 25-26 проєктних завдань). Для теорії — мінімальний еталонний snippet k-means++:

```python
import numpy as np

def kmeanspp_init(X: np.ndarray, k: int, rng=None) -> np.ndarray:
    """k-means++ seeding. X: [n, d], k: число центрів. Returns: [k, d]."""
    rng = rng or np.random.default_rng()
    n = len(X)
    centers = [X[rng.integers(n)]]                        # 1) перший центр випадково
    for _ in range(k - 1):
        # 2) для кожної точки — квадрат відстані до найближчого центру
        d2 = np.min(
            [np.sum((X - c) ** 2, axis=1) for c in centers],
            axis=0,
        )
        probs = d2 / d2.sum()                             # 3) нормалізація
        idx = rng.choice(n, p=probs)                      # 4) вибір proportional D²
        centers.append(X[idx])
    return np.array(centers)
```

І мінімальний k-Center greedy:

```python
def kcenter_greedy(X: np.ndarray, k: int, labeled_idx=None) -> list:
    """k-Center greedy. labeled_idx — вже-розмічені (як CoreSet bias)."""
    n = len(X)
    if labeled_idx is None or len(labeled_idx) == 0:
        centers = [np.random.randint(n)]
    else:
        centers = list(labeled_idx)
    # min-distance кожної точки до найближчого center
    d = np.min(
        [np.linalg.norm(X - X[c], axis=1) for c in centers],
        axis=0,
    )
    selected = []
    for _ in range(k):
        i = int(np.argmax(d))                             # найвіддаленіша
        selected.append(i)
        # оновлюємо min-distance з урахуванням нового center
        d = np.minimum(d, np.linalg.norm(X - X[i], axis=1))
    return selected
```

**Ключове розрізнення:** у k-means++ випадковість зважена через `np.random.choice(p=probs)` — це стохастичний, але **diversity-biased** вибір. У k-Center greedy — `argmax`, чистий детермінізм (з фіксованим start). Це і є та сама "BADGE vs CoreSet" різниця на рівні одного рядка коду.

## 🧠 Мікро-завдання (10-15 хв)
1. **Завдання 1:** Згенеруй вручну 5 2D-точок: `[(0,0), (1,0), (2,0), (10,0), (20,0)]`. Запусти k-Center greedy з `k=2`, перший центр — `(0,0)`. Який буде другий? (Підказка: argmax min-distance.) Чи буде той самий результат, якщо перший — `(2,0)`?
2. **Завдання 2:** На тих самих 5 точках, опиши **розподіл ймовірностей** на другому кроці k-means++ якщо перший центр — `(0,0)`. Обчисли `D(x)²` для кожної точки і нормалізовану ймовірність. Яка точка має найвищу `P`?

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному PhD-колезі-математику** (~2 хв):
- Що таке Lloyd's algorithm і чому він чутливий до ініціалізації?
- У чому ідея k-means++? Як змінюється approximation guarantee?
- Як k-Center відрізняється від k-means (objective + жадібний алгоритм)?

Критерій успіху: вивести псевдокод k-means++ з пам'яті, назвати approximation guarantees обох алгоритмів, пояснити, чому BADGE обрав k-means++, а CoreSet — k-Center.

## ❓ Самоперевірка
1. Запиши objective function для k-means і k-Center. У чому ключова різниця?
2. Який approximation guarantee у k-means++ і k-Center greedy?
3. **Намалюй по пам'яті** псевдокод k-means++ (5-6 рядків).
4. Чому k-Center "охочіше" бере outliers, а k-means++ — ні?
5. Як змінюється k-Center greedy у CoreSet (`labeled_idx` параметр)?

<details>
<summary>Відповіді</summary>
1. k-means: `J = Σ_i Σ_{x ∈ C_i} ‖x - μ_i‖²` — сума квадратів відстаней до центроїдів (середнє). k-Center: `J = max_x min_c ‖x - c‖` — максимальний радіус покриття (min-max). Різниця: середнє vs максимум — k-means оптимізує "compactness", k-Center — "найгірший випадок".
2. k-means++: **𝒪(log k)-approximation в очікуванні** (Arthur & Vassilvitskii, 2007: `E[J] ≤ 8(ln k + 2) · J_OPT`). k-Center greedy: **2-approximation** детерміністично (Gonzalez, 1985).
3. ```
   1. c_1 ← uniform random з X
   2. For i = 2..k:
   3.   D(x) ← min_c ‖x - c‖ for each x
   4.   sample x with P ∝ D(x)²
   5.   chosen ← chosen ∪ {x}
   6. Return chosen
   ```
4. Бо k-Center використовує `argmax min-distance` → outlier (далекий від усіх) ідеально максимізує цю величину → завжди буде обраний. k-means++ використовує **proportional** sampling — outlier має високу ймовірність, але не гарантований; ще працює загальна форма розподілу `D²`.
5. Замість випадкового першого центру передаємо весь labeled set `L` як "вже-обрані центри". На кожному кроці шукаємо `argmax min-distance` до **L ∪ нові_обрані** — тобто новий приклад максимально далекий від уже розмічених. Це усуває redundancy між AL-вибором і існуючим training set'ом.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке Lloyd's algorithm? | Класичний k-means: alternating assign (E) + update centroids (M) до збіжності. |
| k-means objective? | `J = Σ_i Σ_{x ∈ C_i} ‖x - μ_i‖²` — сума квадратів відстаней до центроїдів. |
| k-Center objective? | `J = max_x min_c ‖x - c‖` — мінімізувати максимальну відстань точки до її центру. |
| k-means++ approximation guarantee? | `E[J] ≤ 8(ln k + 2) · J_OPT` — `𝒪(log k)` в очікуванні. |
| k-Center greedy approximation guarantee? | **2-approximation** детерміністично (Gonzalez, 1985). |
| Як k-means++ обирає кожний наступний центр? | З ймовірністю `P(x) ∝ D(x)²`, де `D(x)` — мін. відстань до вже-обраних. |
| Як k-Center greedy обирає кожний наступний центр? | `argmax_x min_c ‖x - c‖` — детерміністично, найвіддаленіша точка. |
| Яка AL-стратегія використовує k-means++? | **BADGE** (Ash et al., 2020) — на gradient embeddings. |
| Яка AL-стратегія використовує k-Center? | **CoreSet** (Sener & Savarese, 2018) — на feature embeddings. |
| `k` у diversity-AL = ...? | `k = budget` (кількість прикладів на ітерацію), **не** `num_classes`. |
| Чому k-Center "схильний" до outliers? | Бо `argmax min-distance` завжди виокремить точку, найвіддаленішу від усіх — це й є outlier за визначенням. |

## 📖 Ключова література
- **Arthur, D. & Vassilvitskii, S. (2007)** "k-means++: The Advantages of Careful Seeding" — SODA. https://dl.acm.org/doi/10.5555/1283383.1283494 — оригінал k-means++ з доведенням `𝒪(log k)`-approximation.
- **Gonzalez, T. F. (1985)** "Clustering to Minimize the Maximum Intercluster Distance" — Theoretical Computer Science. (першоджерело k-Center 2-approximation)
- **Lloyd, S. P. (1982)** "Least Squares Quantization in PCM" — IEEE Trans. Info. Theory. (історичний оригінал Lloyd's algorithm; робота 1957 року, опублікована в 1982)
- **Sener, O. & Savarese, S. (2018)** "Active Learning for Convolutional Neural Networks: A Core-Set Approach" — ICLR. https://arxiv.org/abs/1708.00489 — CoreSet, де k-Center застосовується для AL.
- **Ash, J. T. et al. (2020)** "Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds" — ICLR. https://arxiv.org/abs/1906.03671 — BADGE, де k-means++ застосовується на градієнтних ембеддінгах.

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чому BADGE використовує k-means++, а CoreSet — k-Center? Який алгоритм кращий для diversity-AL?"
   **Як відповідати:** Це **різні визначення diversity**. (а) BADGE bias'ить градієнтні ембеддінги (uncertainty вже всередині `‖g_x‖`), тому стохастичний k-means++ балансує uncertainty + diversity, не "ловлячи" outliers. (б) CoreSet працює з чистими feature embeddings (SBERT), де outliers — реальні корисні приклади (рідкісні рецензії), тому k-Center детерміністично бере найвіддаленіші. (в) Жоден не "кращий" — це різні гіпотези про природу корисних прикладів; в експериментах часто конкурентні (Day 31 review).
2. **Питання комісії:** "Як ви обираєте `k` у diversity-AL — чи це гіперпараметр?"
   **Як відповідати:** `k = budget` на ітерацію (наприклад, 200), не `k = num_classes`. Це **не вільний гіперпараметр** — він фіксується AL-протоколом (Day 13). Більший budget → більший `k` → ширше покриття; менший → ризик нерепрезентативного вибору. Залежність від `k` у k-means++/k-Center аналізується через learning curves (Day 32, AULC) — це задокументовано в `databricks-final/04_active-learning-strategy.md`.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 03 (`03_sbert_sentence_embeddings.md`) — feature embeddings (384-d), на яких працюватиме CoreSet; День 07 (`07_f1_macro_class_imbalance.md`) — minority-клас і чому diversity важлива; День 09 (`09_calibration_uncertainty_quality.md`) — alternative до uncertainty-based AL.
- 🔜 **Розвивається у:** День 16 (`16_seed_selection.md`) — як diversity-методи використовуються для початкового seed; День 26 (`26_coreset_kcenter.md`) — повна теорія CoreSet; День 27 (`27_badge_concept.md`) — BADGE концепція; День 28 (`28_project_badge_deep.md`) — практичне впровадження BADGE.
- 🎓 **PhD-зв'язок:** k-means++ + gradient embeddings = BADGE. k-Center + SBERT embeddings = CoreSet. Це твої головні diversity-AL інструменти, і defence-комісія обов'язково спитає про відмінності. Знай псевдокод і approximation guarantees напам'ять.
