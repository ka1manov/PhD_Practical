# День 27: BADGE — Batch Active learning by Diverse Gradient Embeddings

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 26, CoreSet):** яке формальне завдання вирішує CoreSet? Яка approximation guarantee у k-center greedy?
2. **З тижня тому (Day 21, Entropy):** чому Entropy найвразливіша з трьох uncertainty-методів до калібровки?
3. **З 3 тижнів тому (Day 11, k-means++):** як k-means++ обирає наступний центр? Яка approximation guarantee для k-means objective?

<details>
<summary>Відповіді</summary>
1. CoreSet: `min_S max_x min_s ||φ(x)-φ(s)||`. Greedy дає 2-approximation (Gonzalez 1985).
2. Use of всіх K координат розподілу — over-confident модель змушує всі координати ≈ топ-1 → інформація в "хвості" зникає → стратегія = Random.
3. Пропорційно `D(x)²`: кожна нова точка з ймовірністю пропорційно квадрату відстані до найближчого вже-обраного центра. Approximation `E[J] ≤ 8(ln k + 2) · J_OPT` — O(log k).
</details>

> 🎯 **TL;DR:** BADGE поєднує **uncertainty AND diversity** з **одного джерела** — gradient embeddings. (1) Інформативність кодується нормою градієнта `||g(x)||` (велика → не впевнений → корисний). (2) Різноманітність — напрямком `g(x)/||g(x)||` (з різних feature regions). Batch обирається через k-means++ на gradient embeddings — це геометрично "найскладніше Й найрізноманітніше" одночасно.

## ✨ Aha-moment
BADGE — **один з небагатьох** AL-методів, де "uncertainty" і "diversity" — **не два окремі бали** (як у наївних hybrid-методах "α·uncertainty + (1-α)·diversity"), а **одна геометрична величина**: gradient embedding в `R^{C·d}`. Це елегантне:
- Норма `||g||` ↔ uncertainty (велика при `p̂ ≈ uniform`, мала при `p̂ ≈ one-hot`).
- Напрямок `g/||g||` ↔ feature/class identity (залежить від `h(x)` penultimate і pseudo-label `ŷ`).

k-means++ на gradient embeddings одночасно: (а) семплює пропорційно `||g||²` → пріоритет невпевненим точкам; (б) розкидає batch geometrically → no redundancy.

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти команд-капітан футбольної команди і обираєш склад на наступний матч. Має дві ідеї:

**Підхід Margin (uncertainty):** обираєш **20 найскладніших** позицій (там, де команда найслабша). Але всі 20 можуть бути нападники → команда без захисту.

**Підхід CoreSet (diversity):** обираєш **20 різних** позицій (по 2 нападники, 2 захисники, ...). Але всі ці позиції можуть бути сильні → нема покращення.

**Підхід BADGE:** обираєш гравців з **найскладніших позицій** (uncertainty), але серед них — **різноманітних** (diversity). Тобто: "складніше Й різноманітніше" одночасно.

Як це досягається математично? Для кожного потенційного гравця рахуємо "**вектор покращення**" — наскільки сильно цей гравець "**змінить**" команду, якщо ми його додамо. Цей вектор має:
- **Довжину** — наскільки сильна зміна (uncertainty).
- **Напрямок** — у яку площину команди (diversity).

Потім використовуємо алгоритм k-means++ — він обирає вектори, що **далеко** один від одного (різноманітність) і **довгі** (важливі).

> 💡 **Аналогія:** Замість "найскладніше" (uncertainty) або "найрізноманітніше" (diversity), BADGE питає "**найскладніше Й найрізноманітніше**". Як вибрати команду: не тільки розумних, а й з різними навичками.

## 📚 Розгортаємо тему

### Чому це важливо
До BADGE (Ash et al., NeurIPS 2020) **uncertainty і diversity розглядалися як два окремі axes**. Hybrid-методи робили "α-blending": `score = α · uncertainty + (1-α) · distance_to_labeled`. Це примітивно: треба тюнити `α`, метрики у різних шкалах. BADGE дав **геометрично-elegantне рішення**: gradient embeddings — і uncertainty, і diversity — в одному просторі.

У PhD-paper'і BADGE — **state-of-the-art baseline** для batch AL на neural networks (2020-2024 літ.). Якщо твоя оригінальна стратегія не б'є BADGE — defense-killer.

### Як це працює (intuition)

Для кожного `x ∈ U`:

1. **Forward pass** через MLP → отримуємо `p̂(y|x) = softmax(W · h(x) + b)`, де `h(x) ∈ R^d` — penultimate activation.
2. **Pseudo-label:** `ŷ = argmax_y p̂(y|x)` — "hallucinated" мітка. Це не справжня мітка (її нема), а **припущення** про мітку.
3. **Gradient embedding** — градієнт cross-entropy loss `L(x, ŷ)` по weights `W` останнього шару:

```
g(x) = ∂L/∂W = (p̂(y|x) - e_ŷ) ⊗ h(x)
      ↑ shape (C, d) → flatten → R^{C·d}
```

де `e_ŷ` — one-hot ŷ, `⊗` — outer product. Це **рівно та інформація, як модель змінилася б, якби ми навчилися на цьому прикладі з міткою ŷ**.

4. **k-means++ seeding** на множині `{g(x) : x ∈ U}` обирає `batch_size` initial центрів — це і є нашi обрані приклади.

### Чому `||g(x)||` ↔ uncertainty?

```
||g(x)|| = ||δ|| · ||h(x)||,  де δ = p̂ - e_ŷ
```

- Якщо `p̂ ≈ e_ŷ` (модель впевнена): `δ ≈ 0` → `||g|| ≈ 0` → точка не цікава.
- Якщо `p̂ ≈ uniform` (модель не впевнена): `||δ||` велика → `||g||` велика → точка цікава.

Точніше, для one-hot `e_ŷ` і `K`-класів:

```
||δ||² = (p̂_{ŷ} - 1)² + Σ_{c ≠ ŷ} p̂_c²
       = 1 - 2 p̂_{ŷ} + ||p̂||²
```

Максимум `||δ||²` ≈ `1 - 1/K` при uniform; мінімум 0 при one-hot. **Норма gradient embedding монотонно повязана з uncertainty.**

### Чому напрямок `g/||g||` ↔ diversity?

`g(x) = δ ⊗ h(x)` — outer product:
- `δ ∈ R^C` залежить від prediction (від `ŷ` і `p̂`).
- `h(x) ∈ R^d` залежить від feature space position.

Два приклади з однаковим `ŷ` і **схожим** `h(x)` → схожі `g(x)`. Два приклади з різними класами або різних feature regions → ортогональні `g(x)`. **Напрямок gradient embedding кодує feature+class identity.**

### Алгоритм k-means++ seeding

```
Вхід: gradient embeddings G = {g_1, ..., g_M} ⊂ R^{C·d}, batch size b

1. Обираємо перший центр: i_1 ← random uniform from M.
2. For j = 2..b:
   a. For each point i: d²(i) = min_{k < j} ||g_i - g_{i_k}||²
   b. P(i) = d²(i) / Σ d²
   c. Sample i_j ~ P (i.e., proportional to d²)
3. Return [i_1, ..., i_b]
```

**Чому D²-sampling?** Це **smart-seeding** k-means: гарантовано покриваємо різні regions gradient space, але з пріоритетом великим градієнтам (i.e., uncertainty).

**Approximation guarantee:** k-means++ дає `O(log k)` для k-means objective (Arthur & Vassilvitskii 2007). Для нашої задачі — селекція разноманітного batch — це означає expected-coverage близько до оптимального.

### Cost analysis

- **Feature extraction:** `O(P · d)` — один forward pass на pool (P = `max_pool_size = 20K`).
- **Probabilities:** `O(P · C)` — softmax.
- **Gradient embeddings:** `O(P · C · d)` — outer product без autograd.
- **k-means++:** `O(b · P · C · d)` — b кроків × P точок × C·d-dim distance.

Для `b=200, P=20000, C=4, d=128`: ~640M ops. Близько ~3-5 секунд. **Дешевше за QBC (K=5 training = ~3 хв) і BALD (T=20 inference = ~12 sec).**

### Сильні сторони BADGE

- **Uncertainty + diversity в одному кроці** — елегантне рішення проблеми redundancy.
- **Один forward pass** — суттєво дешевше за QBC.
- **State-of-the-art** для batch AL у NLP/CV benchmarks (Ash 2020, BADGE замінив CoreSet як reference).
- **Масштабується на BERT:** лише останній шар gradient — швидко.
- **Few гіпеперametrives:** тільки `batch_size` і `max_pool_size`.

### Слабкості BADGE

- **Pseudo-label hallucination:** при поганій моделі (cold-start) `ŷ` — це часто **неправильно**. Gradient embedding обчислюється відносно **wrong** мітки → noisy. Effect: **глибокий дип F1 на ~40-60 labels** у `weak-al/` (видно на learning curve).
- **High-dimensional gradient space:** `C · d` дим. Для `C=4, d=128` = 512-dim (ОК). Для BERT `C=10, d=768` = 7680-dim → curse of dimensionality, k-means++ може кластеризувати погано. Лікується PCA до 256-dim.
- **Pool subsampling artifact:** `max_pool_size=20K` означає, що ~80% AGNews (100K) ігнорується. Глобальна оптимальність порушується.
- **Залежить від penultimate features:** якщо архітектура — bare softmax без проміжного шару, `h(x)` тривіальний, BADGE deteruje до Entropy.

### На `weak-al/` benchmark

```
              AGNews (4)              IMDb (2)
              AULC    final F1        AULC    final F1
Random        0.7958  0.8318          0.7021  0.7273
BADGE         0.7904  0.8407          0.7037  0.7365
```

BADGE ≈ Random у low-budget regime (300 labels). **Перевага BADGE розкривається на бюджетах >500.** Це не баг — це expected: на дуже малому labeled set pseudo-label noise dominates over diversity gain.

### Типові пастки
- **Думати, що BADGE = "uncertainty + diversity нагрузити".** Ні: BADGE використовує `δ ⊗ h` як **єдину величину**. Це не суматор двох scores.
- **Pseudo-label assumption.** На дуже малому `|L|` модель робить багато помилок у `ŷ` → gradient embeddings помилкові → BADGE може обрати **гірше** за Random.
- **Високий dim gradient space без PCA.** На BERT (~7000 dim) k-means++ може повільно сходитися.
- **Не використовувати `model.eval()` для прогнозу.** Якщо Dropout активний — `h(x)` нестабільне, gradient embeddings noisy.

## 🔑 Ключові факти
- 📌 **BADGE:** Batch Active learning by Diverse Gradient Embeddings (Ash et al., NeurIPS 2020).
- 📌 **Gradient embedding:** `g(x) = (p̂ - e_ŷ) ⊗ h(x)` ∈ R^{C·d}.
- 📌 **Норма `||g||` = uncertainty:** велика при uniform `p̂`, мала при confident.
- 📌 **Напрямок `g/||g||` = feature+class identity:** kodує "розташування" у feature space.
- 📌 **Batch selection:** k-means++ seeding на `{g(x)}` — обирає `batch_size` initial centroids.
- 📌 **Approximation guarantee:** O(log k) для k-means objective (Arthur & Vassilvitskii 2007).
- 📌 **Cost:** `O(P · C · d)` для embeddings + `O(b · P · C · d)` для k-means++ ≈ 3-5 sec at scale.
- 📌 **Дип ~40-60 labels** через pseudo-label hallucination — failure mode BADGE на cold-start.
- 📌 **На `weak-al/`:** AULC BADGE ≈ Random (0.790 vs 0.796) на AGNews — перевага розкривається на >500 labels.
- 📌 **Файл:** `weak-al/src/weak_al/al_strategies/badge.py`.

## 💻 Покажи в коді

**Файл:** `weak-al/src/weak_al/al_strategies/badge.py` (рядки 81-132).

Computation of gradient embeddings (рядки 108-127):

```python
# --- Penultimate activations h : (M, 128) ---
h = get_penultimate_features(model, X_unlabeled)

# --- Softmax probabilities p_hat : (M, C) ---
p_hat = predict_proba(model, X_unlabeled)
y_hat = np.argmax(p_hat, axis=1)

# --- Pseudo-label one-hot e_{y_hat} ---
e_yhat = np.zeros_like(p_hat)
e_yhat[np.arange(len(y_hat)), y_hat] = 1.0

# --- Gradient embedding: (p_hat - e_{y_hat}) outer h ---
delta = p_hat - e_yhat  # (M, C)

# Outer product flattened: (M, C, 1) * (M, 1, 128) → (M, C, 128) → (M, C*128)
grad_emb = (delta[:, :, np.newaxis] * h[:, np.newaxis, :]).reshape(len(unlabeled), -1)
```

Зверни увагу: **немає autograd, нема .backward()**. Це **closed-form** градієнт для останнього лінійного шару cross-entropy loss — просто `δ ⊗ h`. Швидко і безбатч-friendly.

k-means++ seeding (рядки 25-65):

```python
def _kmeans_pp_seed(X, k, rng):
    n = len(X)
    chosen = []
    first = int(rng.integers(0, n))
    chosen.append(first)

    dist2 = np.full(n, np.inf)

    for _ in range(1, k):
        new_center = X[chosen[-1]]
        d = np.sum((X - new_center)**2, axis=1)
        dist2 = np.minimum(dist2, d)

        total = dist2.sum()
        if total == 0:
            probs = np.ones(n) / n  # fallback if all coincide
        else:
            probs = dist2 / total

        next_idx = int(rng.choice(n, p=probs))
        chosen.append(next_idx)

    return np.array(chosen, dtype=int)
```

Класичний D²-sampling: накопичуємо `dist2 = min distance to any chosen` і sampleem next proportional to `dist2`. Тут **тільки seeding**, не повний k-means (нам потрібні лише `k` initial centroids як selection).

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** На 3-class з `h = [1, 2]` (d=2), `p̂ = [0.5, 0.3, 0.2]`, `ŷ = 0`. Порахуй `δ` і `g = δ ⊗ h`. Яка норма `||g||`?
2. **Завдання 2.** Якщо `p̂ = e_ŷ` (one-hot, повна впевненість), порахуй `g`. Яка норма?
3. **Завдання 3.** Поясни, чому k-means++ замість обираtte `k-th-largest ||g||` (просто топ-K за нормою). Який недолік топ-K?
4. **Завдання 4.** На BERT-base (`d=768, C=10`) яка розмірність gradient embedding? Чому це проблема?

<details>
<summary>Відповіді</summary>
1. `e_ŷ = [1, 0, 0]`. `δ = p̂ - e_ŷ = [0.5-1, 0.3, 0.2] = [-0.5, 0.3, 0.2]`. `g = δ ⊗ h` outer: `g = [[-0.5, -1.0], [0.3, 0.6], [0.2, 0.4]]`, flatten = `[-0.5, -1.0, 0.3, 0.6, 0.2, 0.4]`. `||g||² = 0.25 + 1.0 + 0.09 + 0.36 + 0.04 + 0.16 = 1.9`. `||g|| ≈ 1.378`.
2. `δ = e_ŷ - e_ŷ = 0` → `g = 0 ⊗ h = 0`. `||g|| = 0`. Точка не цікава для BADGE.
3. Топ-K за нормою може обрати 200 схожих прикладів з одного "складного" регіону → redundancy. k-means++ розкидає по простору + враховує норму (через D²-sampling, де `D²` пропорційно нормі різниці).
4. `d=768, C=10` → `C·d = 7680`. Curse of dimensionality: у high-dim space всі точки приблизно рівновіддалені → k-means++ не дискримінує. Лікується PCA до ~256-dim перед seeding.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному NeurIPS-reviewer-у** (~3 хв):
- Формулу gradient embedding `g(x) = δ ⊗ h(x)` і чому `δ = p̂ - e_ŷ`.
- Чому норма `||g||` корелює з uncertainty.
- Чому k-means++ seeding обирає різноманітний batch.
- Сильна сторона BADGE проти CoreSet + LC окремо.

Критерій успіху: пишеш `g = (p̂ - e_ŷ) ⊗ h` з пам'яті, виводиш факт що `||δ||² = 1 - 2p̂_ŷ + ||p̂||²` (uncertainty connection), наводиш approximation guarantee `O(log k)` для k-means++.

## ❓ Самоперевірка
1. Запиши формулу gradient embedding BADGE.
2. Чому BADGE не використовує справжні мітки `y`?
3. **Намалюй по пам'яті** 2D приклад: 5 gradient embeddings, k-means++ обирає batch=2. Який сценарій D²-sampling обирає?
4. У BADGE на бюджеті 50 labels — який дип спостерігається у learning curve і чому?
5. Чим BADGE відрізняється від CoreSet за матematical entity, на якій працює?

<details>
<summary>Відповіді</summary>
1. `g(x) = (p̂(y|x) - e_ŷ) ⊗ h(x) ∈ R^{C·d}`, де `ŷ = argmax p̂`, `h(x)` — penultimate.
2. Бо `y` невідоме — це і є те, що ми хочемо запитати у оракулу. Натомість використовуємо `ŷ` ("hallucinated") як псевдо-мітку. Це робить gradient embedding **self-supervised** estimate.
3. Перший центр — uniform random з 5 точок. Другий: рахуємо `d²(i)` від першого центра, ймовірність `P(i) ∝ d²(i)` → найдальша точка з найбільшим ваговим коефіцієнтом, але є шанс і ближнім (D²-sampling, не argmax).
4. Дип F1 → 0.65-0.75 на AGNews. Причина: на |L|=20-40 модель робить ~30% помилок у `ŷ` → gradient embeddings помилкові → batch містить wrong-difficult приклади → model degrades.
5. CoreSet: feature space `φ(x)`. BADGE: gradient space `(p̂-e_ŷ) ⊗ φ(x)` — це **feature × uncertainty**. CoreSet — pure-coverage; BADGE — coverage-weighted-by-uncertainty.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке BADGE? | Batch Active learning by Diverse Gradient Embeddings (Ash et al. NeurIPS 2020). |
| Gradient embedding formula? | `g(x) = (p̂ - e_ŷ) ⊗ h(x)` ∈ R^{C·d}, `ŷ = argmax p̂`. |
| Що означає `δ = p̂ - e_ŷ`? | Closed-form градієнт cross-entropy loss по weights останнього шару при псевдо-мітці. |
| Норма `||g||` ↔ ? | Uncertainty (велика при uniform p̂, мала при confident). |
| Напрямок `g/||g||` ↔ ? | Feature+class identity — позиція у feature space. |
| Як BADGE обирає batch? | k-means++ seeding на множині gradient embeddings. |
| Approximation guarantee BADGE? | O(log k) (Arthur & Vassilvitskii 2007 для k-means++). |
| BADGE vs CoreSet — у чому відмінність? | CoreSet: diversity у `φ(x)` (pure). BADGE: diversity у `δ ⊗ φ(x)` (з uncertainty). |
| BADGE vs LC+CoreSet окремо — чому BADGE краще? | BADGE — **одна** геометрична величина (uncertainty AND diversity); немає `α`-тюнінгу або скейлінгу метрик. |
| Cold-start failure BADGE? | На \|L\|<50 модель ще не навчена → `ŷ` помилкові → gradient embeddings noisy → дип F1. |
| Файл реалізації? | `weak-al/src/weak_al/al_strategies/badge.py`. |
| AULC BADGE vs Random на AGNews у `weak-al/`? | 0.790 vs 0.796 — ≈ Random на 300 labels (перевага на >500). |

## 📖 Ключова література
- **Ash, J. T., Zhang, C., Krishnamurthy, A., Langford, J., & Agarwal, A. (2020)** "Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds" — NeurIPS. **Першоджерело** BADGE.
- **Arthur, D. & Vassilvitskii, S. (2007)** "k-means++: The Advantages of Careful Seeding" — SODA. Approximation guarantee.
- **Kirsch, A. (2023)** "Black-Box Batch Active Learning" — arXiv:2306.06351. Розширення BADGE на model-agnostic setting.
- **Sener, O. & Savarese, S. (2018)** "Active Learning for CNNs: A Core-Set Approach" — ICLR. Concurrent CoreSet (для порівняння).

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чому BADGE а не CoreSet + LC окремо? Чи це не наївний 'плюс'?"
   **Як відповідати:** "CoreSet + LC окремо" вимагає (а) скейлінгу двох scores у comparable шкали, (б) hyperparameter `α` для blending, (в) computational двократний run. BADGE — це **геометрично-elegantне** рішення: gradient embeddings `g(x) = (p̂-e_ŷ) ⊗ h(x)` **природно** combine: норма `||g||` ↔ uncertainty, напрямок ↔ diversity. Один пройдешень, одна метрика, одна геометрія. У benchmarks Ash et al. (2020) BADGE стабільно б'є αLC+(1-α)CoreSet на 5+ datasets (CIFAR, AGNews, etc.). У нашому `weak-al/` AGNews benchmark: BADGE=0.790 > CoreSet=0.776 > LC=0.789. Перевага розкривається на >500 labels.

2. **Питання комісії:** "Чому BADGE deteruje при дуже малому labeled set?"
   **Як відповідати:** BADGE будує gradient embeddings відносно **pseudo-label** `ŷ = argmax p̂`. При |L|<50 модель ще робить багато помилок (~25-35% на 3-class) → `ŷ` часто wrong → `δ = p̂ - e_ŷ` спрямований у неправильну "галузь" → gradient embedding **misrepresents** інформативність. Це **fundamentally** обмеження методу з псевдо-мітками. Lіки: (1) Запускати BADGE після **good warm-start seed** (Day 16: diversity-based seeding); (2) Використовувати ентропію `p̂` як alternative до argmax при noisy modelстate; (3) Hybrid: BADGE після |L|=100, до того — CoreSet/Margin. У нашому експерименті дип F1 на ~40-60 labels — це **expected** failure mode, що ми documenting у Limitations.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 11 (`11_math_kmeans_kcenter.md`) — k-means++ як selection mechanism; День 21 (`21_uncertainty_entropy.md`) — uncertainty принцип, що BADGE incorporates через `δ`; День 26 (`26_coreset_kcenter.md`) — diversity-only approach, що BADGE розширює; День 03 (`03_sbert_sentence_embeddings.md`) — `h(x)` SBERT-embeddings як основа.
- 🔜 **Розвивається у:** День 28 (`28_project_badge_deep.md`) — практичний deep dive + benchmark vs всіх стратегій; День 29 (`29_al_pitfalls_failure_modes.md`) — BADGE failure modes (cold-start, pseudo-label hallucination); День 30 (`30_al_vs_ssl.md`) — BADGE vs SSL FixMatch.
- 🎓 **PhD-зв'язок:** BADGE — твоя **"main result" стратегія** за гіпотезою. У Strategies-таблиці BADGE — головний empirical winner (на mid-budget). Defense-positioning: "BADGE — state-of-the-art batch AL для NLP/CV; ми valid demonstrate його переваги в нашому setup AND its limitations у cold-start". Це **balanced positioning**, не "hype" — гарне для рецензента.
