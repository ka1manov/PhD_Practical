# День 26: CoreSet (k-Center Greedy) — pure-diversity AL

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 25, BALD math):** запиши BALD-formula. Що буде, якщо T=1?
2. **З тижня тому (Day 22, QBC):** vote entropy формула. Чому K=5?
3. **З 3 тижнів тому (Day 11, k-Center math):** як працює k-Center greedy алгоритм? Яка approximation guarantee?

<details>
<summary>Відповіді</summary>
1. `BALD = H[E_θ p] - E_θ[H p]`. При T=1: `mean = p_1, H_mean = H[p_1]`, `E_H = H[p_1]`, BALD = 0 для всіх (degenerate).
2. `VE = -Σ (V_c/K) · log(V_c/K + eps)`. K=5: <3 дискретно, >10 marginal gain, лінійне зростання cost.
3. Жадібно: на кожному кроці беремо точку максимально віддалену від найближчої вже-обраної. Гарантує 2-approximation (radius ≤ 2× оптимального).
</details>

> 🎯 **TL;DR:** CoreSet — стратегія pure-diversity: **повністю ігнорує невпевненість моделі** і обирає **геометрично різноманітні** приклади у feature space. На кожному кроці беремо точку, що максимально віддалена від поточної labeled-set (farthest-first traversal). Це **єдина** стратегія, що не використовує `predict_proba` взагалі.

## ✨ Aha-moment
**CoreSet взагалі не використовує модель** — це pure geometric algorithm на ембедінгах. Тому він **спрацьовує і коли модель не калібрована**, і коли вона взагалі ще не натренована. Це робить CoreSet **єдиним методом**, надійним у cold-start (бюджет < 50). Але водночас його слабкість: коли модель уже добре навчена, CoreSet не "доглядає" складні приклади — обирає геометрично різноманітні, які можуть бути легкими для класифікації.

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти будуєш мережу пожежних депо у місті. Маєш 500 будинків (labeled set), хочеш додати ще 200 депо (batch). Питання: де ставити кожне нове депо?

**Розумна відповідь:** **якомога далі** від існуючих депо. Бо якщо нове депо поруч зі старим — двома депо покриваємо одну зону, нічого не виграли. А якщо далеко — покриваємо нову частину міста.

Це і є **k-Center greedy** алгоритм:
1. Знайди будинок, що **максимально далеко** від найближчого депо.
2. Постав там нове депо.
3. Перерахуй відстані: тепер для кожного будинку рахуй відстань до НАЙБЛИЖЧОГО з усіх депо (старих + нових).
4. Повтори b разів.

У AL: "депо" = labeled examples; "будинки" = unlabeled pool; "відстань" = евклідова відстань між sentence embeddings.

> 💡 **Аналогія:** "Як розставити радіовежі: кожна нова — якомога далі від існуючих, щоб покрити максимум території". Або "як кидати наклейки на карту — нова там, де ще нема наклейок".

## 📚 Розгортаємо тему

### Чому це важливо

CoreSet — **протилежність** uncertainty-методам. Якщо LC/Margin/Entropy запитують "де модель невпевнена?", CoreSet запитує "де ще не покрито?". Це принципово **інший інструмент**, корисний:

1. **Cold-start (бюджет < 50):** модель ще не навчена → uncertainty-сигнал шумний → CoreSet рятує, бо він **model-agnostic**.
2. **Noisy oracle або pseudo-labels (Day 14, 29):** uncertainty можуть бути зіпсовані шумом → CoreSet не залежить від міток взагалі.
3. **Дуже imbalanced датасети:** CoreSet **природньо** дотягується до minority-класу, бо точки далеко від labeled.
4. **Domain coverage задачі:** хочемо переконатися, що покрили всі subdomain — CoreSet гарантує "ні одна точка не далеко від labeled".

### Як це працює (intuition)

Метрика **k-center radius**:

```
δ(S) = max_{x ∈ U} min_{s ∈ S} ||φ(x) - φ(s)||_2
```

Це "найбільша відстань від будь-якої точки в U до найближчої точки в S". Чим менше δ, тим краще покриття.

Sener & Savarese (2018) **довели**: для β-Lipschitz loss function:

```
Loss(θ, U) ≤ Loss(θ, S) + 2β · δ(S)
```

Тобто **upper bound на test loss** залежить від training loss + k-center radius. Мінімізуючи δ → мінімізуємо upper bound. Це **єдина AL-стратегія з формальною гарантією generalization**.

### Як це працює (formal)

k-Center exactly is NP-hard. Greedy approximation:

```
Вхід: labeled L, unlabeled U, batch b

Initialize: dist[u] = min_{l ∈ L} ||φ(u) - φ(l)||_2 для всіх u ∈ U
selected = []

For i = 1..b:
    pick = argmax_{u ∈ U \ selected} dist[u]
    selected.add(pick)
    For u ∈ U:
        dist[u] = min(dist[u], ||φ(u) - φ(pick)||_2)

Return selected
```

**Гарантія:** greedy дає **2-approximation** — radius ≤ 2× оптимального (Gonzalez 1985).

### Ефективне обчислення відстаней

Наїво: `||u - l||² = ||u||² + ||l||² - 2·⟨u, l⟩` — `O(|U|·|L|·D)` через `numpy.dot` без матеріалізації `(|U|, |L|, D)` тензора.

У `weak-al/coreset.py:17-30`:

```python
def _pairwise_l2(A, B):
    sq_A = (A**2).sum(axis=1, keepdims=True)  # (M, 1)
    sq_B = (B**2).sum(axis=1, keepdims=True)  # (N, 1)
    dot = A @ B.T                              # (M, N)
    dist2 = sq_A + sq_B.T - 2 * dot
    np.clip(dist2, 0, None, out=dist2)        # numerical safety
    return np.sqrt(dist2)
```

`np.clip` — захист: при float rounding `dist2` може стати трошки <0; беремо max(0, dist2) перед `sqrt`.

### Pool subsampling

На повному unlabeled pool (~100K AGNews) k-center greedy може бути повільним при великому batch_size. Рішення (Sener & Savarese 2018):

```python
if len(unlabeled) > max_pool_size:  # 10_000
    sub = rng.choice(len(unlabeled), size=max_pool_size, replace=False)
    sub_idx = unlabeled[sub]
```

На кожній ітерації беремо 10K випадкових з unlabeled і запускаємо greedy на них. Trade-off: швидко, але "глобальна оптимальність" втрачається (~8% AGNews при `max_pool_size=10K`).

### Сильні сторони CoreSet

- **Model-agnostic:** не потребує `predict_proba`. Спрацьовує під час cold-start.
- **Calibration-independent:** не залежить від ECE.
- **Стійкий до noisy labels:** оскільки не дивиться на pseudo-labels, не страждає від їх помилок (важливо у Weakly Supervised + AL combinations).
- **Доведена generalization bound** (Sener & Savarese): єдиний метод з формальною гарантією.
- **Детермінований** (за фіксованого random seed для subsampling).
- **Дешевий за training:** не вимагає gradient computation як BADGE.

### Слабкості CoreSet

- **Ігнорує model state:** якщо модель вже chiefly навчилася на одній області, але слабо на іншій — CoreSet не помітить, обирає геометрично-equally.
- **Feature space ≠ label space:** дві точки можуть бути близькими у `φ` але мати різні класи (boundary cases). CoreSet ігнорує цю інформацію.
- **Curse of dimensionality:** у high-dim спаsesах L2-відстані концентруються (всі точки приблизно рівновіддалені) → CoreSet втрачає дискримінативність. На SBERT-384 ще ok; на BERT-768 — проблематично без PCA.
- **Може обирати outliers:** найвіддаленіша точка часто є outlier-ом, не "інформативно різноманітним". Лікується через filtering (видалити топ-5% outliers) або через combined approach (BADGE).
- **На наших данных:** `weak-al/` AGNews CoreSet AULC=0.776 < Random=0.796 — програє через "точки далеко = легкі для класифікації" failure mode.

### Coupling з BADGE
BADGE = CoreSet у gradient space + uncertainty weighting. Тобто:

- CoreSet: diversity у `φ(x)` (penultimate features). Pure geometric.
- BADGE: diversity у `g(x) = (p - e_y_hat) ⊗ φ(x)` — gradient embeddings. Це `φ(x) × uncertainty`.

BADGE = "CoreSet+uncertainty". У літературі (Ash et al. 2020) BADGE домінує над CoreSet, але CoreSet залишається корисним для cold-start.

### Типові пастки
- **Запуск CoreSet з distance=cosine замість L2.** На SBERT-embeddings cosine часто має сенс, але теорема Sener-Savarese формальна для L2. Тримаємо L2.
- **Малий `max_pool_size` (наприклад, 1000).** Втрата покриття: 1K/100K = 1% — глобальна оптимальність руйнується. Стандарт ≥10K.
- **CoreSet на uncalibrated `φ`-spaceі.** Якщо embeddings погано scaled (наприклад, після `nn.Linear` без `nn.LayerNorm`), деякі вимірювання домінують. На SBERT нормалізовано через `normalize_embeddings=True`.
- **Думати, що CoreSet виграє на uncertainty задачах.** CoreSet — пайс-coverage, не uncertainty. У вибірці типових AL benchmarks програє BADGE/Margin.

## 🔑 Ключові факти
- 📌 **CoreSet objective:** `min_S max_{x} min_{s} ||φ(x) - φ(s)||_2` — мінімізувати найгірше покриття.
- 📌 **k-Center greedy:** жадібний farthest-first traversal; 2-approximation (Gonzalez 1985).
- 📌 **Не потребує model.** Працює навіть на свіжому, ненавченому MLP.
- 📌 **Sener & Savarese (ICLR 2018):** generalization bound `Loss(θ, U) ≤ Loss(θ, S) + 2β · δ(S)`.
- 📌 **Великий cold-start:** працює коли uncertainty шумна (бюджет < 50, поганий model).
- 📌 **Слабкий high-data regime:** коли модель уже добре, CoreSet обирає легкі для класифікації приклади.
- 📌 **Pool subsampling:** `max_pool_size=10K` для практичної швидкості.
- 📌 **На `weak-al/` AGNews:** AULC = 0.776 < Random = 0.796 — програє через "точки-outliers легкі для класифікації".
- 📌 **Складність:** `O(P · L · D)` initial + `O(b · P)` greedy, де P=`max_pool_size`.

## 💻 Покажи в коді

**Файл:** `weak-al/src/weak_al/al_strategies/coreset.py` (рядки 46-86):

```python
def query(self, X_pool, labeled_mask, model, **kwargs):
    labeled_idx   = np.where(labeled_mask)[0]
    unlabeled_idx = self._unlabeled_indices(labeled_mask)

    if len(unlabeled_idx) == 0:
        return np.array([], dtype=int)

    # --- Optional subsampling ---
    rng = np.random.default_rng(self.seed + int(labeled_mask.sum()))
    if len(unlabeled_idx) > self.max_pool_size:
        sub = rng.choice(len(unlabeled_idx), size=self.max_pool_size, replace=False)
        sub_idx = unlabeled_idx[sub]
    else:
        sub_idx = unlabeled_idx

    X_labeled = X_pool[labeled_idx]    # (L, D)
    X_sub     = X_pool[sub_idx]        # (S, D)

    # --- Initial min-distances: nearest labeled per sub-pool point ---
    min_dist = _pairwise_l2(X_sub, X_labeled).min(axis=1)  # (S,)

    selected_local = []
    k = min(self.batch_size, len(sub_idx))

    for _ in range(k):
        pick = int(np.argmax(min_dist))
        selected_local.append(pick)

        new_center = X_sub[pick]                     # (D,)
        new_dists  = np.sqrt(((X_sub - new_center)**2).sum(axis=1))
        min_dist   = np.minimum(min_dist, new_dists)
        min_dist[pick] = -np.inf                     # mark selected

    return sub_idx[np.array(selected_local, dtype=int)]
```

Структура: (1) subsampling, (2) initial L2-distances до labeled, (3) greedy loop з оновленням `min_dist`. **`min_dist[pick] = -np.inf`** — трюк, щоб не обрати ту саму точку двічі без зайвого `selected_set`.

**Зверни увагу:** аргумент `model` навіть не використовується у коді. CoreSet **повністю model-agnostic** — це його **сильна сторона** (cold-start) і **слабкість** (нічого не вчиться з training progress).

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** На 2D даних: `labeled = [(0, 0), (4, 0)]`, `unlabeled = [(1, 0), (2, 0), (3, 0), (2, 5), (5, 5)]`. Запусти greedy для `batch=2`. Які 2 точки оберуться?
2. **Завдання 2.** Доведи: якщо unlabeled містить exact-копії labeled (наприклад, `(0, 0) ∈ unlabeled`), CoreSet обирає її **останньою**. Поясни, чому.
3. **Завдання 3.** На `D=384` SBERT-embedding-просторі скільки операцій floating-point виконує `_pairwise_l2(A_M, B_N)` де M=10000, N=300?
4. **Завдання 4.** Експеримент thinking: якщо змінити L2 на cosine — як це вплине на CoreSet? Які приклади частіше обиратимуться?

<details>
<summary>Відповіді</summary>
1. Initial dist: `(1,0)→1, (2,0)→2, (3,0)→1, (2,5)→sqrt(2²+5²)=5.39, (5,5)→sqrt(5²+5²)=7.07` (від найближчого labeled `(0,0)` або `(4,0)`). Max = `(5,5)` → pick #1. Update dist після додавання `(5,5)`: `(2,5)→3, (5,5)→0`. Інші не міняються. Max нова = `(2,5)` з dist=3. Pick #2 = `(2,5)`. Result: `[(5,5), (2,5)]`.
2. Якщо `u = l` для деякого `l ∈ L`, тоді `dist[u] = ||u - l|| = 0` (мінімум). При `argmax dist` ця точка ніколи не обереться першою. Лише в кінці, коли всі решта точок мають dist=0 (повне покриття), вона потрапить у вибірку — як "будь-яка з нульовою dist".
3. `sq_A` + `sq_B`: 2·M·D = 7.68M ops. `A @ B.T`: M·N·D = 1.15B ops (dominates). `sqrt` + clip: O(MN) = 3M. Total ≈ 1.15B FLOPs — ~1 секунда на сучасному CPU/AMX.
4. Cosine ігнорує magnitude → точки-outliers з великою нормою (часто артефакти embedding) не "відштовхуються". Можна було б обирати точки з різних semantic-напрямків, але виключно cosine ламає теоретичну гарантію (L2-Lipschitz). Альтернатива — normalize embeddings (`||φ||=1`) → cosine ≡ L2 / 2.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному ML-юніору** (~3 хв):
- Що таке k-center radius і чому ми хочемо його мінімізувати.
- Чому жадібний алгоритм дає 2-approximation.
- Чому CoreSet не потребує model.
- Сильні і слабкі сторони CoreSet проти Margin.

Критерій успіху: малюєш k-center diagram на дошці (точки + кола), пишеш формулу `δ(S) = max min ||...||`, наводиш generalization bound Sener-Savarese, чітко формулюєш "CoreSet pure-coverage = слабкий при добре відкаліброваній моделі".

## ❓ Самоперевірка
1. Запиши k-center objective.
2. Чому CoreSet не потребує `predict_proba`?
3. **Намалюй по пам'яті** 2D приклад: labeled (2 точки), unlabeled (5 точок). Які точки CoreSet greedy обере для `batch=2`?
4. Чому CoreSet програє Random на AGNews? (2 причини мінімум)
5. У `weak-al/coreset.py:84` рядок `min_dist[pick] = -np.inf` — навіщо?

<details>
<summary>Відповіді</summary>
1. `min_{S ⊂ U, |S|=b} max_{x ∈ U} min_{s ∈ L ∪ S} ||φ(x) - φ(s)||_2` — мінімізувати максимальну "відстань непокриття".
2. Бо обирає точки на основі **геометричного покриття** у `φ`-space — не залежить від outputs моделі.
3. (Приклад залежить від твоїх точок.) Greedy: (а) найвіддаленіша від обох labeled; (б) перерахувати dist, найвіддаленіша від labeled + першо-обраної.
4. (1) CoreSet обирає outliers — далекі точки часто легкі для класифікації (типові приклади). (2) Pool subsampling до 10K втрачає глобальну картину. (3) MLP+SBERT уже добре навчений у high-data regime — uncertainty-методи виграють.
5. Щоб не обрати ту саму точку двічі. Замість підтримки `selected_set` для O(1) перевірки.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке CoreSet? | AL-стратегія pure-diversity: обирає точки максимально віддалені від labeled у feature space. |
| k-center objective? | `min_S max_x min_s ||φ(x) - φ(s)||_2` — мінімізувати найгірше покриття. |
| k-Center greedy algorithm? | Жадібний farthest-first traversal: argmax min-distance на кожному кроці. |
| Approximation guarantee greedy? | **2-approximation** детерміністично (Gonzalez 1985). |
| Generalization bound CoreSet? | `Loss(θ, U) ≤ Loss(θ, L) + 2β · δ(L)` (Sener & Savarese 2018). |
| Чи потрібен model для CoreSet? | **Ні** — model-agnostic; працює навіть на свіжому ненавченому. |
| Чи залежить CoreSet від калібровки? | **Ні** — не дивиться на ймовірності. |
| Pool subsampling розмір? | `max_pool_size=10_000` standard у `weak-al/coreset.py`. |
| Коли CoreSet виграє? | Cold-start (бюджет<50), noisy oracle, regression, continual learning. |
| Коли CoreSet програє? | Mid-budget (модель уже навчена), classification з чіткою boundary. |
| AULC CoreSet vs Random на AGNews у `weak-al/`? | CoreSet=0.776 < Random=0.796 — програє. |
| Файл реалізації? | `weak-al/src/weak_al/al_strategies/coreset.py`. |

## 📖 Ключова література
- **Sener, O. & Savarese, S. (2018)** "Active Learning for Convolutional Neural Networks: A Core-Set Approach" — ICLR. **Першоджерело** CoreSet AL.
- **Gonzalez, T. F. (1985)** "Clustering to minimize the maximum intercluster distance" — Theoretical Computer Science. Доведення 2-approximation для greedy k-center.
- **Geifman, Y. & El-Yaniv, R. (2017)** "Deep Active Learning over the Long Tail" — arXiv:1711.00941. Аналіз CoreSet на long-tail datasets.

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чому CoreSet програє BADGE? У літературі CoreSet іноді виграє."
   **Як відповідати:** BADGE домінує над CoreSet у більшості NLP/CV benchmarks (Ash et al. 2020) тому що поєднує coverage (як CoreSet) **з uncertainty** (через `(p - e_y_hat)` множник у gradient embedding). CoreSet pure-coverage — пропускає інформацію про modelstate. У нашому експерименті AGNews CoreSet=0.776, BADGE=0.790 — стабільна 1.4pp перевага BADGE. Однак: CoreSet **виграє** у конкретних сценаріях: (а) cold-start (бюджет <50), (б) noisy oracle (Day 14), (в) regression tasks, (г) continual learning (exemplar selection). Ці scenarios важать у нашому Discussion: "CoreSet — не loser, а tool-with-specific-niche".

2. **Питання комісії:** "Коли CoreSet виграє Margin/BADGE?"
   **Як відповідати:** Конкретні умови: (1) бюджет <50: uncertainty-сигнал шумний → CoreSet рятує coverage; (2) noisy oracle / weakly supervised: pseudo-labels неправильні → CoreSet ігнорує їх повністю; (3) high aleatoric noise data (medical imaging, financial anomaly): uncertainty концентрується на noisy points → CoreSet уникає цього; (4) continual learning exemplar selection: треба зберегти різноманітний buffer без relabeling; (5) regression: uncertainty interval не дискретний → coverage більш natural. У PhD-paper'і ці five conditions — окремий subsection "When does CoreSet dominate?".

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 11 (`11_math_kmeans_kcenter.md`) — k-Center математика і approximation guarantee; День 16 (`16_seed_selection.md`) — diversity seed через k-means; День 03 (`03_sbert_sentence_embeddings.md`) — `φ(x)` SBERT-embeddings як вхід; День 24 (`24_bald_concept.md`) — orthogonal approach (epistemic uncertainty vs diversity).
- 🔜 **Розвивається у:** День 27 (`27_badge_concept.md`) — BADGE як hybrid uncertainty+diversity на gradient embeddings; День 28 (`28_project_badge_deep.md`) — практичне порівняння BADGE vs CoreSet; День 29 (`29_al_pitfalls_failure_modes.md`) — CoreSet у noisy oracle scenarios; День 30 (`30_al_vs_ssl.md`) — CoreSet vs SSL pseudo-labeling для domain coverage.
- 🎓 **PhD-зв'язок:** CoreSet — обов'язковий baseline у Strategies-таблиці. **Defense-value:** "у нас є метод з формальною generalization guarantee" (єдиний з 5 стратегій). Емпіричний програш на AGNews — це не failure, а правильно interpreted "CoreSet has narrow but useful niche". У Limitations-секції: "CoreSet програє у high-budget classification, але домінує у cold-start і noisy-oracle scenarios — це trade-off, який ми documenting".
