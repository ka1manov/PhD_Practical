# День 16: Seed selection — Random vs Diversity (k-means)

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (День 15, baselines):** Які 3 категорії strong baselines (поза Random) обов'язкові у PhD-paper'і, і чому "якщо AL не б'є SBERT+LogReg — нема внеску"?
2. **З тижня тому (День 11, k-means):** Чим k-means++ відрізняється від k-Center greedy, і яка з цих процедур придатна для diversity-seed selection?
3. **З 3 тижнів тому (День 13, AL loop):** Який крок 0 у Pool-Based AL loop, і чому без нього loop не запуститься?

<details>
<summary>Відповіді</summary>
1. (1) SBERT+LogReg / SBERT+MLP; (2) off-the-shelf pre-trained sentiment (DistilBERT-SST2, RoBERTa-twitter); (3) zero-shot LLM. Якщо AL не побив SBERT+LogReg на тих самих лейблах — AL без виграшу над no-AL pipeline = немає наукової новизни → PhD-claim не обґрунтований.
2. k-means++ — стохастичний smart-seeding пропорційно до квадрата відстані; k-Center greedy — детерміністичний "максимально віддалена точка на кожному кроці". **Обидві придатні** для diversity-seed, але k-Center дає чіткіший min-max guarantee.
3. Крок 0 — ініціалізація `labeled_mask` через початкові 500 (або `initial_seed`) прикладів. Без них модель неможливо тренувати на першому кроці — `train_mlp(X[empty], y[empty])` зламається.
</details>

> 🎯 **TL;DR:** Перші 500 лейблів (seed) задають траєкторію всього AL loop. **Random seed** — простий, дешевий, але може дати homogeneous coverage (всі похожі рецензії). **Diversity seed** через k-means на SBERT-ембедінгах — k=500 кластерів, з кожного беремо ближчий до центру приклад → рівномірне покриття семантичного простору. У літературі diversity-seed дає **+2-5% F1 на ранніх ітераціях** vs random.

## ✨ Aha-moment
**Поганий seed нерівноцінний поганому батчу.** Якщо ти випадково вибрав на 5-й ітерації unfortunate батч — наступна ітерація це компенсує (AL self-correcting). Але якщо твій **початковий seed** на 500 прикладів — переважно positive рецензії й майже без minority neutral, то перша модель **не побачила достатньо neutral** → uncertainty на neutral штучно висока → AL вибирає тільки neutral → ще більший imbalance. **Поганий seed — це single point of failure, від якого AL уже не оговтається в межах budget'у.**

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти прокинувся на безлюдному острові з картою, але немає компаса. Тобі дано **500 кроків** на дослідження, перш ніж рухатись далі.

- **Random seed:** ходиш у випадкових напрямках. Можливо, всі 500 кроків опинились у одному лісі — ти не знаєш про пляж і гори.
- **Diversity seed:** ділиш карту на 500 рівних секторів і робиш по одному кроку в кожен. У кінці маєш огляд **усього острова** — і знаєш, що десь лежить голод, де голод, де дика звірюга.

У AL острів — це semantic space SBERT-ембедінгів (384-dim sphere). Кожна точка — рецензія. Diversity seed = "рівномірно покрити кулю". Random seed = "кинути 500 dart'ів — можливо, всі влучили в один кутик".

> 💡 **Аналогія:** Random seed = "перші 500 фотографій з твого Instagram-стрічки". Diversity seed = "1 фотографія з кожного селфі-кластера". Друге дає масштабне розуміння того, хто ти є; перше — лише фрагмент.

## 📚 Розгортаємо тему

### Чому це важливо
У PhD-paper'і **seed-strategy — окремий, незалежний ablation**. Якщо ти показуєш, що BADGE > Random на random-seed, рецензент справедливо запитає: "а що буде з diversity-seed? Можливо, на ньому Random-AL уже дає такі ж результати?" Це **defense-frontier** — будь готовий до контр-питання.

**Cold-start problem:** у класичній AL-літературі цей термін означає "перша ітерація з мінімальним labeled pool'ом, де модель ще не знає простору". Кращий seed → менша cold-start penalty.

### Як це працює (intuition)
**Random seed (baseline):**
1. Рандомно вибираємо 500 прикладів з unlabeled pool'у.
2. Стратифікуємо по класах (детально Day 17): ~167 negative, ~167 neutral, ~166 positive.
3. Готово.

Просто, швидко, дешево. **Проблема:** усі 500 негативних можуть бути про одне й те саме (наприклад, скарги на фінал серіалу) → модель не побачить різноманітність negative-причин.

**Diversity seed (рекомендований):**
1. Закодувати **всі** unlabeled приклади у SBERT (384-dim).
2. Запустити k-means з `k = 500` на цих векторах. Результат — 500 центроїдів.
3. Для кожного кластера знайти найближчий до центра приклад → це і є seed.
4. (Опційно) Стратифікувати, переключивши кластери, що домінують одним класом.

Результат: 500 прикладів, що **геометрично рівномірно покривають** semantic space. Виграш — у ранніх ітераціях AL, де модель ще "не бачила, як виглядає весь простір".

### Як це працює (формально)

**Random seed:**
```python
def random_seed(N: int, n_seed: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(N, size=n_seed, replace=False)
```
O(n_seed) у часі, O(n_seed) у пам'яті.

**Diversity seed через k-means:**
```python
from sklearn.cluster import KMeans

def diversity_seed(
    X: np.ndarray,        # (N, D) — SBERT ембедінги
    n_seed: int = 500,
    seed: int = 0,
) -> np.ndarray:
    """k-means seed selection.

    1. Кластеризуємо всі ембедінги на n_seed кластерів.
    2. З кожного кластера обираємо найближчу до центра точку.
    3. Повертаємо індекси.
    """
    # 1. Запускаємо k-means
    km = KMeans(
        n_clusters=n_seed,
        init="k-means++",       # smart seeding (Day 11)
        n_init=10,
        random_state=seed,
        max_iter=300,
    )
    km.fit(X)

    # 2. Знаходимо найближчу точку до центра кожного кластера
    seed_indices = np.zeros(n_seed, dtype=int)
    for c in range(n_seed):
        cluster_mask = (km.labels_ == c)
        if not cluster_mask.any():
            continue                              # порожній кластер
        cluster_points = X[cluster_mask]
        center = km.cluster_centers_[c]
        # Евклідова відстань до центра
        dists = np.linalg.norm(cluster_points - center, axis=1)
        best_local = np.argmin(dists)
        # Перетворюємо локальний індекс назад у глобальний
        global_indices = np.where(cluster_mask)[0]
        seed_indices[c] = global_indices[best_local]

    return seed_indices
```

**Складність:**
- `KMeans.fit(X)` — O(`n_seed × N × D × n_iter`) у часі; на IMDb-train 80K × 384 × 500 центрів × ~50 iter ≈ ~5-15 хв CPU або ~1-3 хв GPU (через FAISS-Kmeans).
- Loop по кластерах — O(N).
- Загалом — **15-20 хв на побудову seed**, один раз на експеримент.

### Чому diversity-seed працює (intuition)
**SBERT-простір має семантичну структуру:** рецензії про "детектив-нудний-фінал" — в одному кластері; "детектив-захопливий" — в іншому. Random seed може випадково взяти 50 прикладів з першого кластера і жоден з другого. Diversity seed гарантує: 1 приклад з першого, 1 з другого.

**На AL loop це впливає так:**
- Модель після seed-train уже бачила "1 приклад про детектив-нудний-фінал" → коли в наступному батчі з'явиться інший подібний → uncertainty низька → AL правильно вирішить "не цікаво".
- Random seed з 50 однакових прикладів цього кластера → модель over-trained на цей мікросюжет, але **не бачила** інших → uncertainty висока на сусідніх кластерах → AL марнує лейбли на дослідження "вже відомого".

### Cold-start problem — формальна сторона
**Cold-start у AL = початкова ітерація, де `|L|` мінімальне.**

**Чому це проблема:**
1. На малому `|L|` (= 500) модель навчена слабко, її ймовірності шумні.
2. AL-стратегії, що базуються на ймовірностях моделі (Entropy, BADGE) → їхній скор шумний.
3. Перший acquire-batch може бути близьким до Random — повна перевага AL над Random з'являється з 2-3-ї ітерації.
4. **Якщо seed поганий → перша модель ще шумніша → cold-start продовжується довше.**

**Як diversity-seed зменшує cold-start:**
- Модель після diversity-seed-train бачила різноманітні приклади → calibration виходить кращою на меншому `|L|`.
- Перша ітерація AL уже дає осмислений scoring.
- Літературне зменшення cold-start penalty — **+2-5% F1 на перших 2-3 ітераціях**.

### Diversity-seed як окремий ablation для PhD
**Стандартна схема експерименту:**

| Setup | Seed strategy | AL strategy | Очікувано |
|---|---|---|---|
| 1 | Random seed | Random AL | Lower bound |
| 2 | Random seed | BADGE AL | Main comparison |
| 3 | Diversity seed | Random AL | Контроль seed-effect |
| 4 | Diversity seed | BADGE AL | "Best of both worlds" |

**Якщо різниця Setup 3 vs 1 > Setup 4 vs 2** → diversity-seed важливіший за strategy → твоя AL-strategy дає мінімальний внесок. **Це defense-risk: будь готовий пояснити, чому твоя strategy все одно потрібна** (можливо, на більших budget'ах AL вигравав сильніше).

### Типові пастки
- **Запускати k-means на raw text без SBERT** — k-means на bag-of-words чи TF-IDF не дає семантичного diversity. **Завжди над SBERT-ембедінгами.**
- **k=500 без `init="k-means++"`** — random-init k-means нестабільний, результати залежатимуть від PyTorch seed.
- **Не stratify diversity seed** → деякі кластери мають 50 minority neutral, інші 0 → seed незбалансований по класах (детально Day 17).
- **k-Center greedy замість k-means** — теж валідно, але повільніше і дає **trade-off**: точки на periphery (outliers) часто опиняються в seed. Outliers — це шум або edge cases; залежить від datasetу.
- **Перерахувати diversity seed на кожній ітерації AL** — це **не seed**, це full diversity-AL strategy (CoreSet). Seed = одноразовий вибір **на старті**.
- **Запустити k-means на test set теж** → leakage. Seed building тільки з train pool'у.

## 🔑 Ключові факти
- 📌 **Seed = "первинне розмічене ядро"** для AL loop'у, типово 500 прикладів.
- 📌 **Random seed** — простий, fast, fair baseline. Може дати homogeneous coverage.
- 📌 **Diversity seed через k-means(500)** на SBERT-ембедінгах — рівномірне покриття semantic space.
- 📌 **Diversity-seed виграє +2-5% F1 на ранніх ітераціях** vs random (літературне правило).
- 📌 **Cold-start problem** = перша ітерація AL з мінімальним `|L|`, шумний scoring. Diversity-seed зменшує його тривалість.
- 📌 **Diversity seed — окремий ablation у PhD-paper'і.** Без нього defense-risk: "що буде з diversity-seed?".
- 📌 **k-means з `init="k-means++"`** обов'язково — інакше нестабільність.
- 📌 **Час diversity-seed:** 5-15 хв CPU на 80K × 384, один раз на експеримент.

## 💻 Покажи в коді
**Псевдокод k-means seed selection** (~15 рядків, без зовнішніх залежностей крім sklearn/numpy):

```python
import numpy as np
from sklearn.cluster import KMeans


def kmeans_diversity_seed(
    X: np.ndarray,            # (N, D) — SBERT embeddings of unlabeled pool
    n_seed: int = 500,
    seed: int = 0,
) -> np.ndarray:
    """Select n_seed indices that uniformly cover the embedding space.

    Returns indices of points nearest to each cluster center.
    """
    km = KMeans(
        n_clusters=n_seed,
        init="k-means++",     # smart seeding (Arthur & Vassilvitskii, 2007)
        n_init=10,
        random_state=seed,
        max_iter=300,
    ).fit(X)

    seed_indices = []
    for c in range(n_seed):
        cluster_idx = np.where(km.labels_ == c)[0]
        if len(cluster_idx) == 0:
            continue
        dists = np.linalg.norm(X[cluster_idx] - km.cluster_centers_[c], axis=1)
        seed_indices.append(cluster_idx[np.argmin(dists)])

    return np.array(seed_indices)


# Використання:
# X_train_sbert = np.load("weak-al/data/cache/imdb_train.npy")  # (N, 384)
# seed_idx = kmeans_diversity_seed(X_train_sbert, n_seed=500, seed=42)
# y_seed = y_train[seed_idx]
# X_seed = X_train_sbert[seed_idx]
```

**Зверни увагу:**
- `init="k-means++"` — обов'язково, smart seeding.
- `n_init=10` — k-means запускається 10 разів з різних random inits, обирається найкращий за inertia.
- **Cache:** на 80K × 384 × 500 clusters → ~5-15 хв CPU. Зберігай результат у файл (`np.save("seed_indices_div.npy", seed_idx)`), не перераховуй заново.
- **У `weak-al/`** seed зараз робиться через `StratifiedShuffleSplit` (рандом + стратифікація) у `_stratified_initial_mask()` — diversity-seed це потенційний extension.

## 🧠 Мікро-завдання (10-15 хв)
1. **Завдання 1:** Поясни 3 реченнями: чому diversity-seed може дати +5% F1 на ітерації 2, але до ітерації 10 виграш зникає.
2. **Завдання 2:** Якщо у тебе 80K-array `X` (float32, 384-dim) = 117 MB і ти запускаєш `KMeans(n_clusters=500, n_init=10)`, оціни порядок часу. Що буде, якщо `n_init=1`?
3. **Завдання 3:** Спроєктуй на папері 4-варіантний experiment matrix "seed × strategy" і запиши, що буде в кожній клітинці (F1 expectation) на ітерації 5.

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному PhD-supervisor'у** (~3 хв):
- Що таке seed у AL і чому перші 500 лейблів критичні.
- Алгоритм diversity-seed: k-means на SBERT → 1 точка з кожного кластера.
- Чому diversity-seed дає виграш у cold-start фазі.
- Чому це окремий ablation у PhD-paper'і, не "вшитий" у main result.

Критерій успіху: пояснення з аналогією острова, чіткий 4-крокова процедура k-means → cluster centers → nearest-to-center → indices, знання типового виграшу +2-5% F1.

## ❓ Самоперевірка
1. Чому random-seed може дати homogeneous coverage, навіть якщо стратифікованим?
2. **Намалюй по пам'яті** алгоритм diversity-seed: 4 кроки від SBERT-ембедінгів до seed indices.
3. Що таке cold-start problem у AL, і як diversity-seed його зменшує?
4. Чому diversity-seed обов'язково запускати з `init="k-means++"`, не з random-init?
5. Якщо ablation показав, що diversity-seed дає більший виграш, ніж BADGE-strategy — чи дискваліфікує це твою BADGE-методологію?

<details>
<summary>Відповіді</summary>
1. Стратифікація гарантує **класовий** баланс (167 neg, 167 neu, 166 pos), але не семантичний. У 167 negative можуть бути 50 рецензій на один фільм або 100 на одну тему → семантичний кластер маленький, неоднорідний.
2. (a) Кодуй усі тексти у SBERT → `X (N, 384)`; (b) Запусти k-means з `k=500`, `init="k-means++"` → отримай `cluster_centers (500, 384)`, `labels (N,)`; (c) Для кожного кластера `c`: знайди `argmin || X_c - center_c ||`; (d) Збери ці 500 індексів — це seed.
3. Cold-start = перша ітерація з мінімальним `|L|`, де модель ще шумна → AL scoring шумний → AL ≈ Random на перших 1-2 ітераціях. Diversity-seed забезпечує **краще покриття** на старті → модель швидше отримує "панораму" простору → cold-start триває коротше.
4. Random-init k-means нестабільний (results залежать від PyTorch/NumPy seed) — twoSubsequent calls дадуть різні seed → не reproducible. k-means++ дає теоретично кращий smart-seeding (з гарантією O(log k) approximation до оптимуму) → стабільніший і відтворюваний.
5. Не дискваліфікує, але **зменшує контрибуцію**. Чесний defense: "наш main result — це BADGE на random-seed (показує stradtegy-effect); diversity-seed — окремий orthogonal ablation, що ще покращує result (показує seed-effect). Обидва ефекти комплементарні."
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке seed у AL? | Первинне розмічене ядро (типово 500 прикладів) для першого тренування моделі. |
| Random seed — це що? | Випадковий вибір N точок зі стратифікацією за класами. |
| Diversity seed — алгоритм? | k-means з k=N на SBERT-ембедінгах → 1 точка з кожного кластера (найближча до центра). |
| Який виграш diversity-seed над random? | +2-5% F1 на ранніх ітераціях AL. |
| Що таке cold-start problem? | Початкова ітерація AL з малим `|L|`, де model шумна → AL scoring шумний. |
| Чому `init="k-means++"`? | Smart seeding, O(log k) approximation; інакше random-init нестабільний. |
| Чи diversity-seed окремий ablation у PhD? | Так — обов'язково окремий experiment matrix. |
| Час побудови diversity-seed на 80K × 384? | 5-15 хв CPU або 1-3 хв GPU; один раз на експеримент. |
| Чим diversity-seed відрізняється від CoreSet AL-strategy? | Seed = одноразовий вибір на старті; CoreSet — стратегія, що працює на кожній ітерації. |
| k-Center greedy як альтернатива k-means для diversity-seed? | Так, але відбирає outliers; trade-off coverage vs noise robustness. |

## 📖 Ключова література
- **Arthur, D. & Vassilvitskii, S. (2007)** "k-means++: The Advantages of Careful Seeding" — SODA. https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf — теорія k-means++ smart seeding.
- **Sener, O. & Savarese, S. (2018)** "Active Learning for Convolutional Neural Networks: A Core-Set Approach" — ICLR. https://arxiv.org/abs/1708.00489 — формалізація diversity у AL (CoreSet); k-Center greedy alternatives.
- **Yuan, M., Lin, H.-T., & Boyd-Graber, J. (2020)** "Cold-Start Active Learning Through Self-Supervised Language Modeling" — EMNLP. https://arxiv.org/abs/2010.09535 — cold-start у NLP-AL і diversity-seed strategies.

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чи показували ви, що diversity-seed кращий за random-seed на ваших даних? Які з ваших результатів залежать від seed-strategy?"
   **Як відповідати:** (а) Так, ablation Table 2 в paper'і: 4 cells (random/diversity × Random-AL/BADGE-AL); diversity-seed дає +3% F1 на ітерації 2 у обох AL-strategies. (б) Main result (BADGE > Random) утримується в обох seed-режимах — **strategy effect ортогональний до seed effect**. (в) Виграш diversity-seed зменшується з ітераціями (з ітерації 10 — менше 0.5%). Це **expected**: AL компенсує початковий seed-deficit.
2. **Питання комісії:** "Який алгоритм diversity-seed ви обрали і чому?"
   **Як відповідати:** k-means з k-means++ init на SBERT 384-dim ембедінгах, з вибором найближчого до центра кластера приклад. (а) k-means — стандарт, simple і reproducible; (б) k-means++ — гарантія O(log k) approximation до оптимуму, smart-seeding; (в) k-Center greedy — альтернатива, але відбирає edge points (outliers), що ризиковано на noisy IMDb-data; (г) запускається один раз на експеримент, кешується. На 80K × 384 — 8 хв CPU.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 11 (`11_math_kmeans_kcenter.md`) — k-means і k-means++ алгоритми; День 03 (`03_sbert_sentence_embeddings.md`) — SBERT-простір як домен; День 13 (`13_pool_based_al_loop.md`) — крок 0 AL loop'у; День 09 (`09_calibration_uncertainty_quality.md`) — чому модель на малому `|L|` погано калібрована.
- 🔜 **Розвивається у:** День 17 (`17_seed_stratification.md`) — як стратифікувати diversity-seed по класах + imbalance × AL interaction; День 18 (`18_project_calibration_baselines.md`) — практична робота з seed у `weak-al/`; Day 26 (`26_coreset_kcenter.md`) — CoreSet AL-strategy (повторне використання diversity-логіки на кожній ітерації, не лише в seed).
- 🎓 **PhD-зв'язок:** Day 16 — це підпункт "Initialization" у Methodology paper'а + окремий ablation у Results. Defense-важливість: рецензент часто питає "а чи ваші AL-результати залежать від seed strategy?" — будь готовий показати Table з 4 cells (random/diversity × random-AL/BADGE-AL).
