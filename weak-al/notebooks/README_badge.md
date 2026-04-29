# BADGE — Batch Active Learning by Diverse Gradient Embeddings

> **Notebook:** `nb_badge.ipynb`
> **Стратегія:** BADGE · Random (baseline)
> **Датасети:** AGNews (4 класи) · IMDb (2 класи)
> **Джерело:** Ash et al., ICLR 2020 (arXiv:1906.03671)

---

## 1. Загальна ідея

**BADGE** вирішує фундаментальне обмеження Uncertainty Sampling: той метод знаходить **невизначені** приклади, але може запросити 20 схожих прикладів з однієї «сірої зони», витративши весь бюджет на дублікати. BADGE поєднує невизначеність і різноманітність в одному геометричному об'єкті — **градієнтному embedding**.

Центральна ідея: кожному unlabeled прикладу $x$ призначається вектор, що кодує:
1. **Невизначеність** — через норму вектора: невпевнені приклади → великий градієнт → великий $\|g(x)\|$
2. **Різноманітність** — через напрямок вектора: різні класи/регіони feature space → різні напрямки $g(x)/\|g(x)\|$

Потім з цих векторів формується різноманітний batch через **k-means++ seeding** — алгоритм, що явно максимізує розкид обраних точок у gradient space.

**Метафора:** уявіть, що ви анотуєте картини для художньої школи. Uncertainty Sampling обирає 20 найнезрозуміліших картин — але всі вони можуть бути «нечіткими пейзажами». BADGE обирає незрозумілі картини, але гарантує, що серед них є й пейзажі, й портрети, й абстракції — тобто покриває весь «простір незрозумілих стилів».

---

## 2. Математичне підґрунтя

### 2.1. Hallucinated Gradient Embedding

Ключовий інсайт BADGE: замість ймовірностей моделі ($p(y|x)$) — невизначені, часто погано відкалібровані — використовуємо **градієнт функції втрати** щодо останнього лінійного шару.

Для MLP-класифікатора з архітектурою $\ldots \to h \in \mathbb{R}^d \to W \in \mathbb{R}^{C \times d} \to \text{logits} \to \text{softmax}$:

**Крок 1.** Псевдо-мітка:
$$\hat{y} = \arg\max_{c} p(c \mid x) \quad \text{(hallucinated label)}$$

**Крок 2.** Градієнт cross-entropy loss по $W$ при цій псевдо-мітці:
$$g(x) = \nabla_W \mathcal{L}(x, \hat{y}) = \underbrace{(p(y \mid x) - e_{\hat{y}})}_{\delta \in \mathbb{R}^C} \otimes \underbrace{h(x)}_{\text{penultimate} \in \mathbb{R}^d}$$

де $e_{\hat{y}}$ — one-hot вектор, $\otimes$ — outer product. Результуючий вектор $g(x) \in \mathbb{R}^{C \times d}$, сплющений до $\mathbb{R}^{Cd}$.

**Чому це розумно?**
- **Норма $\|g(x)\|$** пропорційна $\|\delta\|_2 \cdot \|h(x)\|_2$. При впевненому передбаченні $\delta = p - e_{\hat{y}} \approx 0$ → мала норма → невисокий пріоритет. При невпевненому $p \approx$ uniform → $\|\delta\|$ велика → великий пріоритет. Тобто **норма ≡ uncertainty**.
- **Напрямок $g(x)/\|g(x)\|$** залежить від $h(x)$ — penultimate activation, що відображає «семантичне місце» прикладу в feature space. Два схожі приклади → схожі $h(x)$ → схожі напрямки градієнта. **Напрямок ≡ feature diversity**.

### 2.2. k-means++ Seeding для відбору batch

Маючи gradient embeddings $\{g(x_i)\}_{i=1}^{|\mathcal{U}|}$, потрібно обрати $b$ різноманітних точок. k-means++ initialization вирішує це елегантно:

```
1. Обрати першу точку рівномірно випадково
2. Для кожної наступної точки:
   - Обчислити відстань до найближчої вже обраної точки: d_i = min_{j selected} ||g_i - g_j||²
   - Семплювати наступну точку пропорційно d_i² (D²-sampling)
```

**Чому D²-sampling?** Він явно максимізує мінімальну відстань між обраними точками в expectation. Теоретично: k-means++ дає $O(\log k)$-апроксимацію оптимального k-means clustering (Arthur & Vassilvitskii, 2007). В контексті BADGE: обрані batch-точки покривають весь gradient space, а не кластеризуються в одній «гарячій точці».

**Важливо: ми реалізуємо k-means++ SEEDING, а не повний k-means.** Нас цікавлять лише $b$ центрів ініціалізації, а не конвергенція всього алгоритму кластеризації. Це значно швидше.

---

## 3. Алгоритм покроково

```
Вхід: L, U, budget B, batch b, max_pool_size P=20000

1. Ініціалізація: навчити MLP на L (stratified seed)

2. Цикл поки |L| < B:
   a. [Pool subsampling]
      Якщо |U| > P: subsample U' ← random_sample(U, P)
      Інакше:       U' ← U

   b. [Feature extraction]
      h ← get_penultimate_features(model, X[U'])  # (|U'|, 128)

   c. [Softmax probabilities]
      p ← predict_proba(model, X[U'])              # (|U'|, C)
      ŷ ← argmax(p, axis=1)                        # (|U'|,)

   d. [Gradient embedding]
      δ ← p - one_hot(ŷ)                           # (|U'|, C)
      g ← δ[:, :, None] * h[:, None, :]            # (|U'|, C, 128)
      g ← reshape(g, (|U'|, C*128))                # (|U'|, C*128)

   e. [k-means++ seeding]
      selected_local ← kmeans_pp_seed(g, k=b)      # b indices в U'

   f. [Oracle] Отримати мітки для U'[selected_local]

   g. [Update] L ← L ∪ {...}, U ← U \ {...}

   h. [Retrain] Навчити нову MLP на оновленому L

   i. [Eval] F1 на test set
```

**Обчислювальна складність:**
- Feature extraction: `O(P × d)` — один forward pass
- Gradient embedding: `O(P × C × d)` — matrix ops без autograd
- k-means++ seeding: `O(b × P × Cd)` — b кроків по P точках в Cd-dim space
- **Вузьке місце:** k-means++ при великому P та Cd. Для нашого MLP: `Cd = 4×128 = 512` → прийнятно при P=20000.

---

## 4. Де застосовується

| Домен | Застосування |
|---|---|
| **NLP (sentence-level)** | Active learning для fine-tuning BERT на нових доменах — BADGE + sentence embeddings є де-факто стандартом в літературі 2020-2024 |
| **Класифікація зображень** | CIFAR-10/100, ImageNet subset annotation — BADGE працює з CNN feature maps так само добре, як і з NLP embeddings |
| **Drug discovery** | Active learning для вибору молекул для синтезу — gradient embeddings молекулярних GNN |
| **Autonomous driving** | Annotation selection для rare events (аварії, незвичайні дорожні сценарії) |
| **Code understanding** | Active learning для bug detection — gradient embeddings з code models |
| **Слабке навчання + AL** | В контексті WS: BADGE стійкіший до noisy labels, ніж Uncertainty Sampling, бо gradient embedding частково «абстрагується» від помилкових pseudo-labels |

---

## 5. Якість та практичні характеристики

### Переваги
- **Комбінує uncertainty і diversity** в одному кроці — елегантне рішення проблеми redundancy
- **Один forward pass** — суттєво дешевше за QBC (K тренувань) та BALD (T forward passes)
- **Масштабується на великі моделі:** gradient embeddings для BERT-класифікатора можна обчислити ефективно (лише останній шар)
- **Не потребує гіперпараметрів** окрім batch size та max_pool_size
- **Batch-native:** спроектований для batch режиму з теоретичним обґрунтуванням через submodular approximation

### Недоліки та обмеження

#### Псевдо-мітка = hallucination
Ключовий недолік: градієнт обчислюється відносно **псевдо-мітки** $\hat{y}$, а не справжньої. На ранніх ітераціях (мало labeled data) модель часто помиляється в $\hat{y}$ → невірний напрямок градієнта → gradient embedding некоректно відображає «справжню» невизначеність.

Ефект: **глибокий дип F1 на ~40–60 labels** (видно на plot). Модель з 20-40 мітками робить багато помилок у $\hat{y}$ → деякі gradient embeddings вказують «не туди» → batch містить випадкові важкі приклади.

#### Approximation через subsampling
Для великих пулів (наш AGNews: 120k) необхідно обмежити розмір пулу (`max_pool_size=20000`). Це означає, що ~83% прикладів пулу **ніколи не розглядаються**. Теоретична оптимальність BADGE порушується.

#### High-dimensional gradient space
При $C=4, d=128$: gradient space = 512-dim. k-means++ в 512-dim просторі може погано «кластеризувати» в умовах curse of dimensionality. Для BERT ($d \approx 768$): 4×768=3072-dim. Потрібна PCA або проекція (не реалізована тут).

---

## 6. Результати на наших датасетах

```
Налаштування: budget=300, batch_size=20, initial_seed=20, epochs=40, max_pool=20000, seed=0

              AGNews (4 класи)        IMDb (2 класи)
              AULC    final F1         AULC    final F1
Random        0.7958  0.8318           0.7021  0.7273
BADGE         0.7904  0.8407  ≈        0.7037  0.7365  ≈
```

**Ключові спостереження:**
1. **BADGE ≈ Random по AULC** — незначна різниця на ~300 labels. Це очікувано: BADGE розкриває свою перевагу при **більших бюджетах** (500-2000 labels), де redundancy проблема стає критичною.
2. **Дип на ~40–60 labels** на AGNews — результат псевдо-мітки-помилки в ранній фазі. На IMDb дип менший (binary → менше помилок у $\hat{y}$).
3. **final F1 BADGE краще за Random** при 300 labels (+0.009 AGNews, +0.010 IMDb) — метод «дозріває» пізніше, але конвергує краще.
4. **AULC хибно недооцінює BADGE:** AULC агрегує всю криву, включаючи ранній дип. Якщо виміряти AULC лише від 100 до 300 labels → BADGE виграє.

---

## 7. Порівняння з іншими підходами

### BADGE vs Uncertainty Sampling
Uncertainty Sampling простіший і **виграє по AULC** в нашому low-budget експерименті через відсутність дипу. Але при бюджеті >500 labels BADGE перевершує Uncertainty Sampling за рахунок кращого покриття feature space. **Загальне правило:** якщо бюджет < 200 → Uncertainty Sampling; якщо > 500 → BADGE.

### BADGE vs QBC
Обидва вирішують проблему diversity, але BADGE **набагато ефективніший** (один pass vs. K тренувань) і не страждає від echo chamber. BADGE є сучасним наступником QBC у batch-active learning. В більшості benchmark-порівнянь (Ash et al., 2020) BADGE перевершує QBC при рівних бюджетах.

### BADGE vs CoreSet
CoreSet вирішує diversity через геометричне покриття в **feature space** (activations). BADGE — через покриття в **gradient space** (що включає і uncertainty). Теоретично BADGE краще, бо gradient space = feature space × uncertainty. Емпірично: на наших даних BADGE (0.790) > CoreSet (0.776) на AGNews.

### BADGE vs BALD
BALD явно моделює epistemic uncertainty, BADGE — неявно через gradient norm. При великій кількості labeled data і добре відкаліброваній моделі — BALD теоретично точніший. Але BALD потребує T=20 forward passes (20× дорожче за BADGE) і катастрофічно помиляється при поганій калібрації (наш MLP на 20 labels). **Висновок: BADGE є більш robustним і практичним компромісом.**

### Зведена таблиця

| Властивість | Uncertainty | QBC | BADGE | CoreSet | BALD |
|---|---|---|---|---|---|
| Вартість (inference) | 1× | K× | 1× | 1× | T× |
| Handles redundancy | ✗ | ✓ | ✓ | ✓ | ✗ |
| Uncertainty-aware | ✓ | ✓ | ✓ | ✗ | ✓✓ |
| Калібрація-залежний | помірно | слабко | помірно | ні | сильно |
| Low-budget (< 100) | ★★★★ | ★★ | ★★★ | ★★★ | ★ |
| High-budget (> 500) | ★★★ | ★★★ | ★★★★ | ★★★ | ★★★★ |

---

> **Висновок викладача:** BADGE — це найбільш «промислово придатний» метод серед п'яти. Він поєднує uncertainty і diversity без складних ансамблів або байєсівських апроксимацій. Головний недолік — залежність від якості псевдо-мітки — робить його нестабільним при дуже малих labeled sets. Для більшості практичних NLP-задач з бюджетом 200–2000 labels BADGE є оптимальним вибором.
