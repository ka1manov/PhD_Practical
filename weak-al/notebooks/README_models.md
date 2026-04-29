# Архітектура моделей — Навчальний посібник

> **Проект:** Active Learning для класифікації тексту  
> **Датасети:** AGNews (4 класи) · IMDb (2 класи)  
> **Стек:** PyTorch · sentence-transformers · Apple MPS (M1 Pro)

---

## Загальна схема пайплайну

Перш ніж занурюватись в деталі — ключова ідея всієї системи:

```
┌──────────────────────────────────────────────────────────────┐
│                     Вхідні дані                              │
│   "Apple releases new iPhone model with improved camera"     │
└──────────────────────────┬───────────────────────────────────┘
                           │  raw text
                           ▼
┌──────────────────────────────────────────────────────────────┐
│         МОДЕЛЬ 1: Sentence Transformer                       │
│         all-MiniLM-L6-v2  (ЗАМОРОЖЕНА)                      │
│         Вага: ~22M параметрів                                │
│         Вихід: вектор 384 float32                            │
└──────────────────────────┬───────────────────────────────────┘
                           │  embedding [0.12, -0.34, 0.07, ...]
                           │  shape: (384,)
                           ▼
┌──────────────────────────────────────────────────────────────┐
│         МОДЕЛЬ 2: MLP Classifier                             │
│         (НАВЧАЄТЬСЯ в кожній AL-ітерації)                    │
│         Вага: ~132K параметрів                               │
│         Вихід: logits → softmax → [0.03, 0.91, 0.04, 0.02]  │
└──────────────────────────┬───────────────────────────────────┘
                           │  predicted class = 1 (Sports)
                           ▼
                     Передбачення
```

**Фундаментальний принцип:** Sentence Transformer — це "очі", які перетворюють текст на числа. MLP — це "мозок", який вчиться класифікувати ці числа. AL-стратегія — це "вчитель", який вирішує, які числа найцінніші для навчання мозку.

---

## МОДЕЛЬ 1: Sentence Transformer `all-MiniLM-L6-v2`

### 1.1. Походження та родовід моделі

Щоб зрозуміти `all-MiniLM-L6-v2`, потрібно простежити три окремих внески:

```
BERT (Google, 2018)
  └─ великий encoder-only Transformer, 110M параметрів
  └─ навчений на masked language modeling + next sentence prediction
  └─ революція NLP, але важкий для production

     ↓  Knowledge Distillation

MiniLM (Microsoft Research, 2020)
  └─ стискає BERT у 2–6 разів зі збереженням 99%+ якості
  └─ ключова ідея: студент імітує self-attention teacher'а
  └─ paper: "MiniLM: Deep Self-Attention Distillation for
            Task-Agnostic Compression of Pre-Trained Transformers"

     ↓  Fine-tuning для sentence similarity

all-MiniLM-L6-v2 (UKPLab / sentence-transformers, 2021)
  └─ MiniLM дистильований до 6 шарів (з 12)
  └─ донавчений на 1+ мільярд пар речень для semantic similarity
  └─ "all" = тренований на ВСІХ доступних датасетах подібності
  └─ "v2" = друга версія, покращена після v1
```

Простіше кажучи: **BERT → стисли вдвічі (MiniLM) → навчили бути "схожим" на пари речень (sentence-transformers)**. Результат — швидка модель, що чудово розуміє семантику.

---

### 1.2. Що таке Knowledge Distillation (дистиляція знань)?

Це техніка стиснення великої моделі (teacher) у меншу (student).

```
Teacher: MiniLM-L12 (12 шарів, 384-dim, ~33M параметрів)
  [сам дистильований з BERT-large раніше]
                │
                │  Distillation loss (self-attention matrices)
                ▼
Student: MiniLM-L6  (6 шарів,  384-dim,  22M параметрів)
```

**Звичайне навчання student:** мінімізувати cross-entropy на мітках → student бачить лише "0" або "1".

**Дистиляція MiniLM:** student імітує **self-attention матриці teacher'а** останнього шару:

$$\mathcal{L}_{distill} = \text{KL}\!\left(A^{teacher}_h \,\|\, A^{student}_h\right)$$

де $A_h$ — attention distribution голови $h$. Це дає набагато більше інформації: student вчиться **як думає teacher**, а не лише що він відповідає.

**Чому це ефективно:** attention матриці кодують синтаксичні та семантичні відносини між словами. Відтворюючи їх, student зберігає "розуміння мови" teacher'а навіть маючи вдвічі менше шарів.

---

### 1.3. Що таке Sentence Transformer?

Звичайний BERT дає вектор для кожного **токена** окремо. Але для класифікації тексту нам потрібен **один вектор для всього речення**.

Sentence Transformer вирішує це через спеціальне **fine-tuning + pooling**:

```
Вхід: "Apple releases new iPhone"
         ↓  токенізація
[CLS] apple releases new iphone [SEP]
         ↓  6 шарів Transformer
h_CLS  h_1   h_2      h_3  h_4    h_SEP   ← вектори токенів (384-dim кожен)
         ↓  Mean Pooling (за attention_mask — ВКЛЮЧАЮЧИ [CLS] і [SEP])
  (h_CLS + h_1 + h_2 + h_3 + h_4 + h_SEP) / 6
         ↓  L2 Normalization
  φ(s) ∈ ℝ^{384},  ‖φ(s)‖ = 1      ← фінальний sentence embedding
```

**Mean Pooling** усереднює по **всіх** токенах (включно з [CLS] і [SEP]), зважуючи за `attention_mask`. Токени [PAD] отримують mask=0 і не впливають на результат. Це підтверджується кодом sentence-transformers та конфігурацією моделі (`pooling_mode_mean_tokens: True`).

**Чому не тільки [CLS]?** [CLS] у BERT-base призначений для задач sentence-level, і fine-tuning на NSP надає йому special meaning. Але MiniLM не навчався з NSP, тому [CLS] не несе special semantic — mean pooling по всіх токенах дає стабільніший результат.

**L2 Normalization** на виході означає: косинусна відстань = скалярний добуток → зручно для пошуку схожості.

---

### 1.4. На чому навчений `all-MiniLM-L6-v2`?

Префікс `all-` означає "навчений на ALL (усіх) доступних датасетах". Це більше **1 мільярда пар речень** з різних джерел:

| Датасет | Опис | Пар |
|---|---|---|
| AllNLI (SNLI + MultiNLI) | Логічне виведення: ентейлмент/суперечність | ~550K |
| Reddit comments | Відповідь → коментар (семантично пов'язані) | ~730M |
| Wikipedia + SimpleWikipedia | Схожі речення з різних статей | ~102M |
| Stack Exchange | Питання → прийнята відповідь | ~364M |
| Yahoo Answers | QA пари | ~70M |
| MS MARCO | Пошукові запити → релевантні пасажі | ~500K |
| S2ORC | Наукові цитати (пов'язані речення) | ~74M |
| PAQ | Ймовірно задані питання + відповіді | ~53M |

**Функція втрат: Multiple Negatives Ranking Loss**

$$\mathcal{L} = -\log \frac{e^{\cos(\phi(a_i), \phi(b_i))/\tau}}{\sum_{j=1}^{N} e^{\cos(\phi(a_i), \phi(b_j))/\tau}}$$

де $(a_i, b_i)$ — позитивна пара (семантично схожі), $b_j$ при $j \neq i$ — **in-batch negatives** (інші речення в батчі).

**Ідея:** кожне речення з батчу є "хибним негативом" для всіх інших пар. При великому batch size (512–2048) модель отримує сотні негативних прикладів на кожну позитивну пару — дуже ефективне навчання.

---

### 1.5. Детальна архітектура

| Параметр | `all-MiniLM-L6-v2` | BERT-base | BERT-large |
|---|---|---|---|
| Тип | Encoder-only Transformer | Encoder-only | Encoder-only |
| Кількість шарів (L) | **6** | 12 | 24 |
| Hidden size (H) | **384** | 768 | 1024 |
| Attention heads (A) | **12** | 12 | 16 |
| Feed-forward size | **1536** (4×H) | 3072 | 4096 |
| Max sequence length | **256 токенів** ¹ | 512 | 512 |
| Вихідний вектор | **384-dim** | 768-dim | 1024-dim |
| Параметрів | **~22.7M** | ~110M | ~340M |
| Розмір на диску | **~90 MB** | ~440 MB | ~1.3 GB |
| Inference (CPU, 1 речення) | **~2 мс** | ~10 мс | ~30 мс |
| STS Benchmark score | **78.9** | 77.0 (без fine-tuning) | — |

¹ Архітектурний ліміт `max_position_embeddings=512`, але sentence-transformers встановлює `max_seq_length=256` як практичний ліміт для ефективності. Тексти довші 256 токенів обрізаються.

**Важливо:** `all-MiniLM-L6-v2` при 22M параметрів **перевершує** нефайн-тюнений BERT-base (110M) на задачах sentence similarity — ось сила спеціалізованого навчання на 1B+ пар.

---

### 1.6. Внутрішня будова одного Transformer шару

Кожен з 6 шарів складається з двох підблоків:

**Підблок 1: Multi-Head Self-Attention**

```
Вхід: X ∈ ℝ^{n×384}  (n токенів, кожен 384-dim)

Для кожної з 12 голів (head dimension = 384/12 = 32):
  Q_h = X · W^Q_h    (queries)
  K_h = X · W^K_h    (keys)
  V_h = X · W^V_h    (values)

  A_h = softmax(Q_h K_h^T / √32) · V_h    ← attention matrix (n×n)

Concat([A_1, ..., A_12]) · W^O  →  вихід (n×384)
```

$$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_{12}) W^O$$

**Підблок 2: Feed-Forward Network**

```
FFN(x) = GELU(x · W_1 + b_1) · W_2 + b_2

W_1 ∈ ℝ^{384×1536},  W_2 ∈ ℝ^{1536×384}
```

Зверніть увагу: MiniLM/BERT використовує **GELU** (а не ReLU), яка є більш гладкою:

$$\text{GELU}(x) = x \cdot \Phi(x) \approx x \cdot \sigma(1.702 \cdot x)$$

де $\Phi$ — CDF нормального розподілу.

**Residual connections + LayerNorm** після кожного підблока:

$$\text{output} = \text{LayerNorm}(x + \text{Sublayer}(x))$$

---

### 1.7. Токенізація: WordPiece

Перед тим як текст потрапляє в Transformer, він розбивається на **субслівні токени**:

```
"unfortunately"  →  ["unfortunate", "##ly"]
"iPhone"         →  ["i", "##Phone"]
"AGNews"         →  ["AG", "##New", "##s"]
```

| Параметр | Значення |
|---|---|
| Алгоритм | WordPiece (Google, 2016) |
| Розмір словника | **30,522 токени** |
| Спеціальні токени | [CLS], [SEP], [PAD], [UNK], [MASK] |
| Max length | **256 токенів** (довші тексти обрізаються) |
| OOV (unknown) | Розбивається на символи + [UNK] |

**Перевага субслівної токенізації:** модель може обробляти будь-яке слово, навіть якщо воно не зустрічалось під час навчання — розбивається на відомі підрядки.

---

### 1.8. Якісні характеристики та бенчмарки

| Бенчмарк | Опис | `all-MiniLM-L6-v2` | BERT-base (no FT) | Розмір |
|---|---|---|---|---|
| STS-B | Semantic Textual Similarity | **78.90** | 49.0 | Spearman ρ |
| STS12–16 | Cross-domain similarity | **59.36 avg** | ~45 avg | Spearman ρ |
| SICK-R | Semantic relatedness | **69.36** | 58.0 | Spearman ρ |
| MSMARCO | Passage retrieval | **33.0 MRR@10** | — | MRR |
| Inference speed | CPU, batch=32 | **~14K sent/s** | ~3K sent/s | речень/с |

**Ключовий висновок:** `all-MiniLM-L6-v2` у 5× швидший за BERT-base і при цьому **у 1.6× якісніший** на sentence similarity задачах — завдяки спеціалізованому навчанню на 1B+ пар.

---

### 1.10. Чому модель заморожена?

| Аспект | Frozen (наш підхід) | Fine-tuning encoder |
|---|---|---|
| Час на одне навчання | **~1 с** | ~5–30 хв |
| RAM / VRAM | **< 1 GB** | 4–16 GB |
| AL-ітерацій/хвилину | **~60** | ~2 |
| Обчислення ембедингів | **один раз, кешується** | кожна ітерація |
| Якість (AGNews) | ~0.92 | ~0.94–0.96 |
| Придатність для AL | **ідеально** | дуже дорого |

**Головна причина заморозити:** у нас 240 навчань (15 ітерацій × 8 стратегій × 2 датасети). Fine-tuning encoder зайняв би **десятки годин** замість 15 хвилин.

**Теоретичне обґрунтування:** якщо sentence embeddings вже добре розділяють класи у 384-dim просторі (що для AGNews/IMDb є правдою), то MLP з простою лінійною межею достатній. Це **transfer learning**: `all-MiniLM-L6-v2` навчений на загальних мовних даних, і його representation space підходить для нових задач класифікації.

### 1.11. Кешування ембедингів

```python
# src/weak_al/data/embeddings.py
X_train = compute_embeddings(texts, cache_path="data/cache/agnews_train.npy")
# Перший запуск: обчислює і зберігає (120k × 384 × 4 bytes = 176 MB)
# Наступні запуски: завантажує з диску (~0.3 с)
```

| Датасет | Розмір | Файл | Час обчислення | Час завантаження |
|---|---|---|---|---|
| AGNews train | 120,000 × 384 | `agnews_train.npy` (176 MB) | ~8 хв | ~0.3 с |
| AGNews test | 7,600 × 384 | `agnews_test.npy` (11 MB) | ~30 с | <0.1 с |
| IMDb train | 25,000 × 384 | `imdb_train.npy` (37 MB) | ~90 с | ~0.1 с |
| IMDb test | 25,000 × 384 | `imdb_test.npy` (37 MB) | ~90 с | ~0.1 с |

---

## МОДЕЛЬ 2: MLP Classifier

### 2.1. Архітектура

```
Вхід: x ∈ ℝ^384  (sentence embedding)
       │
       ▼
┌─────────────────────────┐
│  Linear(384 → 256)      │  W₁ ∈ ℝ^{256×384},  b₁ ∈ ℝ^{256}
│  98,560 параметрів      │  (384×256 + 256)
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  ReLU                   │  f(x) = max(0, x)
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Dropout(p=0.3)         │  Випадково занулює 30% нейронів під час train
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Linear(256 → 128)      │  W₂ ∈ ℝ^{128×256},  b₂ ∈ ℝ^{128}
│  ~32,768 параметрів     │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  ReLU                   │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Dropout(p=0.3)         │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Linear(128 → C)        │  W₃ ∈ ℝ^{C×128},  b₃ ∈ ℝ^C
│  ~512 / 256 параметрів  │  C=4 (AGNews) або C=2 (IMDb)
└──────────┬──────────────┘
           │
           ▼
    logits ∈ ℝ^C
           │
           ▼  Softmax (під час inference)
    p(y|x) ∈ ℝ^C,  Σ p_c = 1
```

### 2.2. Підрахунок параметрів

| Шар | Розмір | Параметрів |
|---|---|---|
| Linear(384 → 256) | W: 384×256, b: 256 | **98,560** |
| Linear(256 → 128) | W: 256×128, b: 128 | **32,896** |
| Linear(128 → 4) (AGNews) | W: 128×4, b: 4 | **516** |
| Linear(128 → 2) (IMDb) | W: 128×2, b: 2 | **258** |
| **Всього (AGNews)** | | **~131,972** |
| **Всього (IMDb)** | | **~131,714** |

Для порівняння: `all-MiniLM-L6-v2` має **~22,000,000** параметрів — у 166 разів більше. MLP — мікроскопічна модель у порівнянні.

### 2.3. Функція активації ReLU

$$\text{ReLU}(x) = \max(0, x)$$

| Властивість | Опис |
|---|---|
| Обчислювальна простота | лише одна операція max |
| Розріджений вихід | ~50% нейронів = 0 (sparse activation) |
| Відсутність saturating | немає проблеми vanishing gradient при x > 0 |
| Мертві нейрони | при x < 0 градієнт = 0 завжди (dying ReLU) |

ReLU після кожного лінійного шару вводить **нелінійність** — без неї два лінійних шари еквівалентні одному.

### 2.4. Dropout як регуляризація

Dropout(p=0.3) під час навчання **випадково занулює 30% нейронів** на кожному forward pass:

$$\tilde{h}_i = \frac{h_i \cdot \text{Bernoulli}(1-p)}{1-p}$$

| Режим | Поведінка Dropout |
|---|---|
| `model.train()` | Активний: 30% нейронів = 0 |
| `model.eval()` | Вимкнений: всі нейрони активні |
| `model.train()` для MC-Dropout | Активний навмисно → стохастичний inference (BALD) |

**Навіщо Dropout при малому labeled set?** При 20–60 мітках MLP може легко перенавчитись (memorize). Dropout змушує мережу не покладатися на окремі нейрони — це **implicit ensemble** з ~2^{384} різних підмереж (256 нейронів першого шару + 128 другого, кожен незалежно зануляється).

### 2.5. Функція втрат та оптимізатор

**Cross-Entropy Loss:**
$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \log p(y_i | x_i)$$

де $p(y_i | x_i) = \text{softmax}(\text{MLP}(x_i))_{y_i}$ — ймовірність правильного класу.

**Adam Optimizer:**

| Параметр | Значення | Обґрунтування |
|---|---|---|
| Learning rate | `1e-3` | Стандарт для Adam + MLP |
| Weight decay | `1e-4` | L2 регуляризація, запобігає переповнанню |
| β₁ | `0.9` (default) | Momentum для градієнтів |
| β₂ | `0.999` (default) | Adaptive learning rate |

**Batch size = 64, Epochs = 40** — досить для конвергенції навіть при 20 мітках (20/64 = 1 batch на epoch, але Adam все одно сходиться).

---

## Penultimate Layer — Спеціальна роль у AL

Шар перед останнім лінійним (вихід другого Dropout, розмір 128) має особливу назву — **penultimate layer** і грає критичну роль у двох AL-стратегіях.

```python
def penultimate(self, x):
    h = x
    for layer in list(self.net.children())[:-1]:  # все крім останнього Linear
        h = layer(h)
    return h  # shape: (N, 128)
```

| AL-стратегія | Як використовує penultimate layer |
|---|---|
| **BADGE** | `g(x) = (p - e_ŷ) ⊗ h(x)` — gradient embedding розміром (C×128) |
| **CoreSet** | `φ(x) = h(x)` — геометричне покриття у 128-dim feature space |
| Uncertainty (Margin/Entropy/LeastConf) | Не використовує — лише softmax виходи |
| QBC | Не використовує — лише argmax виходи |
| BALD | Не використовує — лише стохастичні softmax виходи |

**Чому саме penultimate layer?**

Останній лінійний шар `Linear(128 → C)` — це лише **лінійний класифікатор**. Representation до нього (128-dim) — це **learned feature space**, де модель "думає". Два приклади, близькі у 128-dim просторі, модель вважає схожими незалежно від їхніх міток.

---

## Порівняння двох моделей

| Характеристика | Sentence Transformer | MLP Classifier |
|---|---|---|
| Тип | Transformer (encoder) | Feedforward Network |
| Параметрів | **~22M** | **~132K** |
| Навчається в AL? | **Ні (frozen)** | **Так (кожна ітерація)** |
| Вхід | Текст (рядок) | Вектор 384-dim |
| Вихід | Вектор 384-dim | Logits C-dim |
| Час inference | ~0.5–2 мс/текст | **< 0.01 мс/вектор** |
| Час навчання | ~8 хв (весь датасет) | **~1 с (20 міток)** |
| Пристрій | CPU / MPS | **MPS (Apple GPU)** |
| Зберігається | Завантажується з HuggingFace | Від нуля кожен раз |
| Роль | Representation learning | Task-specific classifier |

---

## Чому такий дизайн — теоретичне обґрунтування

### Transfer Learning через розподіл знань

```
Sentence Transformer:
  - Навчений на МІЛЬЯРДАХ речень
  - "Знає" мову, семантику, граматику
  - Загальне representation: AGNews і IMDb використовують ОДНАКОВІ ваги

MLP:
  - Навчений на ДЕСЯТКАХ міток (в AL)
  - "Знає" лише поточну задачу
  - Task-specific: різні ваги для AGNews і IMDb
```

Ця архітектура реалізує класичний **two-stage transfer learning**:
1. **Stage 1 (offline):** Sentence Transformer → універсальне представлення тексту
2. **Stage 2 (online, в AL-циклі):** MLP → адаптація до конкретного завдання

### Лінійна розподільність у embedding space

Frozen sentence embeddings можна вважати лінійно розподільними для наших задач:

| Метрика | Значення | Інтерпретація |
|---|---|---|
| Linear SVM на AGNews embeddings | ~0.90 F1 | Класи майже лінійно розподільні |
| Full Supervised MLP AGNews | 0.9161 F1 | MLP додає лише +1–2% |
| Full Supervised MLP IMDb | 0.7883 F1 | Складніша нелінійна boundary |

Якби класи **не були** лінійно розподільні у 384-dim просторі, frozen MLP не досяг би 90%+. Висока якість Full Supervised підтверджує: **`all-MiniLM-L6-v2` вже "вирішив" більшу частину задачі**.

### Вплив архітектури на AL-стратегії

| AL-стратегія | Де відчуває ефект frozen embeddings |
|---|---|
| **Uncertainty Sampling** | Softmax-ймовірності корелюють з відстанню до boundary — добра калібрація |
| **BADGE** | Gradient embedding в 384→128-dim space відображає реальну структуру даних |
| **CoreSet** | 128-dim penultimate space стабільний (не змінюється між ітераціями) — геометрія не деградує |
| **BALD** | MC-Dropout posterior оцінює uncertainty MLP, а не Transformer → **бідна posterior** при малих labeled sets |
| **QBC** | Bootstrap diversification визначається лише варіацією MLP ваг → committees дуже схожі |

**Ключовий висновок:** frozen embeddings є **перевагою** для Uncertainty/BADGE/CoreSet (стабільний feature space) і **обмеженням** для BALD/QBC (бідна diversity від MLP, а не від encoder).

---

## Підсумкова таблиця: вся система одним поглядом

| Компонент | Технологія | Роль | Стан | Параметрів |
|---|---|---|---|---|
| Токенізатор | WordPiece (BERT vocab) | Текст → token IDs | Frozen | — |
| Sentence Transformer | all-MiniLM-L6-v2 (6-layer) | Tokens → 384-dim embedding | **Frozen** | ~22M |
| Кеш ембедингів | NumPy `.npy` | Зберігає вектори на диску | Статичний | — |
| MLP Layer 1 | Linear(384→256) + ReLU + Dropout | Feature compression | **Навчається** | 98,560 |
| MLP Layer 2 | Linear(256→128) + ReLU + Dropout | Penultimate representation | **Навчається** | 32,896 |
| MLP Layer 3 | Linear(128→C) | Task-specific classifier | **Навчається** | 516 / 258 |
| AL-стратегія | (залежить від методу) | Вибір найціннішого прикладу | — | — |
| Оптимізатор | Adam (lr=1e-3, wd=1e-4) | Оновлення ваг MLP | — | — |
| Loss | Cross-Entropy | Функція втрат | — | — |
| Пристрій | Apple MPS (M1 Pro GPU) | Прискорення тензорних операцій | — | — |

---

> **Висновок викладача:** Дизайн «frozen encoder + lightweight MLP» є канонічним підходом для Active Learning дослідження. Він ізолює змінну яку ми досліджуємо (стратегія вибору прикладів) від конфаундера (якість representation). Якби ми fine-tunили encoder, зміна якості між AL-стратегіями відображала б не лише AL, але й різну динаміку fine-tuning. З frozen embeddings різниця між стратегіями є **чистим ефектом вибору прикладів** — саме те, що ми хочемо виміряти у дисертації.
