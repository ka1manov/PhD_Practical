# День 03: SBERT та sentence embeddings

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (День 02):** Чому BERT-токенізатор розбиває `"unhappily"` на 3 токени, а не залишає одним словом?
2. **З тижня тому (День -4):** _Порожньо — курс ще не досяг цієї точки відліку._
3. **З 3 тижнів тому (День -18):** _Порожньо._

<details>
<summary>Відповіді</summary>
1. Це **subword (WordPiece) токенізація**. Її задача — звести OOV до нуля при словнику ~30K. Слово `"unhappily"` рідкісне → розбивається на знайомі частини `["un", "##hap", "##pily"]`, кожна з яких є у словнику.
2. —
3. —
</details>

> 🎯 **TL;DR:** Sentence-BERT перетворює ціле речення на один вектор фіксованої розмірності (384-dim для MiniLM), який можна порівнювати косинусною подібністю — це основа всіх diversity-based AL-стратегій (BADGE, CoreSet) у нашому проєкті.

## ✨ Aha-moment
MiniLM — **дистильована** модель: 384-вимірні ембедінги майже не поступаються 768-вимірним BERT за якістю на семантичних задачах, але рахуються у ~5 разів швидше і вимагають у 2 рази менше пам'яті. Тому для AL loop, де ембедінги треба порахувати **один раз для всього пулу 25K-500K рецензій**, це різниця між 2 хвилинами і 10 хвилинами на M1 Pro.

## 🧒 Пояснення «як для 10-річного»

Уяви книжку на 300 сторінок. Як описати її одним коротким резюме на 5 рядків, щоб людина зрозуміла, про що вона? Це **sentence embedding** для книжки.

Тільки замість 5 рядків тексту ми отримуємо 384 числа — це "координати" книжки в спеціальному просторі. Дві книжки про однакові теми матимуть близькі координати, дві про різні — далекі. Тепер замість порівнювати тексти словесно, ми просто рахуємо відстань між двома точками.

Чому не можна просто взяти ембедінги слів і усереднити? Можна, але тоді речення `"Я люблю цей фільм"` і `"Я не люблю цей фільм"` опиняться поруч — бо слова майже ті самі. **SBERT** натомість бачить речення цілком (через attention) і розуміє, що "не" перевертає сенс.

> 💡 **Аналогія:** Це як короткий summary книги: один параграф (вектор) замість сотень сторінок (токенів), але зберігає суть. І найважливіше — два схожі за змістом резюме матимуть схожі вектори.

## 📚 Розгортаємо тему

### Чому це важливо
Для нашого PhD-проєкту sentence embeddings — це **основа всіх AL-стратегій**:
- **BADGE** рахує gradient embeddings, що множаться на feature representation — тобто SBERT-вектор.
- **CoreSet** обирає точки, що максимізують покриття у embedding-просторі (k-Center).
- **Diversity-based стратегії** взагалі неможливі без векторного простору з осмисленою метрикою.

Архітектурне рішення з `weak-al/`: **frozen SBERT** (без fine-tuning) → дешевий MLP-класифікатор згори. Це дозволяє швидкі AL-ітерації (модель перетреновується ~23 рази у loop'і — див. `databricks-final/05_model-config.md`).

### Як це працює (intuition)
Звичайний BERT дає вам вектор для **кожного токена** в реченні (наприклад, 50 токенів × 768 = 38 400 чисел). Як з цього зробити один вектор на речення? Найочевидніше:
- Взяти ембедінг `[CLS]`-токена — **не працює добре** без fine-tuning, бо `[CLS]` тренувався на NSP-задачі, не на семантичній схожості.
- Усереднити всі токен-ембедінги (mean pooling) — краще, але звичайний BERT не оптимізує цей mean для cosine similarity.

**SBERT** (Reimers & Gurevych, EMNLP 2019) донавчає BERT через **Siamese network** на парах речень з міткою "схожі / не схожі": модель вчиться так, щоб mean-pooling-вектори двох "схожих" речень мали високу косинусну подібність. Результат — embedding-простір, у якому `cos_sim(emb_A, emb_B)` дійсно відображає семантичну близькість.

### Як це працює (формально)
Архітектура SBERT при тренуванні:

```
sentence_A → BERT → mean_pool → u (vector)
sentence_B → BERT → mean_pool → v (vector)
                                 ↓
        loss = MSE(cos(u, v), gold_similarity)
        або   = cross_entropy(softmax([u, v, |u-v|]·W), label)
```

При inference: один прохід `sentence → BERT → mean_pool → embedding` (384-dim для MiniLM).

**MiniLM** (`all-MiniLM-L6-v2`) — дистильована з більшої моделі: 6 шарів замість 12, 384-dim замість 768, але якість на STS-benchmark лише на ~1-2% нижча. Для AL це ідеальний tradeoff.

### Типові пастки
- **Використовувати `[CLS]` без fine-tuning** — для семантичної схожості це дає погані результати; завжди беріть SBERT-чекпойнт.
- **Забути нормалізацію** — `normalize_embeddings=True` у `SentenceTransformer.encode()` робить cosine similarity = dot product (швидше). У `weak-al/` зараз `normalize_embeddings=False`, тому треба нормалізувати окремо для діверсіті-стратегій.
- **Перерахувати ембедінги при кожному запуску** — це коштує хвилини/години. Завжди кешуйте у `.npy` (День 05).
- **Брати multilingual-модель для англійського IMDb** — `all-MiniLM-L6-v2` (англійський) сильніший за `paraphrase-multilingual-MiniLM-L12-v2` на англо-задачах.

## 🔑 Ключові факти
- 📌 **SBERT — Siamese network**: тренована на парах речень із міткою схожості.
- 📌 **Sentence embedding ≠ mean(word embeddings)** наївно — потрібен fine-tuning з contrastive/NLI-loss.
- 📌 **384-dim для MiniLM**, 768-dim для BERT-base; MiniLM швидший у ~5 разів за рахунок дистиляції.
- 📌 **Cosine similarity** — стандартна метрика порівняння; для нормалізованих векторів = dot product.
- 📌 **Кешування у `.npy`** — обов'язкове: ембедінги обчислюються **один раз** для всього датасету.
- 📌 **Frozen SBERT** у `weak-al/` — вибір на користь швидкості AL-loop'у проти потенційно кращих, але повільніших, fine-tuned ембедінгів.
- 📌 **Один прохід для всіх N рецензій** — лінійна складність O(N), нема pairwise обчислень.

## 💻 Покажи в коді
**Файл:** `weak-al/src/weak_al/data/embeddings.py:18-56`

Функція `compute_embeddings` робить дві речі: (а) перевіряє кеш, (б) якщо нема — викликає `SentenceTransformer.encode()` на всьому списку текстів. Зверни увагу на `batch_size=256` (велике значення для GPU/MPS) і автоматичний вибір device через `get_device()`.

```python
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

def compute_embeddings(texts, cache_path, batch_size=256):
    cache_path = Path(cache_path)
    if cache_path.exists():
        return np.load(cache_path)

    device = get_device()  # "mps" | "cuda" | "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    embs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embs)
    return embs  # shape: (N, 384)
```

Ключовий рядок 46-52: `model.encode(...)` повертає `np.ndarray` форми `(N, 384)`. Це і є наш матеріал для AL-стратегій.

## 🧠 Мікро-завдання (10-15 хв)
1. **Завдання 1:** Завантажити `all-MiniLM-L6-v2`, обчислити ембедінги для 3 речень: `"This movie is great"`, `"I loved this film"`, `"Worst movie ever"`. Порахувати pairwise cosine similarity. Перевірити: чи перші два ближче, ніж пара з третім?
2. **Завдання 2:** Глянути `model.get_sentence_embedding_dimension()` — переконатися, що це 384.

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному PhD-колезі-математику** (~2 хв):
- Як SBERT відрізняється від звичайного BERT?
- Чому ми не використовуємо `[CLS]`-токен?
- Чому це фундамент AL-стратегій?

Критерій успіху: пояснення без формул складніше за cosine, з аналогією про "summary книги", з тезою "ось чому в кінці тижня ми вміємо рахувати diversity".

## ❓ Самоперевірка
1. Яка розмірність embedding у `all-MiniLM-L6-v2`?
2. Чому SBERT кращий за mean(BERT word embeddings) без fine-tuning?
3. **Намалюй по пам'яті** Siamese-архітектуру тренування SBERT (два input-речення, два BERT-блоки з shared weights, pooling, loss).
4. У чому tradeoff між MiniLM-384 і BERT-768 для AL-loop?
5. Що буде, якщо встановити `normalize_embeddings=True`?

<details>
<summary>Відповіді</summary>
1. 384.
2. SBERT донавчений (через contrastive loss на парах речень) так, щоб mean-pooling-вектори семантично подібних речень мали високий cosine similarity. Звичайний BERT не оптимізує цей простір під семантичну схожість.
3. Дві гілки з shared BERT-вагами; кожна гілка: `sentence → BERT → mean_pool → vector u/v`; loss = MSE(cos(u,v), gold) або softmax_classification на `[u, v, |u-v|]`.
4. MiniLM швидший у ~5×, легший, з якістю на ~1-2% нижчою на STS. Для AL-loop, де ембедінги — *вхід* класифікатора і обчислюються один раз, MiniLM явно виграє.
5. Векторам надається норма 1; тоді dot product дорівнює cosine similarity — корисно для швидкості та чисельної стабільності в diversity-стратегіях.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке sentence embedding? | Вектор фіксованої розмірності, що представляє ціле речення/абзац у семантичному просторі. |
| Розмірність ембедінгу `all-MiniLM-L6-v2`? | 384. |
| Як SBERT тренується? | Siamese-network на парах речень із міткою схожості (NLI / STS). |
| Чому не `[CLS]`-токен? | Без fine-tuning він не оптимізований під семантичну схожість. |
| Що таке cosine similarity? | `cos(u, v) = (u·v) / (‖u‖·‖v‖)` — метрика близькості векторів у [−1, 1]. |
| Чому MiniLM а не повний BERT для AL? | Швидкість + менша пам'ять, якість лише на 1-2% нижча. |
| Що означає frozen SBERT? | Ваги SBERT не оновлюються; згори тренується тільки легкий класифікатор (MLP). |
| Де кешуються ембедінги в `weak-al/`? | `data/cache/{dataset}_{split}.npy` (numpy save). |
| Параметр `batch_size` у `encode()` — навіщо? | Більший batch → краща утилізація GPU/MPS → швидше обчислення. |
| Чому AL-стратегії потребують sentence embeddings? | Diversity-методи (BADGE, CoreSet) міряють відстань у embedding-просторі — без нього неможливі. |

## 📖 Ключова література
- **Reimers, N., & Gurevych, I. (2019)** "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks" — EMNLP. https://arxiv.org/abs/1908.10084
- **Wang, W. et al. (2020)** "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression" — NeurIPS. https://arxiv.org/abs/2002.10957

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чому SBERT, а не CLS-токен звичайного BERT?"
   **Як відповідати:** `[CLS]` без fine-tuning не оптимізований під семантичну схожість (тренувався на NSP). SBERT через Siamese contrastive loss будує простір, де cosine відображає семантику. Це підтверджено на STS-benchmark (~10-15 pp різниця). Для AL diversity-стратегій нам критично потрібна осмислена метрика.
2. **Питання комісії:** "Frozen чи fine-tuned ембедінги? Чому?"
   **Як відповідати:** Frozen — компроміс на користь швидкості: ембедінги рахуються один раз, AL-loop перетреновує лише легкий MLP. Fine-tuning SBERT на кожній ітерації AL коштував би годин, а виграш у якості — ~1-2 pp. Для PhD-демонстрації AL-переваги це непродуктивно. У `databricks-final/` обрано інший шлях — fine-tuned DistilBERT — це окремий експеримент для production-сценарію.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 02 (`02_tokens_word_embeddings.md`) — як з токенів отримуємо вектори; День 01 (`01_intro_sentiment_imdb.md`) — над яким текстом працюємо.
- 🔜 **Розвивається у:** День 04 (`04_distilbert_finetuning.md`) — альтернатива frozen SBERT; День 05 (`05_project_embeddings_cache.md`) — практичне обчислення кешу.
- 🎓 **PhD-зв'язок:** SBERT-простір — основа всіх AL-стратегій (BADGE, CoreSet). Без розуміння цього кроку defense-питання про diversity sampling не пройти.
