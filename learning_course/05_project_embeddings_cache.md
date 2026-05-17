# День 05 [🛠 ПРОЄКТНИЙ]: Embeddings cache на IMDb

## 🧠 Recall warmup (5 хв)
1. Скільки прикладів у Stanford IMDB train + test (День 01)?
2. На скільки токенів BERT-токенізатор розбиває слово `"unhappily"` (День 02)?
3. Яка розмірність ембедінгу `all-MiniLM-L6-v2` (День 03)?
4. Чому в `weak-al/` ми НЕ fine-tune SBERT, а в `databricks-final/` — fine-tune DistilBERT (День 04)?

<details>
<summary>Відповіді</summary>
1. 50 000 (25K train + 25K test, binary).
2. ~3 токени: `['un', '##hap', '##pily']` (WordPiece subword).
3. 384.
4. `weak-al/`: швидкі AL-ітерації — ембедінги рахуються 1 раз, MLP перетреновується дешево. `databricks-final/`: виробничий сценарій з фіксованим датасетом, де якість важливіша за швидкість багатьох ітерацій.
</details>

## 🎯 Ціль дня
Згенерувати SBERT-ембедінги для IMDb (train + test), переконатися, що кеш-механізм у `weak-al/` працює, проінспектувати `.npy` файл (shape, dtype, статистика), виміряти час обчислення. У кінці — невеликий експеримент: pairwise cosine similarity на 10 випадкових рецензіях.

## ⏱ Час
~90-120 хв (з обчисленням ембедінгів; перший запуск довший — ~2-5 хв на M1 Pro / ~10 хв на CPU).

## 📋 Передумови
- Пройдено Дні 01-04 (IMDb, токени, SBERT, DistilBERT).
- Активоване середовище `.venv` у репозиторії.
- Встановлено `weak-al/` як editable: `cd weak-al && pip install -e .`.
- Перевірено, що тести проходять: `pytest tests/ -v`.
- Достатньо місця на диску (~80 MB на повний IMDb-кеш).

## 🛠 План дій

### Крок 1: Перевірка стану кешу (5 хв)
- [ ] Перевір, чи є вже згенеровані ембедінги:
```bash
ls -lh /Users/kostiantyn.minkov/PycharmProjects/PhD_Practical/weak-al/data/cache/ 2>/dev/null || echo "Cache directory empty or absent"
```
- [ ] Якщо `imdb_train.npy` і `imdb_test.npy` уже є — переходь до Кроку 3 (інспекція).
- [ ] Якщо нема — переходь до Кроку 2 (обчислення).

### Крок 2: Обчислення ембедінгів (5-15 хв на M1/MPS, ~30 хв на CPU)
- [ ] Створи й запусти короткий скрипт:
```python
# experiments/day05_embeddings.py
from pathlib import Path
import time
from weak_al.data.loaders import load_imdb
from weak_al.data.embeddings import compute_embeddings

CACHE_DIR = Path("weak-al/data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

train_texts, train_labels, test_texts, test_labels = load_imdb()
print(f"Train: {len(train_texts)}, Test: {len(test_texts)}")

t0 = time.time()
emb_train = compute_embeddings(train_texts, CACHE_DIR / "imdb_train.npy")
print(f"Train embeddings: {emb_train.shape} in {time.time()-t0:.1f}s")

t0 = time.time()
emb_test = compute_embeddings(test_texts, CACHE_DIR / "imdb_test.npy")
print(f"Test  embeddings: {emb_test.shape} in {time.time()-t0:.1f}s")
```
- [ ] Запиши **час** обчислення в `📝 Журнал` нижче.
- [ ] Запиши **shape** обох масивів.

### Крок 3: Інспекція `.npy` файлу (15 хв)
- [ ] Завантаж і перевір базові статистики:
```python
import numpy as np

emb = np.load("weak-al/data/cache/imdb_train.npy")
print(f"shape    : {emb.shape}")          # (25000, 384)
print(f"dtype    : {emb.dtype}")          # float32
print(f"mean     : {emb.mean():.4f}")
print(f"std      : {emb.std():.4f}")
print(f"min, max : {emb.min():.4f}, {emb.max():.4f}")
print(f"size MB  : {emb.nbytes / 1024**2:.1f}")
```
- [ ] Перевір, що `shape == (25000, 384)` для train і `(25000, 384)` для test.
- [ ] Запиши, який dtype (`float32` чи `float64`?), розмір файлу (МБ).
- [ ] Поміркуй: чому розмір саме такий? `25000 × 384 × 4 байти ≈ 38 МБ`.

### Крок 4: Експеримент — pairwise cosine similarity (30 хв)
- [ ] Візьми 10 випадкових індексів з train; обчисли cosine similarity для всіх 10×10 пар:
```python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

rng = np.random.default_rng(42)
idx = rng.choice(len(emb), size=10, replace=False)
sub = emb[idx]                                 # (10, 384)
sim = cosine_similarity(sub)                   # (10, 10)
print(np.round(sim, 2))
```
- [ ] Знайди **пару з найвищою** і **пару з найнижчою** similarity:
```python
# виключаємо діагональ
sim_flat = sim.copy()
np.fill_diagonal(sim_flat, -np.inf)
i, j = np.unravel_index(sim_flat.argmax(), sim_flat.shape)
print(f"Most similar pair: idx={idx[i]}, idx={idx[j]}, sim={sim[i,j]:.3f}")
print("---")
print(train_texts[idx[i]][:300])
print("---")
print(train_texts[idx[j]][:300])
```
- [ ] Прочитай обидві рецензії з найвищою similarity — чи дійсно вони про подібне (тема/настрій)?
- [ ] Те саме для найнижчої. Запиши в журнал свою інтерпретацію.

## 📝 Журнал спостережень
```
Дата: ____
Час обчислення train (25K) на ____ (MPS/CPU/CUDA): ____ с
Час обчислення test  (25K) на ____ (MPS/CPU/CUDA): ____ с
shape train: ____
shape test : ____
dtype: ____ (очікую float32)
розмір файлу train .npy: ____ МБ
mean / std ембедінгів: ____ / ____
Найвища cosine у моїх 10 рецензій: ____ (між якими лейблами? обидві pos / обидві neg / змішано?)
Найнижча cosine: ____ (між якими лейблами?)
Що несподівано: ____
Що зрозумів краще: ____
Питання, що залишились: ____
```

## 🎓 PhD-зв'язок
Ці закешовані ембедінги — **фундамент усіх AL-стратегій** у `weak-al/`:
- **BADGE** буде брати ці 384-dim вектори і будувати gradient-embeddings для k-means++.
- **CoreSet** працюватиме безпосередньо в цьому просторі (k-Center greedy).
- **Diversity-плагіни** до Uncertainty-стратегій теж використовують ці ж ембедінги.

Коли у defense-комісія спитає "як ваш pipeline масштабується?" — відповідь починається з: "ми обчислюємо SBERT-ембедінги *один раз* і кешуємо їх; AL-loop потім працює лінійно по N. Це робить можливим швидке порівняння 7 AL-стратегій × 5 seed'ів = 35 експериментів за день на одному GPU".

Цей проєктний день також тренує дві важливі для PhD-навички:
1. **Вимірювати замість здогадуватися** — `time.time()`, `.nbytes`, `.shape`. Захист стоїть на конкретних числах.
2. **Перевіряти семантику емпірично** — pairwise cosine на 10 прикладах дає інтуїцію, чи embedding-простір осмислений.

## ❓ Контрольні питання після проєкту
1. Яка точна розмірність кешованих ембедінгів IMDb train (і чому саме така)?
2. Скільки місця на диску займає `imdb_train.npy` і чому така цифра?
3. Якщо запустити `compute_embeddings()` другий раз з тим самим `cache_path` — що станеться (і скільки часу займе)?
4. Чому ми кешуємо ембедінги, а не перераховуємо щоразу?
5. Що означає, якщо два рецензії мають cosine similarity ≈ 0.95 — чи обов'язково в них однаковий sentiment? Поясни.
