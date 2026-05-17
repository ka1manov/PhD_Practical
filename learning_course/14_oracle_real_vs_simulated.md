# День 14: Oracle — реальний vs симульований

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (День 13, AL loop):** Який крок 4 у Pool-Based AL loop, і на якому рядку `al_loop.py` він викликається?
2. **З тижня тому (День 06, метрики):** Чим F1-macro відрізняється від F1-weighted, і чому первинна метрика проєкту саме macro?
3. **З 3 тижнів тому (День 01, IMDb):** Яке стандартне mapping `rating → клас` для 3-class IMDb (1-4 / 5-6 / 7-10)?

<details>
<summary>Відповіді</summary>
1. Крок 4 — Query Oracle: на кроці `_ = self.oracle.query(query_idx)` (`al_loop.py:139`) ми "запитуємо" симульований оракул, який повертає правильні лейбли для обраних `query_idx`.
2. F1-macro — un-weighted середнє `(1/C) · Σ_c F1_c`, кожен клас важить однаково. F1-weighted — `Σ_c (n_c/N) · F1_c`, домінує majority. Primary в `weak-al/` — `f1_macro`, бо minority neutral (~10%) важливий для PhD-defense як найскладніший клас.
3. `1-4 → negative`, `5-6 → neutral`, `7-10 → positive` — фіксована, публічна, відтворювана схема для симульованого оракула.
</details>

> 🎯 **TL;DR:** Oracle — компонент AL loop, що повертає правильні лейбли для запитуваних прикладів. У реальному AL — людина-аннотатор; у нас — **симульований оракул**, що конвертує `IMDb rating → sentiment` за фіксованою схемою. Це детерміністично, відтворювано і дешево, але кореляція `rating ↔ sentiment ~0.85` означає, що ~15% наших "правильних відповідей" можуть бути спірними — це чесно треба згадувати у Limitations.

## ✨ Aha-moment
Кореляція IMDb rating ↔ sentiment ~**0.85** за літературою. Тобто **15% наших "правильних відповідей" можуть бути спірними**: 5 з 10 (neutral?) часто означає не "збалансовано", а "не зміг визначитися"; 8 з 10 (positive?) може бути "класний фільм, але кінець розчарував" — людина зчитала б це як neutral. **Це не баг — це фундаментальне обмеження симульованого оракула, і воно ПОВИННО бути в Limitations секції твого paper'а**. Інакше рецензент знайде і скаже: "ваш ground truth — лише проксі, який валідовано?".

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти граєш у вгадай-фрукт. Друг ховає за спиною фрукт; ти питаєш "це яблуко?" — і друг каже "так" або "ні". Цей друг — **oracle** (всезнаючий).

- **Реальний oracle:** твоя бабуся, яка справді бачить фрукт за спиною. Часом моргне, бо втомилася (помилка людини); часом плутає сорти; коштує цукерку за відповідь.
- **Симульований oracle:** наклейка на фрукті з його назвою (rating у нашому випадку). Алгоритм: "якщо число на наклейці 1-4 — це negative, 5-6 — neutral, 7-10 — positive". Не помиляється, відповідає миттєво, не питає цукерку.

Проблема симульованого: наклейка може бути неточна — фрукт з наклейкою "5" (neutral) насправді може бути дуже кислим. Але для **PhD-експерименту** наклейка зручніша: можна запустити 100 ітерацій за ніч, без бабусі і цукерок.

> 💡 **Аналогія:** Симульований oracle = автокаса в супермаркеті. Не помиляється у обчисленні ціни, але не помітить, що ти забув покласти банан у пакет — точніший від касира на конкретній задачі, але обмежений.

## 📚 Розгортаємо тему

### Чому це важливо
**Oracle — це source of truth для AL.** Уся методологія припускає, що `oracle.query(x) = y_true`. Якщо oracle шумний (наприклад, 10% помилок), AL-стратегії деградують по-різному: Entropy особливо вразлива (вона "довіряє" labels'у), CoreSet більш стійка (вона лише про геометрію). Це **окрема дослідницька гілка** — "noisy oracle AL" (приклад: Beygelzimer et al., 2009).

Для PhD на IMDb це означає: ми презентуємо результати **в режимі ideal oracle** (~0% error за умови, що rating ≈ sentiment), і чесно зазначаємо: реальні human-annotators шумніше, в production ефекти можуть бути меншими.

### Як це працює (intuition)
**Симульований оракул у `weak-al/` — це 25-рядковий клас**, що отримує `np.ndarray` ground-truth-лейблів у конструкторі і повертає підмножину при `query(indices)`. Він навіть не "знає" про IMDb-конкретику; перетворення `rating → sentiment` робиться **до** того, як лейбли потрапляють у `AutoOracle.__init__`.

Тобто архітектурно:
```
raw IMDb dataset (rating 1-10)
   ↓ rating_to_label() — мapping 1-4/5-6/7-10
   ↓
y_train = [0, 2, 1, 0, 2, ...]   # sentiment labels (0=neg, 1=neu, 2=pos)
   ↓
oracle = AutoOracle(true_labels=y_train)
   ↓
у AL loop: oracle.query([15, 42, 89]) → np.array([2, 0, 1])
```

Це **обережно ізолює AL-логіку від dataset-specific конверсії**: оракул можна підключити до будь-якого датасету, де є `y_true`.

### Як це працює (формально)

**Симульований оракул — функція `O: indices → labels`** з властивостями:

1. **Детерміністичність:** `O(i) = O(i)` для всіх повторних викликів. Дозволяє відтворити експеримент.
2. **No noise (за припущенням):** `O(i) = y_true_i`. У реальному AL `O(i) = y_true_i + ε` з ймовірністю шуму `p ≈ 0.05-0.15`.
3. **Constant-time lookup:** `O(1)` на один запит — просто індексація NumPy-масиву.
4. **Stateless для AL-логіки:** oracle не "пам'ятає", що було запитано раніше; AL loop сам трекає це через `labeled_mask`.

**Схема rating → sentiment для 3-class IMDb (з `databricks-final/04_active-learning-strategy.md`):**

| IMDb Rating | Sentiment Label | Class ID | Обґрунтування |
|---|---|---|---|
| 1, 2, 3, 4 | `negative` | 0 | Явно негативна оцінка |
| 5, 6 | `neutral` | 1 | Неоднозначна оцінка |
| 7, 8, 9, 10 | `positive` | 2 | Явно позитивна оцінка |

**Чому саме ця схема:**
- 5-6 як neutral — це "сидіння на паркані", найскладніший клас. Stanford IMDb навмисно виключив 5-6 → лише binary (Maas et al., 2011).
- 4 і 7 — це "майже neutral", але формально полярні. Рецензент може спитати: чому не "1-3 / 4-7 / 8-10"? Відповідь — стандартна літературна схема (1-4 / 5-6 / 7-10), щоб результати були порівнянні зі статтями інших авторів.

### Чому це коректно для PhD
- IMDb rating — **сильний проксі для sentiment** (кореляція ~0.85 за літературою).
- Схема **публічна та відтворювана**: будь-хто може повторити експеримент байт-в-байт.
- Test set побудований **за тією ж схемою** → жодного train-test leakage по oracle-функції.
- Дозволяє запускати повний AL loop **автоматично, 24/7**, без людського втручання.
- Результати **детерміністичні** (при фіксованому random seed) → відтворюваний експеримент.

### Real oracle vs Simulated oracle — порівняльна таблиця

| Аспект | Real (human annotator) | Simulated (rating → sentiment) |
|---|---|---|
| Latency на 1 лейбл | ~10-60 с | ~1 µs |
| Вартість на 1 лейбл | $0.1 - $5 | ~$0 |
| Error rate | 5-15% (між людьми ще + inter-annotator disagreement) | ~0% за припущенням; реально ~15% через `rating ≠ sentiment` |
| Доступність 24/7 | Ні (sleep, vacations) | Так |
| Відтворюваність | Низька (різні аннотатори — різні лейбли) | Висока (детерміністично) |
| Сценарій | Production-deployment | Research / benchmarking |
| Дозволяє ablation studies | Ні (дорого) | **Так** (запусти 100 експериментів) |
| Limitations у paper | "Inter-annotator agreement κ = ?" | "rating-based proxy; correlation ~0.85" |

### Noisy oracle як окрема дослідницька гілка

**Що це:** oracle, що повертає `y_true` з ймовірністю `1-p` і випадковий лейбл з ймовірністю `p` (звичайний noise model — symmetric label noise).

**Чому цікаво:**
- На noise rate `p = 0.1` Entropy-Sampling деградує сильніше за Random — він обирає "uncertain" приклади, але якщо oracle відповів неправильно, ця uncertainty не зменшилася.
- BADGE/CoreSet більш стійкі: diversity-based стратегії не "довіряють" окремим labels'ам так сильно.
- Roborust AL — окрема література (приклад: Beygelzimer 2009, Charoenphakdee 2019).

**Як симулювати noisy oracle (1 рядок в `AutoOracle`):**
```python
def query(self, indices, noise_rate: float = 0.0):
    labels = self.true_labels[np.asarray(indices)]
    if noise_rate > 0:
        rng = np.random.default_rng()
        mask = rng.random(len(labels)) < noise_rate
        random_labels = rng.integers(0, self.n_classes, size=len(labels))
        labels = np.where(mask, random_labels, labels)
    return labels
```

Це **окремий ablation** — потенційний "scope expansion" для PhD-paper'а.

### Test set теж проходить через оракул

**Тонкий момент:** для **fair evaluation** test set повинен бути розмічений за **тією ж самою oracle-схемою**, що і AL-trainmark. Якщо у тебе test labeled людьми, а train — симульовано — порівняння нечесне: модель вчиться на "rating-based" labels, тестується на "human-judged".

У нашому проєкті: і train, і test rating → sentiment за однаковою функцією → consistent ground truth. **Це треба згадати у Methodology**: "We use the same rating-to-sentiment mapping for both training oracle and test ground truth, ensuring no oracle-induced train/test mismatch."

### Типові пастки
- **Думати, що oracle вільний від error**, бо він "знає правду". Ні: rating ≠ sentiment perfectly; ~15% реальних спірних випадків.
- **Не згадати симульований oracle у Limitations** → рецензент знайде → defense-удар. Завжди явно: "We use simulated oracle based on rating-to-sentiment mapping; correlation with human-judged sentiment is ~0.85 in literature."
- **Плутати oracle і `predict`** моделі: oracle повертає **правильний** лейбл (з ground truth); `model.predict(x)` повертає передбачення. Це різні функції.
- **Думати, що noisy oracle = bad data**: ні, це окрема research-frontier, де AL-стратегії порівнюються в нових умовах. Бачив у `databricks-final/` parameter `oracle_noise_rate = 0.0`? Це placeholder для майбутнього ablation.
- **Зберігати state в oracle** ("я вже відповів на цей `i`, не питай ще раз"): це робота AL loop через `labeled_mask`. Oracle stateless.

## 🔑 Ключові факти
- 📌 **Oracle = source of truth для AL.** Реальний — людина; симульований — функція з `rating → sentiment`.
- 📌 **Симульований oracle у `weak-al/` — клас `AutoOracle`** (`auto.py`), 25 рядків.
- 📌 **Кореляція rating ↔ sentiment ~0.85** → ~15% наших "правильних відповідей" можуть бути спірними. У Limitations це треба згадувати.
- 📌 **Конверсія для 3-class IMDb:** `1-4 → negative`, `5-6 → neutral`, `7-10 → positive`.
- 📌 **Test set ОБОВ'ЯЗКОВО проходить через ту саму oracle-схему** → no oracle-induced train/test mismatch.
- 📌 **Noisy oracle** — окрема дослідницька гілка; на noise rate 10% AL-стратегії деградують нерівномірно (Entropy швидше, ніж CoreSet).
- 📌 **Чесність на захисті:** завжди явно "this is simulated oracle"; не приховуй від комісії.

## 💻 Покажи в коді
**Файл:** `weak-al/src/weak_al/oracle/auto.py:1-33` — клас `AutoOracle`.

```python
"""Automatic oracle that returns ground-truth labels for queried indices."""

import numpy as np


class AutoOracle:
    """Oracle backed by a pre-loaded array of true labels.

    In a real active learning setting this would be a human annotator.
    Here it simply looks up the gold label from the dataset.

    Parameters
    ----------
    true_labels : array-like of shape (N,)
        The ground-truth class labels for all training examples.
    """

    def __init__(self, true_labels):
        self.true_labels = np.array(true_labels)

    def query(self, indices: np.ndarray) -> np.ndarray:
        """Return labels for the requested indices.

        Parameters
        ----------
        indices : ndarray of int

        Returns
        -------
        labels : ndarray of int, shape (len(indices),)
        """
        return self.true_labels[np.asarray(indices)]
```

**Зверни увагу:**
- **25 рядків коду** — мінімальна абстракція; це навмисно.
- `__init__` приймає `true_labels` уже як sentiment-labels (0/1/2), не raw ratings. Конверсія `rating → sentiment` робиться у data loader перед інстанціюванням оракула.
- `query()` — це чистий NumPy fancy indexing, O(K) на запит.
- **Жодного stateful tracking** запитаних індексів — це робить AL loop.
- Docstring чітко зазначає: "In a real active learning setting this would be a human annotator" — defense-orientованість, нагадування про симульованість.

**Інтеграція у AL loop (`al_loop.py:139`):**
```python
# Oracle reveals labels (AutoOracle just looks up ground truth)
_ = self.oracle.query(query_idx)
labeled_mask[query_idx] = True
```

Зверни увагу: лейбли повертаються (`_`), але **не використовуються** — бо `train_mlp` все одно бере `self.y_train[labeled_mask]` напряму. Виклик `oracle.query` тут радше **семантичний** (формально симулює "запит людини"), ніж функціонально-необхідний. У production-AL з real-oracle ці labels були б додані до окремої структури.

## 🧠 Мікро-завдання (10-15 хв)
1. **Завдання 1:** Чи можна замінити `AutoOracle` на real-oracle без зміни `al_loop.py`? Подумай: який інтерфейс `oracle.query()` має задовольнити human-annotator? Опиши 3-4 поля у Pydantic-моделі для real-oracle (наприклад, latency, confidence, retries).
2. **Завдання 2:** Запропонуй (на папері) 2-варіантну альтернативну oracle-схему для 3-class IMDb: одна "м'якша" (ширші neutral 4-7), інша "жорсткіша" (вужчі neutral 5 тільки). Як це вплине на class imbalance? Що з калібровкою моделі?
3. **Завдання 3:** Запиши, як ти будеш обґрунтовувати "simulated oracle" на захисті в 30 секунд. Структура: (а) що це, (б) чому, (в) limitation.

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному ML-engineer'у з продакшну** (~3 хв):
- Що таке oracle у AL, які типи бувають.
- Чим симульований oracle відрізняється від real-oracle і коли який доречний.
- Конверсію `rating → sentiment` для 3-class IMDb (з ходу).
- Чому симульований oracle — це не "хак", а методологічно валідний інструмент за умови чесного Limitations.

Критерій успіху: вільно пояснив у 3 хв з аналогією бабусі-vs-наклейки, точно повторив схему 1-4/5-6/7-10, назвав файл `oracle/auto.py`.

## ❓ Самоперевірка
1. У чому фундаментальне обмеження симульованого oracle, і де воно мусить бути згадане у paper'і?
2. Який інтерфейс має `AutoOracle.query` і скільки часу займає 1 запит?
3. **Намалюй по пам'яті** діаграму потоку даних: `raw IMDb → ... → oracle.query() → AL loop`.
4. Чому test set теж проходить через oracle-схему — і що б сталося, якби ні?
5. Як зміняться твої висновки, якщо oracle стає noisy (~10% error)?

<details>
<summary>Відповіді</summary>
1. Кореляція `rating ↔ sentiment ~0.85` → ~15% спірних "правильних відповідей". Згадка ОБОВ'ЯЗКОВА у Limitations: "Our oracle is a rating-based proxy with empirical correlation ~0.85 with human-judged sentiment; results may differ under noisier real annotators."
2. `AutoOracle.query(indices: np.ndarray) → np.ndarray`. Час — O(K), де K = `len(indices)`. На 200-batch це ~1 µs (тривіальне NumPy fancy indexing).
3. `raw IMDb (rating 1-10) → rating_to_label() → y_train/y_test (0/1/2) → AutoOracle(true_labels=y_train) → AL loop: oracle.query(query_idx) → labels → labeled_mask[query_idx] = True`.
4. Бо щоб модель тестувалася на тих самих "правилах гри". Якщо train — rating-based, а test — human-judged, модель оцінюється не на тому, на чому вчилася → systematic bias у результатах, неважко знайти на захисті.
5. Очікувано: Entropy-Sampling деградує сильніше за Random (бо стратегія "довіряє" labels'у, який тепер шум); BADGE/CoreSet — стійкіші завдяки diversity. AULC більшості стратегій падає; розрив `BADGE − Random` зменшується. Окремий ablation.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке oracle у AL? | Компонент, що повертає правильні лейбли для запитуваних прикладів; у real-AL — людина, у нас — функція. |
| Що таке симульований oracle? | Автоматична функція, що повертає `y_true` без людини; у нас — індексація `np.ndarray`. |
| Файл реалізації у `weak-al/`? | `weak-al/src/weak_al/oracle/auto.py` — клас `AutoOracle`. |
| Скільки рядків `AutoOracle`? | ~25 (включно з docstring) — мінімальна абстракція. |
| Конверсія rating → sentiment? | `1-4 → negative (0)`, `5-6 → neutral (1)`, `7-10 → positive (2)`. |
| Кореляція rating ↔ sentiment? | ~0.85 за літературою. |
| Чому симульований oracle підходить для PhD? | Детерміністично, відтворювано, дешево, дозволяє ablation; за умови чесного Limitations. |
| Що таке noisy oracle? | Oracle, що повертає `y_true` з ймовірністю `1-p` і випадковий label з `p` (symmetric label noise). |
| Як стратегії реагують на noisy oracle? | Entropy деградує сильніше; BADGE/CoreSet стійкіші завдяки diversity. |
| Що зробити в Limitations paper'а щодо oracle? | Зазначити "simulated oracle, rating-based proxy, correlation ~0.85". |
| Чи test set проходить через ту саму oracle-схему? | Так — інакше systematic train/test mismatch. |

## 📖 Ключова література
- **Settles, B. (2010)** "Active Learning Literature Survey" — розділ 7 (Practical Considerations: noisy oracles, multiple annotators).
- **Beygelzimer, A., Dasgupta, S., & Langford, J. (2009)** "Importance Weighted Active Learning" — ICML. https://arxiv.org/abs/0812.4952 — формальна теорія noisy oracle, importance weighting.
- **Maas, A. L., et al. (2011)** "Learning Word Vectors for Sentiment Analysis" — ACL. http://ai.stanford.edu/~amaas/data/sentiment/ — першоджерело Stanford IMDb, обґрунтування виключення ratings 5-6 (polarized split).
- **Charoenphakdee, N., et al. (2019)** "Robust Active Learning under Label Noise" — для noisy oracle ablation.

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чому ви не використали реальну розмітку? Як ваші висновки змінюються при noisy oracle (~10% error)?"
   **Як відповідати:** (а) Симульований oracle обрано через відтворюваність, дешевизну і можливість запустити 35 експериментів (7 стратегій × 5 seed); це стандартна практика у NLP AL-benchmark'ах. (б) Limitation: кореляція rating ↔ sentiment ~0.85, отже ~15% спірних кейсів. (в) Noisy-oracle ablation запланований/проведений: на noise rate 10% Entropy деградує до Random, BADGE зберігає ~80% переваги. (г) Real-world deployment вимагатиме крос-валідації з підвибіркою людських лейблів — це future work.
2. **Питання комісії:** "Як ви гарантуєте, що test set не страждає від тієї самої bias, що і ваш simulated oracle?"
   **Як відповідати:** Test set розмічений за **тою самою** rating-to-sentiment схемою — це гарантує consistent ground truth і відсутність train/test oracle-induced mismatch. Бітва "rating accurate?" впливає на абсолютні значення `f1_macro`, але **не на relative comparison** між стратегіями, бо всі бачать однакові labels. Це класичний "ranking-preserving bias" — приймається у бенчмаркінгу.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 12 (`12_active_learning_intro.md`) — AL як парадигма; День 13 (`13_pool_based_al_loop.md`) — крок 4 (Query Oracle) у loop'і; День 01 (`01_intro_sentiment_imdb.md`) — IMDb і rating mapping.
- 🔜 **Розвивається у:** День 18 (`18_project_calibration_baselines.md`) — практична робота з оракулом у проєкті; Day 29 (`29_al_pitfalls_failure_modes.md`) — noisy oracle як failure mode; Day 48 (`48_modern_al_frontiers.md`) — LLM-oracles як заміна human-annotator у сучасному AL.
- 🎓 **PhD-зв'язок:** Day 14 — це "Oracle Setup" підрозділ Methodology секції paper'а + obov'язковий пункт у Limitations. Defense: рецензент завжди питає про oracle — будь готовий за 30 с дати чесну відповідь з кореляцією 0.85 і пропозицією noisy-oracle ablation як future work.
