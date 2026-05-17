# День 20: Uncertainty Sampling — Least Confidence + Margin

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (День 19, REVIEW-2):** перерахуй 5 концептів Phase 3a (calibration → math → AL → oracle → baselines) і яка з них критичніша саме для uncertainty-based стратегій.
2. **З тижня тому (День 13, AL loop):** на якому з 5 кроків Pool-Based loop "вмикається" стратегія, і що саме вона повертає?
3. **З 3 тижнів тому (День 09, calibration):** чому без `temperature scaling` уncertainty-based AL деградує до Random?

<details>
<summary>Відповіді</summary>
1. ECE/temperature scaling; Shannon's entropy і k-means++; pool-based loop і cold-start retraining; симульований оракул (rating→sentiment); strong baselines (SBERT+LogReg). Найкритичніша — калібровка: без неї `max p(y|x)` стає шумом.
2. Крок 2 (Score Pool). Повертає `indices: np.ndarray[int]` довжиною `batch_size` — індекси у `X_pool` для запиту оракулу.
3. Over-confident модель видає `[0.99, 0.005, 0.005]` майже на все → `1 - max p` ≈ 0.01 для всіх → ранжування за uncertainty стає випадковим.
</details>

> 🎯 **TL;DR:** Least Confidence запитує "наскільки модель невпевнена у своїй найкращій відповіді?" (`score = 1 - max_y p(y|x)`); Margin запитує "наскільки модель плутається між топ-2 кандидатами?" (`score = -(p_1 - p_2)`). На бінарному вони математично еквівалентні; на 3+ класах Margin зазвичай дещо кращий, бо явно ловить "конкуренцію двох гіпотез", тоді як LC бачить лише топ-1.

## ✨ Aha-moment
Уяви 3-class модель видає `[0.40, 0.30, 0.30]`. **LC** бачить: "max=0.40 — низька, треба запитати". **Margin** бачить: "0.40 vs 0.30 = розрив 0.10 — між топ-1 і топ-2 майже немає різниці, ще цікавіше". А тепер інший приклад: `[0.40, 0.55, 0.05]`. LC: "max=0.55, помірна uncertainty". Margin: "0.55 - 0.40 = 0.15 — ще менший розрив, важливіший приклад!". На таких "плутаних топ-двох" Margin реально б'є LC на multi-class — у нашому `weak-al/` на AGNews (4 класи) Margin дає AULC=0.807 проти LC=0.789.

## 🧒 Пояснення «як для 10-річного»

Уяви учня, що складає тест. Маємо два питання:

**Питання A:** "Ти впевнений у відповіді?" — учень каже: "ну, на 40% впевнений, бо більше нічого не знаю" (`max p = 0.40`).
**Питання B:** "Ти плутаєшся між двома варіантами?" — учень каже: "так, варіант 1 — 40%, варіант 2 — 30%, дуже близько" (`margin = 0.10`).

Перший підхід — **Least Confidence** — питає лише "наскільки ти впевнений у своєму найкращому варіанті". Другий — **Margin** — питає "наскільки ти плутаєшся між двома топ-варіантами". На бінарному тесті (тільки два варіанти A vs B) ці два питання еквівалентні — бо коли `p(A)=0.6, p(B)=0.4`, то `max=0.6` і `margin=0.2`, обидві метрики дають однаковий рейтинг. Але на тесті з 4 варіантами (AGNews: World/Sports/Business/Sci-Tech) — Margin бачить мікро-боротьбу між топ-2, а LC втрачає цю інформацію.

> 💡 **Аналогія:** LC = "якщо я не впевнений у своїй відповіді — вчи мене". Margin = "якщо я плутаюся між двома варіантами — вчи мене". Друге трохи розумніше, коли варіантів багато.

## 📚 Розгортаємо тему

### Чому це важливо
**Uncertainty Sampling — найстарша і найпопулярніша родина AL-стратегій.** LC і Margin — два її найпростіші представники. Якщо твоя складніша стратегія (BADGE, BALD, CoreSet) не б'є **Margin** — це сигнал, що твоя реалізація має баг або задача недостатньо складна для diversity-based методів.

У PhD-paper'і Margin — це твоя "цінова межа": нижче неї не варто публікувати, бо рецензент скаже "ти не довів, що твоя складна штука потрібна — простий Margin дає той же результат".

### Як це працює (intuition)

Обидві стратегії — однопрохідні (`O(|U| · C)` на ітерацію), не потребують додаткової інфраструктури окрім каліброваної `predict_proba`. Алгоритм:

1. Зробити forward pass на всьому unlabeled pool: `probs = predict_proba(model, X_pool[unlabeled])`, форма `(M, C)`.
2. Порахувати score для кожного прикладу:
   - **LC:** `score_i = 1 - max_c p(c|x_i)`.
   - **Margin:** `score_i = 1 - (p_1 - p_2)`, де `p_1 >= p_2` — топ-2 ймовірності.
3. Взяти `top-batch_size` за спаданням score.

Чим **вищий** score → тим **менш впевнена** модель → тим **кориснішим** є приклад для оракулу.

### Як це працює (формально)

**Least Confidence:**

```
x* = argmin_{x ∈ U} max_y p(y|x)
   = argmax_{x ∈ U} (1 - max_y p(y|x))
```

Інтерпретація: ми хочемо приклад, для якого "найкраща відповідь моделі — найгірша" — тобто навіть топ-1 ймовірність низька.

**Margin Sampling:**

```
x* = argmin_{x ∈ U} (p(y_1|x) - p(y_2|x))
```

де `y_1, y_2` — топ-1 і топ-2 класи за ймовірністю. Це **прямий аналог відстані до гіперплощини рішення** в SVM-літературі.

**Еквівалентність на binary (C=2):**

При `C=2` маємо `p_1 + p_2 = 1` і `p_1 ≥ p_2`. Тоді:
- `LC = 1 - p_1`
- `Margin = 1 - (p_1 - p_2) = 1 - (p_1 - (1 - p_1)) = 2 - 2·p_1 = 2·LC`

→ обидві метрики є монотонними функціями від `p_1`, тому ранжують приклади **ідентично**. Емпірично у `weak-al/` на IMDb (2-class) обидві дають AULC=0.7049 — копія один-в-один.

**Різниця на C ≥ 3:**

LC бачить лише `p_1`. Margin враховує `p_1 - p_2`. Розглянемо два приклади на 3-class:
- A: `[0.40, 0.30, 0.30]` → `LC = 0.60`, `Margin_score = 0.90` (margin=0.10).
- B: `[0.45, 0.40, 0.15]` → `LC = 0.55`, `Margin_score = 0.95` (margin=0.05).

LC обрав би A (більший `1-p_1`). Margin обрав би B (менший розрив топ-2). На практиці B часто корисніший, бо саме там модель ось-ось переплутає `y_1` з `y_2`.

### Типові пастки
- **Запускати на некаліброваній моделі.** Без `temperature scaling` (Day 09) топ-1 ймовірності концентруються близько 1.0 → ранжування шумне → стратегія деградує до Random.
- **Думати, що LC≠Margin завжди.** На binary IMDb (наш сценарій після `1-4/5-6/7-10` мапінгу — 3-class, але приклади 5-6 можуть бути малими) обидві ідентичні. Перевірити можна простим юніт-тестом.
- **Ігнорувати diversity.** LC/Margin не уникають redundancy: 200 обраних прикладів можуть бути всі з однієї "сірої зони" feature space. На бюджеті >500 це призводить до плато. Лікується BADGE/CoreSet.
- **Брати batch_size=1 ("pure sequential")** — теоретично оптимально, але економічно неможливо: 5000 ітерацій × retraining = тижні GPU.
- **Не зберігати `seed` у `np.random` для tie-breaking.** Якщо багато прикладів мають однаковий score (наприклад, всі `1.0` для надмірно over-confident моделі) — `argsort` стає непередбачуваним. У `weak-al/` ми додаємо `seed + int(labeled_mask.sum())` як rng-state.

## 🔑 Ключові факти
- 📌 **LC формула:** `score_i = 1 - max_c p(c|x_i)`; argmax по score = topK.
- 📌 **Margin формула:** `score_i = 1 - (p_top1 - p_top2)`; чим менший margin — тим вищий score.
- 📌 **На binary (C=2) LC і Margin математично еквівалентні** — обидві монотонні функції від `p_1`.
- 📌 **На C ≥ 3 Margin зазвичай кращий за LC** — бачить "конкуренцію топ-2", а не лише топ-1.
- 📌 **Обидві потребують каліброваної моделі** (Day 09 — temperature scaling).
- 📌 **Обидві ігнорують diversity** — redundancy всередині батча не контролюється.
- 📌 **Складність:** `O(|U| · C)` на ітерацію — найдешевша родина AL-стратегій.

## 💻 Покажи в коді

**Файл:** `weak-al/src/weak_al/al_strategies/uncertainty.py`

`LeastConfidence.query(...)` (рядки 20-31):

```python
class LeastConfidence(BaseStrategy):
    """Least Confidence: query examples where max predicted probability is lowest.

    Score_i = 1 - max_c p(c | x_i).
    """

    def query(self, X_pool, labeled_mask, model, **kwargs):
        unlabeled = self._unlabeled_indices(labeled_mask)
        probs = predict_proba(model, X_pool[unlabeled])   # (M, C)
        scores = 1.0 - probs.max(axis=1)                  # (M,)
        top_k = np.argsort(scores)[::-1][: self.batch_size]
        return unlabeled[top_k]
```

Чотири значимі рядки: forward pass на unlabeled (рядок 28), `1 - max` per приклад (29), `argsort ↓` для top-K (30), повернути глобальні індекси (31).

`MarginSampling.query(...)` (рядки 34-47):

```python
class MarginSampling(BaseStrategy):
    """Margin Sampling: query examples where the margin between top-2 classes is smallest.

    Score_i = 1 - (p_1 - p_2)  where p_1 >= p_2 are the top two probabilities.
    """

    def query(self, X_pool, labeled_mask, model, **kwargs):
        unlabeled = self._unlabeled_indices(labeled_mask)
        probs = predict_proba(model, X_pool[unlabeled])   # (M, C)
        sorted_probs = np.sort(probs, axis=1)[:, ::-1]    # descending
        margin = sorted_probs[:, 0] - sorted_probs[:, 1]
        scores = 1.0 - margin                             # higher = smaller margin
        top_k = np.argsort(scores)[::-1][: self.batch_size]
        return unlabeled[top_k]
```

Зверни увагу: `np.sort(...)[..., ::-1]` сортує спадно (`p_1 ≥ p_2 ≥ ...`), потім беремо різницю топ-2. `predict_proba` (з `models/mlp.py`) **уже включає softmax** — це інваріант, без якого формули зламаються.

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Дано `probs = np.array([[0.4, 0.3, 0.3], [0.6, 0.2, 0.2], [0.5, 0.45, 0.05]])`. Порахуй вручну LC- і Margin-scores для трьох рядків. Який приклад LC обрала б першим? Margin?
2. **Завдання 2.** Напиши юніт-тест, що показує: на `probs.shape = (1000, 2)` (синтетичний binary випадок) LC- і Margin-top-100 індекси збігаються **точно** як множини. Підказка: `np.array_equal(np.sort(idx_lc), np.sort(idx_margin))`.
3. **Завдання 3.** Згенеруй `probs = np.random.dirichlet([1,1,1], size=10000)` (uniform на симплексі 3-class). Порахуй кореляцію Spearman між LC-score і Margin-score. Чим вона відрізняється від 1.0 і чому?

<details>
<summary>Відповіді</summary>
1. LC = `[1-0.4, 1-0.6, 1-0.5] = [0.6, 0.4, 0.5]` → перший приклад має максимальний LC-score, LC обрала б його. Margin = `1 - (p1-p2) = [1-0.1, 1-0.4, 1-0.05] = [0.9, 0.6, 0.95]` → третій має максимальний score, Margin обрала б його (саме той з близькими 0.5 і 0.45).
2. Якщо `probs` має `C=2`, то `max p = p_1 = max(p[:,0], p[:,1])` і `p_2 = 1 - p_1`. LC-score = `1 - p_1`, Margin-score = `1 - (p_1 - (1-p_1)) = 2 - 2·p_1 = 2·LC`. Top-K за спаданням ідентичні. Тест pass.
3. Spearman ~0.96-0.98, але не рівно 1.0. Причина: LC залежить тільки від `p_1`, Margin — від `p_1 - p_2`. На прикладах із низькою `p_1` але "плоским хвостом" (`p_2 ≈ p_3`) LC ранжує високо, а Margin — нижче. Це і є практична різниця методів.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному junior-data-scientist** (~2 хв):
- У чому конкретна різниця між LC і Margin (з формулами)?
- Чому на binary вони еквівалентні?
- Який вибрати на 3-class та чому?

Критерій успіху: пишеш формули з пам'яті, наводиш числовий приклад `[0.4, 0.3, 0.3]` і чітко кажеш, чому Margin "бачить" більше.

## ❓ Самоперевірка
1. Сформулюй LC-score formula.
2. Сформулюй Margin-score formula.
3. **Намалюй по пам'яті** 2D-симплекс для 3-class і відміть, які регіони обрала б LC (high score) і які — Margin. Де регіони відрізняються?
4. Доведи (1-2 рядки): на binary LC і Margin ранжують ідентично.
5. У `weak-al/` файлі `al_strategies/uncertainty.py` — скільки рядків займає `query`-метод `MarginSampling`? Які 4 операції він виконує?

<details>
<summary>Відповіді</summary>
1. `score_i = 1 - max_c p(c|x_i)`.
2. `score_i = 1 - (p_top1 - p_top2)`, де `p_top1 ≥ p_top2` — топ-2 ймовірності.
3. LC обирає весь регіон близько центру симплекса (всі `p_i ≈ 1/3`). Margin обирає смуги вздовж кожного з трьох ребер симплекса (`p_1 ≈ p_2`, незалежно від `p_3`). Перетин — центр; різниця — ребра/кути.
4. На binary `p_1 + p_2 = 1, p_1 ≥ p_2`. LC = `1 - p_1`; Margin = `1 - (p_1 - (1-p_1)) = 2 - 2·p_1 = 2·LC`. Обидві монотонні відносно `p_1` → ідентичне ранжування.
5. ~8 рядків (40-47). Операції: (1) `unlabeled = _unlabeled_indices`; (2) `probs = predict_proba(...)`; (3) `sorted_probs = np.sort(...)[:, ::-1]` + різниця топ-2; (4) `argsort` ↓ + повернути `unlabeled[top_k]`.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Формула Least Confidence? | `score_i = 1 - max_c p(c|x_i)`; argmax score → top-K. |
| Формула Margin Sampling? | `score_i = 1 - (p_top1 - p_top2)`, p_top сортовані спадно. |
| Чому на C=2 LC ≡ Margin? | `Margin = 2·LC` (моноtonna функція від `p_1`) → ідентичне ранжування. |
| Чому Margin часто кращий за LC на multi-class? | Бачить "конкуренцію топ-2", а LC — лише топ-1. На `[0.4, 0.3, 0.3]` vs `[0.45, 0.40, 0.15]` Margin обере другий. |
| Складність LC/Margin? | `O(|U| · C)` — один forward pass на ітерацію. |
| Передумова застосування LC/Margin в AL? | Калібрована модель (Day 09 — temperature scaling). |
| Чи уникають LC/Margin redundancy в батчі? | Ні — можуть обрати 200 схожих прикладів з однієї "сірої зони". Лікується BADGE/CoreSet. |
| AULC LC vs Margin на AGNews у `weak-al/`? | LC=0.789, Margin=0.807. Margin виграє на 4-class. |
| AULC LC vs Margin на IMDb (binary) у `weak-al/`? | Обидва 0.7049 — ідентичні (як і має бути на C=2). |
| Файл реалізації? | `weak-al/src/weak_al/al_strategies/uncertainty.py:LeastConfidence, MarginSampling`. |

## 📖 Ключова література
- **Lewis, D. D. & Gale, W. A. (1994)** "A Sequential Algorithm for Training Text Classifiers" — SIGIR. Перша робота, що формалізувала Least Confidence для text classification.
- **Scheffer, T., Decomain, C., & Wrobel, S. (2001)** "Active Hidden Markov Models for Information Extraction" — IDA. Перша формалізація Margin Sampling.
- **Settles, B. (2010)** "Active Learning Literature Survey" — CS-TR-1648, §3.1 "Uncertainty Sampling". Канонічний огляд LC/Margin/Entropy.
- **Balcan, M.-F., Beygelzimer, A., & Langford, J. (2006)** "Agnostic Active Learning" — ICML. Convergence guarantees для uncertainty sampling на лінійних моделях.

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чому ви об'єднали LC і Margin у одну стратегію в paper, замість окремих ablation?"
   **Як відповідати:** LC і Margin — два формулювання однієї концепції "uncertainty per example". На C=2 вони математично еквівалентні (показую виведення `Margin = 2·LC`). На C ≥ 3 Margin консистентно ≥ LC у нашому експерименті (AGNews: 0.807 vs 0.789), що відповідає літературі (Scheffer 2001, Settles 2010). У paper'і Margin використовується як "primary uncertainty baseline", LC — як приклад "наївнішої форми" у методологічній секції. Окремий ablation LC vs Margin додано в supplementary, де ми показуємо ідентичність на IMDb (binary) і ~2pp різницю на AGNews.

2. **Питання комісії:** "Що спричинило перевагу Margin над LC на 3+ класах?"
   **Як відповідати:** LC дивиться тільки на топ-1 ймовірність — вона "сліпа" до структури решти розподілу. Margin дивиться на розрив `p_1 - p_2` — це прямий аналог відстані до boundary рішення між двома топ-класами. На multi-class boundary multi-партійна: між кожними двома сусідніми класами є локальна гіперплощина. Margin влучніше ідентифікує приклади, що лежать саме на цих локальних boundary, тоді як LC міксує "близькі до boundary між топ-2" з "просто плоскі ймовірності" (наприклад, `[0.4, 0.2, 0.2, 0.2]`). Перші корисніші для оракулу.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 09 (`09_calibration_uncertainty_quality.md`) — без калібровки LC/Margin = Random; День 10 (`10_math_entropy_information.md`) — uncertainty as concept; День 13 (`13_pool_based_al_loop.md`) — `query()` interface; День 17 (`17_seed_stratification.md`) — Margin на imbalanced data чутливий до minority-класу через over-confidence majority.
- 🔜 **Розвивається у:** День 21 (`21_uncertainty_entropy.md`) — Entropy як третій варіант + 3-way comparison; День 22 (`22_qbc_query_by_committee.md`) — uncertainty через ensemble disagreement; День 23 (`23_project_uncertainty_qbc.md`) — практичний запуск LC/Margin/Entropy/QBC; День 29 (`29_al_pitfalls_failure_modes.md`) — коли Margin програє Random.
- 🎓 **PhD-зв'язок:** Margin — це твій **"baseline floor"** для всіх AL-таблиць paper'у. Якщо складніша стратегія (BADGE/BALD) не б'є Margin на однакових seed'ах — defense-killer. Перший ablation у Results-секції зазвичай має вигляд `Random | LC | Margin | Entropy | <ваша стратегія>` — це обов'язковий мінімум для рецензента.
