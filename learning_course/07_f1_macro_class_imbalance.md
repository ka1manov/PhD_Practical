# День 07: F1-macro, дисбаланс класів, стратифікація

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (День 06):** Чим відрізняються precision і recall? Дай визначення кожного у двох реченнях.
2. **З тижня тому (День 0):** _Курс розпочався тиждень тому, але це був "День 0" поза основною нумерацією — recall тут можна замінити на питання з Дня 01: який розмір Stanford IMDB?_
3. **З 3 тижнів тому (День -14):** _Порожньо._

<details>
<summary>Відповіді</summary>
1. **Precision** = серед прикладів, передбачених як клас `c`, скільки % дійсно належать `c` (TP / (TP+FP)). Відповідає на "наскільки точна модель, коли щось стверджує". **Recall** = серед справжніх прикладів класу `c`, скільки % модель знайшла (TP / (TP+FN)). Відповідає на "наскільки тщательно модель шукає".
2. 50 000 рецензій (25K train + 25K test), binary.
3. —
</details>

> 🎯 **TL;DR:** F1-macro — середнє F1 по всіх класах **без зважування за частотою** — найкраща метрика, коли всі класи важливі однаково, особливо при дисбалансі. Це primary-метрика нашого PhD-проєкту, бо саме вона "відчуває" якість роботи AL-стратегій на minority-класі `neutral`.

## ✨ Aha-moment
Якщо клас `neutral` має лише **10% даних** на 3-class IMDb, то **weighted F1 його практично ігнорує** (внесок = 0.1 × F1_neutral). А саме neutral — найскладніший клас, де AL має показати перевагу. Тому використовувати weighted F1 в AL-benchmarking — це **самообман**: різниця між стратегіями зникає у зважуванні.

## 🧒 Пояснення «як для 10-річного»

Уяви три класи фруктів у магазині: яблука (65 шт.), помаранчі (25 шт.), ківі (10 шт.). Касир має розпізнавати їх. Як оцінити його роботу?

- **Macro F1** = середнє якості на кожному з 3 фруктів **окремо**, без огляду на кількість. (F1_apple + F1_orange + F1_kiwi) / 3. Якщо касир провалить ківі — середнє різко впаде.
- **Weighted F1** = середнє з вагами за кількістю. Якщо ківі лише 10%, його провал майже не помітно — загальна метрика "виглядає" 0.85, а ківі реально 0.20.
- **Micro F1** = по суті accuracy для multiclass — тотальна частка правильних.

Який сенс має твій вибір? Якщо ти **хочеш гарантувати, що касир добре розпізнає кожен фрукт** (а не лише найпопулярніший) → macro. Якщо тебе цікавить лише "скільки покупців отримали правильні фрукти" → weighted (бо ким більше яблук, тим більше точних розпізнавань).

> 💡 **Аналогія:** Macro F1 — як учитель, що ставить однакову вагу всім предметам у середньому балі. Weighted — як директор, який зважає на популярність предмета (математика важливіша за музику, бо її більше уроків).

## 📚 Розгортаємо тему

### Чому це важливо
У PhD-роботі вибір метрики — не технічна деталь, а **методологічне рішення**, яке треба захищати перед комісією. Для AL-benchmarking три причини обрати macro F1:
1. **Залежність від minority-класу.** Цілий сенс AL — швидко покращити модель там, де даних мало (тобто minority). Macro F1 це винагороджує.
2. **Узгодженість з реальною задачею.** У production-сценарії помилитися на neutral-відгуку коштує стільки ж, скільки помилитися на positive.
3. **Стандарт у літературі AL.** Більшість AL-paper'ів (Settles 2010, Beluch 2018, BADGE 2020) використовують macro F1 або balanced accuracy.

### Як це працює (intuition)
Розглянемо 3-class приклад з типовим IMDb-дисбалансом:

| Клас | Частка | F1 моделі |
|------|--------|-----------|
| positive (7-10) | 65% | 0.90 |
| negative (1-4) | 25% | 0.75 |
| neutral (5-6) | 10% | 0.40 |

- **Macro F1** = (0.90 + 0.75 + 0.40) / 3 = **0.683**
- **Weighted F1** = 0.65·0.90 + 0.25·0.75 + 0.10·0.40 = 0.585 + 0.1875 + 0.04 = **0.8125**

Різниця **0.13** — критична! Weighted ховає, що модель погано працює на neutral. Macro кричить: "є проблема".

### Як це працює (формально)
**Macro F1** (un-weighted average):
```
F1_macro = (1/C) · Σ_c F1_c
```

**Weighted F1** (зважений за support):
```
F1_weighted = Σ_c (n_c / N) · F1_c
   де n_c — кількість справжніх прикладів класу c, N — всього
```

**Micro F1** (по сумарних TP/FP/FN):
```
F1_micro = 2 · ΣTP / (2·ΣTP + ΣFP + ΣFN)
   (для multi-class без overlap = accuracy)
```

**Stratified split** — розділення train/test з збереженням пропорцій класів:
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
```

Без `stratify=y` випадковий split може потрапити у "ями" — у test потрапить, скажімо, лише 5% neutral замість 10%, і метрики стануть нестабільними.

**Class weights у loss** (див. День 04):
```
weight_c = 1 / (num_classes · freq_c)
```

**SMOTE** — синтетичне дублювання minority-прикладів через інтерполяцію між сусідами в embedding-просторі. Альтернатива class weights, корисна на дуже малих datasets.

### Типові пастки
- **Звітувати тільки accuracy у PhD-paper'і** — рецензенти попросять macro F1 і per-class breakdown.
- **`stratify=None` за замовчуванням** у sklearn — на дисбалансованих даних може зруйнувати test set.
- **Подвійна корекція дисбалансу**: одночасно class weights + oversampling — модель навчиться на дублях і втратить generalization.
- **Звітувати усереднені F1 без CI** — `f1=0.85` без довірчого інтервалу нічого не каже про статистичну значущість.
- **Тренувати з class_weights, тестувати без** — і навпаки. Метрики обчислюються на test без жодного зважування.

## 🔑 Ключові факти
- 📌 **F1-macro** = un-weighted середнє F1 по класах; primary-метрика нашого PhD.
- 📌 **F1-weighted** = середнє з вагами `n_c/N`; ховає проблеми на minority.
- 📌 **F1-micro** = по сумарних TP/FP/FN; для класифікації без overlap дорівнює accuracy.
- 📌 **Stratified split** обов'язковий для дисбалансованих даних — `stratify=y` у sklearn.
- 📌 **Class weights** у loss-функції: `1 / (num_classes · freq_c)` — стандарт.
- 📌 **SMOTE на ембедінгах** — альтернатива class weights, працює на 384-dim SBERT-векторах.
- 📌 **Per-class F1 + macro F1** — мінімальний звіт для PhD-paper'у; weighted — додатковий, не основний.

## 💻 Покажи в коді
**Файл:** `weak-al/src/weak_al/evaluation/metrics.py:39-56` + `databricks-final/05_model-config.md:131-139`.

У `weak-al/` ми вже бачили (День 06), що `evaluate()` повертає `f1_macro`. У `databricks-final/05_model-config.md` рядки 131-139 явно фіксують primary-метрику:

```
| Метрика          | Враховує дисбаланс? | Коли використовуємо       |
| Accuracy         | Ні                  | Тільки як secondary       |
| Macro F1         | **Так**             | **Основна PhD метрика**   |
| Weighted F1      | Частково            | Додаткова                 |
| Per-class F1     | Так                 | Для аналізу neutral класу |
| Balanced Accuracy| Так                 | Альтернатива до Macro F1  |
```

Робочий приклад розрахунку всіх трьох на тестових передбаченнях:

```python
from sklearn.metrics import f1_score, classification_report

f1_macro    = f1_score(y_true, y_pred, average="macro")
f1_weighted = f1_score(y_true, y_pred, average="weighted")
f1_micro    = f1_score(y_true, y_pred, average="micro")

print(classification_report(y_true, y_pred,
    target_names=["negative", "neutral", "positive"], digits=3))
# покаже per-class precision/recall/F1 + macro + weighted в одному звіті
```

Ключове — `classification_report` дає весь набір одним викликом; це обов'язковий output у PhD logs.

## 🧠 Мікро-завдання (10-15 хв)
1. **Завдання 1:** Створи синтетичний приклад на 100 тестових прикладів (65 positive, 25 negative, 10 neutral). Передбачення: модель завжди каже "positive". Порахуй вручну macro F1, weighted F1, accuracy. Перевір через `sklearn`.
2. **Завдання 2:** Зроби `train_test_split` на IMDb-train (від Дня 01) з `test_size=0.2`, спочатку без `stratify`, потім з `stratify=y`. Подивись на `np.bincount(y_test) / len(y_test)` в обох випадках — наскільки відрізняються пропорції?

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному PhD-колезі-соціологу** (~2 хв):
- Що таке дисбаланс класів і чому він проблема для accuracy?
- Як macro F1 і weighted F1 відрізняються в трактуванні?
- Які три інструменти боротьби з дисбалансом ти знаєш?

Критерій успіху: пояснення з аналогією (фрукти у магазині), без формул, із зв'язком "ось чому ми обрали саме F1-macro для PhD".

## ❓ Самоперевірка
1. Чому accuracy може бути 65%, а macro F1 — лише 0.30 на 3-class IMDb?
2. Дай формулу F1-macro і F1-weighted у нотації з `n_c` і `N`.
3. **Намалюй по пам'яті** діаграму: train → stratified split → train/val/test з підписами пропорцій для 3-class 65/25/10.
4. Який інструмент проти дисбалансу обраний у `databricks-final/` як основний? Як саме він застосовується?
5. У яких випадках weighted F1 кращий за macro F1? Назви ситуацію.

<details>
<summary>Відповіді</summary>
1. Бо predictor "завжди positive" має accuracy=0.65 (правильно вгадує positive=65%), але `F1_negative=0, F1_neutral=0`, тому macro = (0.79 + 0 + 0) / 3 ≈ 0.26.
2. `F1_macro = (1/C) · Σ F1_c`; `F1_weighted = Σ (n_c/N) · F1_c`, де `n_c` — support класу `c`, `N` — загальна кількість.
3. ```
   Train data (100%)
       ↓ stratified_split(test_size=0.2, stratify=y)
   ┌──────────┬──────────┐
   │ Train 80%│ Test 20% │
   ├──────────┼──────────┤
   │ pos 65%  │ pos 65%  │
   │ neg 25%  │ neg 25%  │  ← однакові пропорції в обох
   │ neu 10%  │ neu 10%  │
   └──────────┴──────────┘
   ```
4. Class weights у loss-функції: `weight_c = 1 / (num_classes · freq_c)`. Передаються у HuggingFace Trainer через custom `compute_loss`, що множить per-example loss на ваги відповідного класу.
5. Коли бізнес-цінність помилки пропорційна частоті класу — наприклад, ранжування або рекомендації, де кожен користувач == один приклад. У наукових AL-benchmark'ах це рідко так.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Формула F1-macro? | `(1/C) · Σ_c F1_c` — un-weighted середнє по класах. |
| Формула F1-weighted? | `Σ_c (n_c / N) · F1_c` — зважене за частотою. |
| Чим F1-micro дорівнює для multiclass без overlap? | Accuracy. |
| Що таке stratified split? | Розбиття, що зберігає пропорції класів у train/test. |
| Параметр sklearn для stratified split? | `stratify=y` у `train_test_split()`. |
| Формула class weights для loss? | `weight_c = 1 / (num_classes · freq_c)`. |
| Що таке SMOTE? | Синтетичне oversample minority через інтерполяцію між сусідами в feature-просторі. |
| Primary-метрика нашого PhD? | F1-macro. |
| Чому НЕ weighted F1 як primary? | Він ховає погану роботу на minority-класі через малу вагу. |
| `classification_report` — що показує? | Per-class P/R/F1 + macro/weighted averages + accuracy в одному звіті. |
| Чи можна одночасно class_weights + SMOTE? | Зазвичай ні — подвійна корекція псує generalization. |

## 📖 Ключова література
- **He, H., & Garcia, E. A. (2009)** "Learning from Imbalanced Data" — IEEE Transactions on Knowledge and Data Engineering. (огляд галузі)
- **Chawla, N. V. et al. (2002)** "SMOTE: Synthetic Minority Over-sampling Technique" — JAIR. https://www.jair.org/index.php/jair/article/view/10302
- **Settles, B. (2010)** "Active Learning Literature Survey" — секція про метрики для AL benchmarking. http://burrsettles.com/pub/settles.activelearning.pdf

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чому macro, а не weighted F1?"
   **Як відповідати:** На дисбалансі 65/25/10 weighted ховає провал на neutral (вага 0.1). Macro однаково зважує всі класи — саме там, де AL-стратегії повинні показати перевагу. Стандарт у AL-літературі (Settles 2010, BADGE 2020). Розглядали balanced accuracy як альтернативу — дає ту саму інформацію, обрали F1-macro для consistency з сторічної літератури.
2. **Питання комісії:** "Як ви боретеся з класовим дисбалансом?"
   **Як відповідати:** Три рівні: (а) **stratified split** для train/val/test — пропорції зберігаються; (б) **class weights у loss** — формула `1 / (C · freq_c)`, основний інструмент; (в) для деяких AL-стратегій — **strategy-specific корекції** (entropy природно піднімає minority; BADGE — через diversity; для random — явна стратифікація батча). Документовано в `databricks-final/05_model-config.md` секція "Клас Дисбаланс".

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 06 (`06_metrics_basics.md`) — базові accuracy/precision/recall/F1; День 04 (`04_distilbert_finetuning.md`) — клас-вагування у Trainer; День 01 (`01_intro_sentiment_imdb.md`) — типовий розподіл класів IMDb.
- 🔜 **Розвивається у:** Phase 2 — як AL-стратегії впливають на per-class F1; AULC (Area Under Learning Curve) використовує F1-macro як `y`-вісь.
- 🎓 **PhD-зв'язок:** Питання "чому саме ця метрика" — топ-1 за частотою на defense. Аргументація має бути готова без затинань.
