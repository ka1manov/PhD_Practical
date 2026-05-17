# День 04: DistilBERT — fine-tuning vs frozen

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (День 03):** Яка розмірність ембедінгу у `all-MiniLM-L6-v2`, і чому SBERT кращий за `[CLS]` без fine-tuning?
2. **З тижня тому (День -3):** _Курс ще не охопив тиждень тому._
3. **З 3 тижнів тому (День -17):** _Порожньо._

<details>
<summary>Відповіді</summary>
1. 384-dim. SBERT донавчений на парах речень із міткою схожості — Siamese network з contrastive/NLI-loss оптимізує саме mean-pooling-вектор під cosine similarity. Звичайний `[CLS]` тренувався на NSP-задачі і без fine-tuning не відображає семантичну подібність.
2. —
3. —
</details>

> 🎯 **TL;DR:** DistilBERT — швидша і легша версія BERT (6 шарів замість 12, 66M параметрів проти 110M), fine-tuned на IMDb-задачу sentiment classification; це класифікатор у production-pipeline `databricks-final/`, на відміну від frozen SBERT у `weak-al/`.

## ✨ Aha-moment
DistilBERT втрачає лише **~3% accuracy** порівняно з BERT-base, але працює у **~2 рази швидше** і займає **40% менше пам'яті**. Тому коли у AL loop модель перетреновується ~23 рази (Seed=500, Batch=200, Budget=5000), різниця між BERT і DistilBERT — це **години в день** на одному G4dn.2xlarge.

## 🧒 Пояснення «як для 10-річного»

Уяви, що у тебе є дуже розумний, але повільний професор (BERT) — він знає купу мов, історій, культур. А поряд стоїть його **аспірант** (DistilBERT), який вчився у професора по його записах: він не такий ерудований, але виконує 95% завдань так само добре і вдвічі швидше. Якщо тобі треба класифікувати тисячу рецензій за обмежений час, ти оберешь аспіранта.

**Дистиляція знань** — це процес, де велика модель ("вчитель") "вчить" меншу модель ("учня") імітувати свої передбачення. Учень тренується не лише на правильних відповідях (`label`), але й на **soft outputs** учителя (`P(positive)=0.87, P(negative)=0.13`) — це передає більше інформації, ніж просто `1` або `0`.

**Fine-tuning** — це коли ми беремо вже навчену модель (DistilBERT, який знає мову з прочитаних мільярдів речень) і "донавчаємо" на конкретну задачу: тут — розрізняти позитивні/негативні рецензії IMDb. Не треба вчити модель мові з нуля — це би коштувало $100K+ і місяців часу.

> 💡 **Аналогія:** Fine-tuning — це як взяти професора філології і дати йому тиждень курсу "як ставити оцінки фільмам" замість того, щоб з нуля виховувати кінокритика 30 років.

## 📚 Розгортаємо тему

### Чому це важливо
У нашому PhD-проєкті є **два архітектурні рішення**, і важливо розуміти різницю:

| Підхід | Де використано | Плюси | Мінуси |
|--------|----------------|-------|--------|
| **Frozen SBERT + MLP** | `weak-al/` | Швидкі AL-ітерації; ембедінги рахуються 1 раз | Якість обмежена sentence-level |
| **Fine-tuned DistilBERT** | `databricks-final/` | Найвища якість на IMDb | Дороге перетренування (~20-30 хв на ітерацію) |

Це не "одне правильне" — це **різні цілі**. Для PhD-демонстрації переваги AL-стратегій (де нам важлива швидкість багатьох ітерацій) виграє frozen SBERT. Для production-сценарію з фіксованим датасетом — fine-tuned DistilBERT.

### Як це працює (intuition)
Fine-tuning DistilBERT на класифікацію:
1. Беремо pretrained чекпойнт `distilbert-base-uncased` (66M параметрів).
2. Додаємо згори класифікаційну "голову": Dense(num_classes) над `[CLS]`-токеном.
3. Тренуємо **весь стек** (включаючи DistilBERT-ваги) на парах `(review_text, label)` з невеликою learning rate (2e-5).
4. Loss = cross-entropy (з class weights для дисбалансу) → бекпропагація → ваги оновлюються.

Чому LR=2e-5, а не 1e-3 як у "звичайному" тренуванні? Бо моделі вже **майже все знають** — ми лише адаптуємо. Велика LR зруйнує pretrained-знання (це називається **catastrophic forgetting**).

### Як це працює (формально)
**Distillation loss** при тренуванні DistilBERT (Sanh et al., 2019):

```
L = α · L_CE(y, student) + β · L_KL(softmax(z_teacher / T), softmax(z_student / T)) + γ · L_cos(h_teacher, h_student)
```

де `T` — температура (зазвичай ~2), `L_CE` — стандартна cross-entropy на справжніх лейблах, `L_KL` — KL-дивергенція між teacher/student розподілами, `L_cos` — cosine між hidden states. Це **навчання передається** до меншої моделі.

**Гіперпараметри fine-tuning** з `databricks-final/05_model-config.md` (стандарт BERT-tuning):

| Параметр | Значення | Чому |
|----------|----------|------|
| `learning_rate` | 2e-5 | Стандарт BERT fine-tuning (Devlin 2019) |
| `num_epochs` | 3 | Менше → underfitting; більше → overfitting на малому labeled pool |
| `train_batch_size` | 16 | Влазить у 16GB VRAM (g4dn.2xlarge) |
| `warmup_ratio` | 0.1 | 10% кроків — лінійне зростання LR |
| `weight_decay` | 0.01 | L2 regularization |
| `max_seq_length` | 256 | Для IMDb достатньо; 512 удвічі дорожче |
| `fp16` | True | Mixed precision — 2x швидкість на T4 |

**Class weights** для дисбалансу: `weight_class = 1 / (num_classes × frequency_class)`. У типовому Kaggle IMDb 3-class:

```
weight_positive = 1 / (3 × 0.65) ≈ 0.51
weight_negative = 1 / (3 × 0.25) ≈ 1.33
weight_neutral  = 1 / (3 × 0.10) ≈ 3.33   ← найвища
```

### Типові пастки
- **Велика LR** (1e-3 чи більше) → catastrophic forgetting, модель забуває мову.
- **Тренувати з нуля кожну AL-ітерацію** проти "продовжувати тренування" — є compromise. У `databricks-final/05_model-config.md` обрано **Варіант A: з нуля від pretrained** заради відтворюваності.
- **Ігнорувати `class_weights`** на дисбалансі → модель завжди передбачає "positive" → 65% accuracy при тренованому random-predictor'і.
- **Великий `max_seq_length`** "про всяк випадок" → удвічі повільніше тренування і inference з мізерним приростом якості.
- **Перетренувати 10 epoch'ів** на малому labeled-pool (500 рецензій) → overfitting; для перших ітерацій навіть рекомендують `num_epochs=5`, а LR=`3e-5` (див. таблицю в `05_model-config.md`).

## 🔑 Ключові факти
- 📌 **DistilBERT = 6 шарів encoder** (BERT-base має 12), **66M параметрів** проти 110M у BERT-base.
- 📌 **Distillation loss** = `α · CE + β · KL(teacher‖student) + γ · cos_sim(hidden)`.
- 📌 **Стандартна LR fine-tuning** — `2e-5`; **NUM_EPOCHS = 3** (3-5 для малих pool'ів).
- 📌 **`max_seq_length=256`** — для IMDb це оптимально (більшість рецензій вміщається).
- 📌 **`fp16=True`** — mixed precision, 2× швидкість на NVIDIA T4 / A10 GPU.
- 📌 **Class weights** — основний інструмент проти дисбалансу: `1 / (num_classes × freq)`.
- 📌 **У `weak-al/` навмисно НЕ fine-tune** — там frozen SBERT + MLP заради швидкого AL loop'у.

## 💻 Покажи в коді
**Файл:** `databricks-final/05_model-config.md:22-39` (таблиця гіперпараметрів) + типовий код HuggingFace Trainer.

Конфігурація з `05_model-config.md` транслюється у HuggingFace Trainer ось так (це псевдокод — у `databricks-final/` точна реалізація буде у Spark/Databricks notebook):

```python
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer
)

MODEL_NAME = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=3
)

args = TrainingArguments(
    output_dir="./out",
    learning_rate=2e-5,
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    warmup_ratio=0.1,
    weight_decay=0.01,
    fp16=True,
    seed=42,
)
# class_weights застосовуються через custom Trainer.compute_loss
trainer = Trainer(model=model, args=args, train_dataset=ds_train, eval_dataset=ds_val)
trainer.train()
```

Ключові рядки 22-39 у `databricks-final/05_model-config.md` — це і є першоджерело цих параметрів для PhD-pipeline.

## 🧠 Мікро-завдання (10-15 хв)
1. **Завдання 1:** Знайди у `databricks-final/05_model-config.md` таблицю "Параметри що змінюються по ітераціях AL" і випиши, які три параметри змінюються від ітерації 1 до 15+, та чому.
2. **Завдання 2:** Порахуй вручну class weights для дисбалансу 70/20/10 (positive/negative/neutral). Перевір, що сума `freq · weight` = 1 для кожного класу.

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному PhD-колезі-економісту** (~2 хв):
- Що таке DistilBERT і чим він відрізняється від BERT?
- Що таке fine-tuning і чому LR має бути малою?
- Чому в `weak-al/` ми не fine-tune'имо, а в `databricks-final/` — fine-tune?

Критерій успіху: пояснення без жаргону ("Trainer", "FP16" — пояснити простіше), з аналогією "професор-аспірант", із зв'язком "ось чому AL-loop у нас швидкий".

## ❓ Самоперевірка
1. На скільки відсотків DistilBERT швидший за BERT, і яку якість при цьому втрачає?
2. Що таке catastrophic forgetting і як його уникають при fine-tuning?
3. **Намалюй по пам'яті** схему distillation loss: вхід → teacher → student → 3 компоненти loss.
4. Чому LR=`2e-5`, а не `1e-3`?
5. Який параметр треба змінити при першій AL-ітерації (500 лейблів) і чому?

<details>
<summary>Відповіді</summary>
1. ~60% швидший, втрачає ~3% accuracy (тобто зберігає 97% якості BERT на стандартних benchmark'ах).
2. Це коли pretrained-модель "забуває" мову через занадто агресивне fine-tuning. Уникають через малу LR (2e-5), невелику кількість epoch (3), warmup (10% кроків) і weight decay (0.01).
3. `text → tokenizer → BERT (teacher, frozen) → logits z_T, hidden h_T`; те саме у DistilBERT (student) → `z_S, h_S`. Loss = `α·CE(y, z_S) + β·KL(softmax(z_T/T), softmax(z_S/T)) + γ·cos(h_T, h_S)`.
4. Бо pretrained модель уже знає мову — нам треба лише невелика адаптація. Велика LR (1e-3) переписала би базові ваги і модель забула би семантику слів.
5. `num_epochs` → 5 (мало даних, треба більше проходів); `learning_rate` → 3e-5 (трохи більша LR для адаптації при малих pool'ах). Див. таблицю в `05_model-config.md`.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Скільки параметрів у DistilBERT? | ~66M (BERT-base має 110M). |
| Скільки encoder-шарів у DistilBERT? | 6 (BERT-base — 12). |
| Стандартна LR для BERT fine-tuning? | `2e-5` (Devlin et al., 2019). |
| Стандартна кількість epoch'ів? | 3 (5 для малих labeled pool'ів). |
| Що таке distillation loss? | `α·CE + β·KL(teacher‖student) + γ·cos_sim(hidden)`. |
| Що таке catastrophic forgetting? | Втрата pretrained-знань через надто агресивне fine-tuning (велика LR). |
| Формула class weights для дисбалансу? | `weight_c = 1 / (num_classes × freq_c)`. |
| `max_seq_length` для IMDb DistilBERT? | 256 — баланс якості і швидкості. |
| Чому `fp16=True`? | Mixed precision — 2× швидкість на T4/A10 GPU. |
| Чому в `weak-al/` frozen SBERT? | Для AL-loop потрібні швидкі ітерації; ембедінги рахуються 1 раз, MLP — дешевий. |
| Чому в `databricks-final/` fine-tuned DistilBERT? | Виробничий-сценарій з фіксованим датасетом — приоритет на якість. |

## 📖 Ключова література
- **Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019)** "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter" — NeurIPS EMC^2 Workshop. https://arxiv.org/abs/1910.01108
- **Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019)** "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" — NAACL. https://arxiv.org/abs/1810.04805
- **Hinton, G., Vinyals, O., & Dean, J. (2015)** "Distilling the Knowledge in a Neural Network" — NeurIPS Workshop. https://arxiv.org/abs/1503.02531

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чому DistilBERT, а не BERT/RoBERTa/DeBERTa?"
   **Як відповідати:** (а) Швидкість критична — у AL loop модель тренується ~23 рази; (б) DistilBERT зберігає 97% якості BERT при 60% швидкості; (в) RoBERTa/DeBERTa дають +1-2 pp але коштують у 2-3× більше; (г) для PhD-демонстрації переваги AL-стратегій якість моделі — не основна змінна, а швидкість ітерацій — критична.
2. **Питання комісії:** "Чому ви тренуєте з нуля кожну AL-ітерацію, а не продовжуєте з попереднього checkpoint'а?"
   **Як відповідати:** Варіант A (з нуля від pretrained) обраний для **відтворюваності** — кожна ітерація незалежна, легше порівняти, нема накопиченого bias. Варіант B (continual) швидший, але catastrophic forgetting ускладнює аналіз AL-стратегій. Це задокументовано в `databricks-final/05_model-config.md`.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 02 (`02_tokens_word_embeddings.md`) — токенізація DistilBERT; День 03 (`03_sbert_sentence_embeddings.md`) — альтернатива frozen embeddings.
- 🔜 **Розвивається у:** День 06-07 (метрики) — як міряти якість DistilBERT-класифікатора; Phase 2 — як AL обирає, які приклади дати DistilBERT'у.
- 🎓 **PhD-зв'язок:** Defense-питання "чому обрана архітектура?" — це базовий блок методології. Знання гіперпараметрів напам'ять і вміння обґрунтувати кожне рішення — must-have.
