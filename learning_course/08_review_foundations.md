# День 08 [🔁 REVIEW]: Консолідація Phase 1 — Foundations

## 🎯 Ціль дня
Активне згадування Днів 01-07; виявити прогалини; зміцнити зв'язки між концептами sentiment-задачі, токенізації, ембедінгів, моделей і метрик. Це фундамент, на якому стоятиме вся Phase 2 (AL-стратегії).

## ⏱ Час
~60 хв (можна розбити на 2 сесії по 30 — наприклад, ранок + вечір).

## 🧠 Блок 1: Free Recall (20 хв)
**Без підглядання** на чистому аркуші напиши все, що пам'ятаєш з Днів 01-07. Структуруй у 4 розділи:

1. **Дані** (Sentiment task, IMDb, варіанти датасетів, дисбаланс)
2. **Текст → вектор** (токенізація, word/sentence embeddings, SBERT, MiniLM)
3. **Модель** (DistilBERT, fine-tuning, frozen, гіперпараметри)
4. **Оцінка** (TP/FP/FN, precision/recall/F1, macro vs weighted)

Дай собі 15 хв на recall, потім 5 хв на порівняння з підсумком нижче. Помітні прогалини → у блок "🔥 Слабкі місця".

<details>
<summary>Підсумок ключових концептів (15-25 bullet points)</summary>

**Дані та задача:**
- Sentiment classification — стандартна NLP-задача класифікувати настрій тексту (negative/neutral/positive).
- IMDb — канонічний бенчмарк з 2011 (Maas et al., ACL); Stanford = 50K, binary; Kaggle = 100K-500K, 3-class.
- Rating → клас: `1-4=neg`, `5-6=neu` (відсутні в Stanford), `7-10=pos`.
- 20% test set фіксований одразу, не входить в AL loop.
- Типовий дисбаланс 3-class IMDb: 65% positive / 25% negative / 10% neutral (minority).
- Симульований оракул — використання rating як ground truth без людини в контурі.

**Токенізація і word embeddings:**
- 3 типи токенізації: word / character / **subword (BPE, WordPiece, SentencePiece)**.
- BERT — WordPiece, словник ~30K. `##` означає продовження попереднього токена.
- OOV (out-of-vocabulary) усувається через subword: `"unhappily"` → `[un, ##hap, ##pily]`.
- Word embedding = вектор фіксованої розмірності (768 BERT, 384 MiniLM).
- Word2Vec/GloVe — статичні (один вектор на слово); BERT — contextual (залежить від контексту).
- Спеціальні токени: `[CLS]`, `[SEP]`, `[PAD]`, `[UNK]`, `[MASK]`.
- `max_length=256` — компроміс для IMDb (більшість рецензій вміщається; 512 удвічі дорожче).

**Sentence embeddings — SBERT:**
- Sentence embedding — один вектор на ціле речення/абзац.
- `[CLS]` без fine-tuning не оптимізований для семантичної схожості.
- SBERT тренувався через Siamese network на парах речень з NLI/STS-loss.
- `all-MiniLM-L6-v2`: 384-dim, дистильована, ~5× швидша за BERT, втрачає ~1-2% якості.
- Cosine similarity — стандартна метрика близькості векторів.
- У `weak-al/` — frozen SBERT + MLP заради швидкості AL-loop'у.
- Кеш у `data/cache/{dataset}_{split}.npy` обов'язковий.

**DistilBERT — fine-tuning:**
- DistilBERT = 6 шарів, 66M параметрів (BERT-base — 12 шарів, 110M).
- Distillation loss = `α·CE + β·KL(teacher‖student) + γ·cos_sim(hidden)`.
- Зберігає ~97% якості BERT, ~60% швидше, 40% менше пам'яті.
- Стандартні гіперпараметри fine-tuning: LR=2e-5, epochs=3, batch=16, warmup=0.1, weight_decay=0.01.
- `max_seq_length=256`, `fp16=True`.
- Catastrophic forgetting — ризик при надто великому LR (1e-3 і вище).
- У AL-loop в `databricks-final/` — тренування з нуля кожну ітерацію заради відтворюваності.
- Class weights: `1 / (C · freq_c)` — основний інструмент проти дисбалансу.

**Метрики оцінки:**
- Confusion matrix — основа всіх метрик; для multiclass — `n × n`.
- TP/TN/FP/FN — фундаментальні величини.
- Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = 2PR/(P+R).
- Accuracy оманлива при дисбалансі (random-bias predictor дає 65%).
- **F1-macro** — primary PhD-метрика; un-weighted середнє по класах.
- F1-weighted ховає minority через ваги `n_c/N`; F1-micro ≈ accuracy.
- Stratified split (`stratify=y`) — обов'язково на дисбалансованих даних.
- Інструменти проти дисбалансу: class weights, oversampling (SMOTE), strategy-specific корекції.
</details>

## 🃏 Блок 2: Flashcard rapid-fire (20 хв)
Прогон **усіх** flashcards з Днів 01-07. Маркування:
- 🟢 згадав за <5с → пропусти
- 🟡 загаявся → повтори завтра вранці
- 🔴 не згадав → повтори завтра + перечитай файл цього дня

| # | Q | A |
|---|---|---|
| 1 | Що таке sentiment classification? | Задача класифікувати текст за настроєм (negative/neutral/positive). |
| 2 | Розмір Stanford IMDB? | 50 000 рецензій (25K train + 25K test), binary. |
| 3 | Чому Stanford IMDB не 3-class? | Автори навмисно виключили рейтинги 5-6 ("polarized" датасет). |
| 4 | Mapping rating → клас (3-class)? | 1-4 → negative; 5-6 → neutral; 7-10 → positive. |
| 5 | Який % датасету під test set? | 20%, фіксований одразу, не входить в AL loop. |
| 6 | Чому IMDb а не Twitter? | Канонічний бенчмарк з 2011 (Maas et al.), порівнювані статті. |
| 7 | Середня довжина IMDb-рецензії? | ~300 слів — впливає на `max_seq_length`. |
| 8 | Типовий дисбаланс IMDb 3-class? | ~65% positive, ~25% negative, ~10% neutral. |
| 9 | Що таке симульований оракул? | Rating як ground truth → запит лейблу програмно без людини. |
| 10 | Файл-завантажувач IMDb у weak-al? | `weak-al/src/weak_al/data/loaders.py`, `load_imdb()`. |
| 11 | Три типи токенізації? | Word-level, character-level, subword (BPE/WordPiece/SentencePiece). |
| 12 | Що означає `##` у BERT-токенах? | Продовження попереднього токена (WordPiece). |
| 13 | Що таке OOV? | Out-of-vocabulary; subword-токенізація його усуває. |
| 14 | Розмірність ембедінгу BERT-base? | 768. |
| 15 | Розмірність ембедінгу MiniLM? | 384. |
| 16 | Типовий розмір vocabulary transformer-моделі? | 30K-50K токенів. |
| 17 | Спеціальні токени BERT? | `[CLS]`, `[SEP]`, `[PAD]`, `[UNK]`, `[MASK]`. |
| 18 | Static vs contextual ембедінги? | Static (Word2Vec): один вектор на слово. Contextual (BERT): залежить від контексту. |
| 19 | Як WordPiece будує словник? | Ітеративно об'єднує найчастіші пари токенів. |
| 20 | Що робить `truncation=True` при `max_length=256`? | Обрізає до перших 256 токенів. |
| 21 | Що таке sentence embedding? | Вектор фіксованої розмірності, що представляє ціле речення. |
| 22 | Як SBERT тренувався? | Siamese-network на парах речень з міткою схожості (NLI/STS). |
| 23 | Чому не `[CLS]`-токен? | Без fine-tuning не оптимізований під семантичну схожість. |
| 24 | Формула cosine similarity? | `cos(u,v) = (u·v) / (‖u‖·‖v‖)` ∈ [−1, 1]. |
| 25 | Чому MiniLM а не повний BERT для AL? | Швидкість + менша пам'ять, якість лише на 1-2% нижча. |
| 26 | Що означає frozen SBERT? | Ваги SBERT не оновлюються; згори тренується лише MLP. |
| 27 | Де кешуються ембедінги в `weak-al/`? | `data/cache/{dataset}_{split}.npy`. |
| 28 | Чому AL-стратегії потребують sentence embeddings? | Diversity (BADGE, CoreSet) міряє відстань у embedding-просторі. |
| 29 | Кількість параметрів DistilBERT? | ~66M (BERT-base — 110M). |
| 30 | Кількість encoder-шарів DistilBERT? | 6 (BERT-base — 12). |
| 31 | Стандартна LR для BERT fine-tuning? | `2e-5` (Devlin 2019). |
| 32 | Стандартна кількість epoch'ів fine-tuning? | 3 (5 для малих labeled pool'ів). |
| 33 | Distillation loss — три компоненти? | `α·CE + β·KL(teacher‖student) + γ·cos_sim(hidden)`. |
| 34 | Що таке catastrophic forgetting? | Втрата pretrained-знань через надто агресивне fine-tuning. |
| 35 | Формула class weights? | `weight_c = 1 / (num_classes × freq_c)`. |
| 36 | `max_seq_length` для IMDb DistilBERT? | 256. |
| 37 | Чому `fp16=True`? | Mixed precision — 2× швидкість на T4/A10 GPU. |
| 38 | Чому frozen SBERT у `weak-al/`? | Швидкі AL-ітерації; ембедінги рахуються 1 раз. |
| 39 | Чому fine-tuned DistilBERT у `databricks-final/`? | Виробничий сценарій, приоритет на якість. |
| 40 | Що таке confusion matrix? | Таблиця за парами (true_class, predicted_class). |
| 41 | Формула precision? | `TP / (TP + FP)`. |
| 42 | Формула recall? | `TP / (TP + FN)`. |
| 43 | Формула F1? | `2 · P · R / (P + R)` — гармонічне середнє. |
| 44 | Чому F1 гармонічне середнє? | Штрафує за низьке значення будь-якого з двох. |
| 45 | Що таке TP? | True Positive — правильно передбачений positive. |
| 46 | Що таке FN? | False Negative — передбачено neg, насправді pos. |
| 47 | Чому accuracy замало при дисбалансі? | Майоритарний клас "підняв" accuracy при random-bias predictor'і. |
| 48 | Primary-метрика в `weak-al/`? | `f1_macro`. |
| 49 | Формула F1-macro? | `(1/C) · Σ_c F1_c` — un-weighted середнє по класах. |
| 50 | Формула F1-weighted? | `Σ_c (n_c / N) · F1_c`. |
| 51 | F1-micro для multiclass без overlap? | Дорівнює accuracy. |
| 52 | Що таке stratified split? | Розбиття, що зберігає пропорції класів у train/test. |
| 53 | Параметр sklearn для stratified split? | `stratify=y` у `train_test_split()`. |
| 54 | Що таке SMOTE? | Синтетичне oversample minority через інтерполяцію між сусідами. |
| 55 | Чому НЕ weighted F1 як primary? | Ховає погану роботу на minority через малу вагу. |
| 56 | `classification_report` — що показує? | Per-class P/R/F1 + macro/weighted averages. |

## 🎨 Блок 3: Mind-map (10 хв)
Намалюй **на папері** концептуальну карту:

- **Центр:** "Sentiment classification на IMDb"
- **4 гілки:**
  - **Data** → IMDb (Stanford/Kaggle), rating→клас, дисбаланс, simulated oracle, 20% test
  - **Text→Vector** → tokens (subword/WordPiece), word emb (BERT 768), sentence emb (MiniLM 384), cosine, cache `.npy`
  - **Model** → DistilBERT (6 layers, 66M), fine-tuning (LR=2e-5, epochs=3, fp16), distillation, frozen alternative
  - **Metrics** → confusion matrix, TP/FP/FN, precision/recall, F1 (macro/weighted/micro), class weights, stratified split

**Лінії зв'язку з підписами** (приклади):
- Data → Model: "клас дисбаланс мотивує class_weights"
- Text→Vector → Model: "ембедінги як вхід → frozen SBERT+MLP АБО fine-tune DistilBERT"
- Metrics → Data: "F1-macro обрано бо minority neutral важливий"
- Model → Metrics: "fine-tuning з 3 epoch'ами щоб не overfit на малому pool'і"

Сфотографуй карту і додай у власну "пам'ять-теку" для періодичного перегляду перед defense.

## 🎤 Блок 4: Teach-it-back (10 хв)
Запиши (голосом або письмово) **5-хвилинне пояснення Phase 1** для уявного PhD-колеги з іншої сфери:

Орієнтовний скелет:
1. **(45с) Задача:** Що класифікуємо, на якому датасеті, чому IMDb canonical.
2. **(1 хв) Як текст потрапляє в модель:** токени → ембедінги; різниця word vs sentence emb; чому SBERT.
3. **(1 хв) Модель:** Два архітектурні шляхи — frozen SBERT + MLP (для AL-швидкості) vs fine-tuned DistilBERT (для якості); чому обидва існують у проєкті.
4. **(1 хв) Метрики:** Чому accuracy недостатньо; що таке F1-macro; як ми боремося з дисбалансом.
5. **(1 хв) PhD-зв'язок:** Все вище — фундамент для Phase 2, де ми порівнюємо AL-стратегії (BADGE, CoreSet, Entropy) на learning curve "f1_macro vs labels".

Критерій успіху: без жаргону, з аналогіями (LEGO для токенів, summary книги для SBERT, фрукти у магазині для дисбалансу), з чіткою наративою.

## 🔥 Слабкі місця → план
- [ ] 🔴 картки → завтра вранці повторити (перші 10 хв дня).
- [ ] Найслабша тема (наприклад, distillation loss або formula F1-macro) → перечитати конкретний файл (Day NN) сьогодні ввечері 15 хв.
- [ ] Додати додаткові flashcards-якорі для забутого (приклад: якщо не пам'ятав mapping rating→клас, створи картку "rating 5-6 → ?").
- [ ] Зробити mini-quiz на Anki: усі 56 карток у режимі "хардкор" — 3 правильні підряд = переходять у довгий ритм.

**Червоні прапорці, якщо:**
- Понад 15 🔴 карток → пройти Phase 1 заново (це 7 днів × 1.5 год — не страшно).
- Не можеш пояснити різницю frozen vs fine-tune за 30с → перечитай День 03 і День 04.
- Не пам'ятаєш, чому F1-macro primary → перечитай День 07.

## 🎓 PhD-зв'язок
Без консолідації знання не доходить до довгої пам'яті. Без довгої пам'яті — не з'явиться на захисті.

Phase 1 — це **фундамент defense-наративу**: "Я працюю над AL на IMDb, ось чому IMDb, ось як текст потрапляє в модель, ось як ми міряємо результат". Якщо це не "вилітає з зубів" — переходити до Phase 2 (AL-стратегії) безглуздо, бо там ще більше складніших ідей, які стоятимуть саме на цьому.

**Слайди paper'у, що мають coverage у Phase 1:**
- Dataset & Task → Day 01
- Preprocessing & Embeddings → Days 02, 03
- Classifier Architecture → Day 04
- Evaluation Methodology → Days 06, 07
- Implementation Detail (cache, reproducibility) → Day 05

Кожен з цих слайдів — питання-блок від комісії. Готуй відповіді тут і зараз, поки матеріал ще свіжий.
