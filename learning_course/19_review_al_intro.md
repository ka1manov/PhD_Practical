# День 19 [🔁 REVIEW]: Консолідація Phase 2 + Phase 3a — Calibration, Math, AL Intro

## 🎯 Ціль дня
Активне згадування Днів 09-18; виявити прогалини між математичними основами (calibration, ентропія, k-means) і концепціями AL (loop, oracle, seed, baselines); зміцнити зв'язки. Це фундамент для Phase 4 (конкретні AL-стратегії: Days 20-31).

## ⏱ Час
~90 хв (можна розбити на 2 сесії по 45 — наприклад, ранок + вечір).

## 🧠 Блок 1: Free Recall (25 хв)
**Без підглядання** на чистому аркуші напиши все, що пам'ятаєш з Днів 09-18. Структуруй у 5 розділів:

1. **Calibration** (ECE, temperature scaling, reliability diagram, чому без калібровки AL не працює)
2. **Math foundations** (Shannon's entropy, k-means/k-means++, k-Center greedy)
3. **AL concepts** (визначення AL, типи AL, pool-based loop з 5 кроків, warm-start vs cold-start)
4. **Oracle & Seed** (oracle real vs simulated, rating→sentiment схема, seed selection, stratification, imbalance × AL)
5. **Strong baselines** (SBERT+LogReg, pre-trained sentiment, zero-shot LLM; defense-risks)

Дай собі 20 хв на recall, потім 5 хв на порівняння з підсумком нижче. Помітні прогалини → у блок "🔥 Слабкі місця".

<details>
<summary>Підсумок ключових концептів (20-25 bullet points)</summary>

**Calibration (День 09):**
- **ECE** (Expected Calibration Error) = `Σ_m (|B_m|/n) · |acc(B_m) - conf(B_m)|`, типово `M=10-15` bins.
- Reliability diagram — точки `(conf, acc)` по бінах; під діагоналлю = over-confident модель.
- **Temperature scaling:** `p = softmax(z/T)`; `T` навчається на val, мінімізацією NLL; **не змінює argmax** → accuracy незмінна.
- DistilBERT/BERT/ResNet за замовчуванням over-confident → ECE 0.10-0.15 типово.
- Acceptable ECE для PhD: `≤ 0.05`.
- **Без калібровки uncertainty-AL (Entropy/Margin/LC) деградує до Random** — це експериментально підтверджено (Guo et al., 2017).

**Math foundations (Дні 10-11):**
- **Shannon's entropy:** `H = -Σ p_i · log_2 p_i` (у бітах); максимум `log_2 K` для K-class при рівномірному.
- `H([0.5, 0.5]) = 1.000`, `H([0.99, 0.01]) ≈ 0.081`, `H([1, 0]) = 0`.
- AL використовує `H` як uncertainty: вищий `H` → корисніший приклад.
- **k-means** — Lloyd's algorithm, мінімізує `Σ ‖x - μ‖²`.
- **k-means++** — smart-seeding пропорційно `D(x)²`; гарантія `O(log k)` approximation.
- **k-Center greedy** — `argmax min-distance`; 2-approximation; схильний до outliers.
- BADGE → k-means++ на gradient embeddings; CoreSet → k-Center greedy на feature embeddings.

**AL Intro (Дні 12-13):**
- **Active Learning** = парадигма, де модель сама обирає, які приклади з нерозміченого пулу мітити; 5-10× менше лейблів за ту саму якість.
- **Settles, B. (2010)** "Active Learning Literature Survey" — канонічна оглядова стаття.
- **4 типи AL:** Pool-Based (наш), Stream-Based, Query Synthesis, Membership Query.
- **5 кроків Pool-Based loop:** Train → Score Pool → Select top-K → Query Oracle → Augment Labeled.
- Стратегія "вмикається" на кроці 2 (Score Pool).
- **3 stopping criteria:** budget, plateau, target. У `weak-al/al_loop.py` — лише budget.
- **Cold-start retraining у `weak-al/`** — `train_mlp(...)` створює свіжий MLP щоразу; відтворюваність важливіша за швидкість.
- **Test set never touched** — інваріант, його порушення = defense-killer.

**Oracle (День 14):**
- Oracle = source of truth для AL; реальний — людина, у нас — функція.
- **Симульований оракул:** `rating → sentiment` за фіксованою схемою.
- Конверсія 3-class IMDb: `1-4 → negative (0)`, `5-6 → neutral (1)`, `7-10 → positive (2)`.
- Кореляція `rating ↔ sentiment ~0.85` → ~15% спірних кейсів → у Limitations paper'а.
- **Test set теж проходить через ту саму oracle-схему** (no oracle-induced train/test mismatch).
- Noisy oracle — окрема дослідницька гілка; на noise rate 10% Entropy деградує сильніше за CoreSet.
- У `weak-al/`: `AutoOracle.query()` — 25 рядків, stateless NumPy fancy indexing.

**Strong baselines (День 15):**
- Random — обов'язковий, але слабкий baseline.
- **SBERT + LogReg** — 0.85-0.88 F1-macro на 3-class IMDb за 5000 random лейблами; **defense floor**.
- **Pre-trained DistilBERT-SST2** — ~91% на binary IMDb; proxy для 3-class.
- **RoBERTa-twitter-sentiment** (`cardiffnlp/twitter-roberta-base-sentiment-latest`) — 3-class native.
- Zero-shot LLM — 88-95%, але не reproducible через рік (API drift).
- **"Якщо твій AL не б'є SBERT+LogReg — нема PhD-внеску."**

**Seed selection (День 16):**
- Seed = "первинне розмічене ядро", типово 500 прикладів.
- **Random seed** — простий, fast; може дати homogeneous coverage.
- **Diversity seed** через k-means(500) на SBERT-ембедінгах — рівномірне покриття semantic space; +2-5% F1 на ранніх ітераціях.
- **Cold-start problem** = перша ітерація AL з мінімальним `|L|`, шумний scoring; diversity-seed зменшує його тривалість.
- Diversity-seed — **окремий ablation у PhD-paper'і**.

**Stratification + imbalance × AL (День 17):**
- Seed МУСИТЬ бути стратифікованим: proportional або balanced.
- **`StratifiedShuffleSplit` зберігає пропорції** dataset'у — це **не** balanced.
- На 65/25/10 IMDb рекомендується **balanced 167/167/166** seed.
- **Замкнене коло:** imbalance → bad calibration → wrong uncertainty → AL bias → more imbalance.
- **3 інструменти контролю:** stratified seed + class_weight у loss + batch-balancing у select з `min_per_class`.
- У `weak-al/`: лише `_stratified_initial_mask()` через `StratifiedShuffleSplit` (proportional).

**Project Day 18 (calibration + baselines):**
- Fine-tune DistilBERT на 167/167/166 balanced seed (3 epochs, LR=2e-5).
- ECE pre-calibration на test = 0.08-0.15 (over-confident).
- Temperature scaling: `T* ≈ 1.5-2.5`; ECE post = 0.03-0.06.
- Accuracy preserved після temperature scaling (sanity-check argmax).
- Таблиця "baselines comparison" з F1-macro і ECE — слайд "Baselines" + "Calibration" у paper'і.
- На 500-seed SBERT+LogReg може бути сильнішим за fine-tuned DistilBERT — це **очікувано** у data-scarce regime.
</details>

## 🃏 Блок 2: Flashcard rapid-fire (30 хв)
Прогон **усіх** flashcards з Днів 09-18 (≈70 карт). Маркування:
- 🟢 згадав за <5с → пропусти
- 🟡 загаявся → повтори завтра вранці
- 🔴 не згадав → повтори завтра + перечитай файл цього дня

### Calibration (Day 09) — 10 карт

| # | Q | A |
|---|---|---|
| 1 | Що таке калібровка моделі? | Відповідність передбаченої впевненості реальній частоті правильних відповідей у групі такої confidence. |
| 2 | Що таке reliability diagram? | Графік `conf vs acc` по бінах; ідеальна калібровка = точки на діагоналі. |
| 3 | Формула ECE? | `ECE = Σ_m (|B_m|/n) · |acc(B_m) - conf(B_m)|`, `M=10-15` бінів. |
| 4 | Скільки бінів `M` зазвичай у ECE? | 10-15 (рівної ширини на `[0, 1]`). |
| 5 | Що таке temperature scaling? | `p = softmax(z/T)`; `T>0` навчається на val set'і мінімізацією NLL. |
| 6 | Чи змінює temperature scaling accuracy? | Ні. `argmax` не залежить від `T>0`. |
| 7 | Що таке Platt scaling? | `p = σ(a·z + b)` — логістична регресія поверх logits; альтернатива TS. |
| 8 | Чому без калібровки Entropy/Margin/LC деградують? | Over-confident модель → однакова низька ентропія на всі приклади → AL = Random. |
| 9 | Прийнятний ECE для PhD? | `≤ 0.05` (5%). |
| 10 | Де калібрується `T` і де рахується ECE? | `T` — на val; ECE — на окремому test (інакше leakage). |

### Math: Entropy (Day 10) — 10 карт

| # | Q | A |
|---|---|---|
| 11 | Формула Shannon's entropy? | `H(X) = -Σ p(x) · log_2 p(x)` (у бітах). |
| 12 | Одиниці виміру ентропії? | `log_2` → біти (ML); `log_e` → нати; `log_10` → бани. |
| 13 | `H([0.5, 0.5])`? | **1 біт** — максимум для binary. |
| 14 | `H([0.99, 0.01])`? | **≈ 0.081 біт** — майже визначений. |
| 15 | `H([1, 0])`? | **0 біт** — детермінований. |
| 16 | Максимальна ентропія для K-class? | `log_2 K` (рівномірний розподіл). |
| 17 | Чому в `H` фігурує `-log p`? | Це "сюрприз" події: рідкі несуть багато інформації, очікувані — мало. |
| 18 | Конвенція `0 · log 0`? | `= 0` (граничний перехід). |
| 19 | Як AL використовує ентропію? | Обирає приклади з найвищою `H(P(y|x))`. |
| 20 | Передумова для застосування `H` в AL? | Калібровка моделі. |

### Math: k-means / k-Center (Day 11) — 11 карт

| # | Q | A |
|---|---|---|
| 21 | Що таке Lloyd's algorithm? | Класичний k-means: alternating assign (E) + update centroids (M). |
| 22 | k-means objective? | `J = Σ ‖x - μ‖²` — сума квадратів відстаней до центроїдів. |
| 23 | k-Center objective? | `J = max_x min_c ‖x - c‖` — мінімізувати найгіршу відстань. |
| 24 | k-means++ approximation guarantee? | `E[J] ≤ 8(ln k + 2) · J_OPT` — O(log k). |
| 25 | k-Center greedy approximation guarantee? | **2-approximation** детерміністично. |
| 26 | Як k-means++ обирає наступний центр? | З ймовірністю `P(x) ∝ D(x)²`. |
| 27 | Як k-Center greedy обирає наступний центр? | `argmax min-distance` — найвіддаленіша точка. |
| 28 | Яка AL-стратегія використовує k-means++? | **BADGE** (Ash et al., 2020). |
| 29 | Яка AL-стратегія використовує k-Center? | **CoreSet** (Sener & Savarese, 2018). |
| 30 | `k` у diversity-AL = ? | `k = budget` на ітерацію (не num_classes). |
| 31 | Чому k-Center "схильний" до outliers? | Бо `argmax min-distance` завжди виокремлює найвіддаленіші. |

### AL Intro (Day 12) — 10 карт

| # | Q | A |
|---|---|---|
| 32 | Що таке Active Learning? | Парадигма ML, де модель сама обирає, які приклади мітити наступними. |
| 33 | Які 4 типи AL? | Pool-Based, Stream-Based, Query Synthesis, Membership Query. |
| 34 | Який тип AL у нашому проєкті? | Pool-Based — IMDb статичний корпус. |
| 35 | Канонічна оглядова по AL? | Settles, B. (2010) "Active Learning Literature Survey", CS-TR-1648. |
| 36 | Cold-start retraining? | Кожна ітерація — з нуля (pretrained checkpoint); повільно, без bias. |
| 37 | Warm-start retraining? | Fine-tune з ваг попередньої ітерації; швидко, накопичує bias. |
| 38 | Що обрано у `weak-al/`? | Cold-start — для відтворюваності. |
| 39 | 5 кроків Pool-Based AL loop? | Train → Score → Select top-K → Query Oracle → Augment Labeled. |
| 40 | Чому AL не магія? | Економія йде з selection bias на користь корисних прикладів. |
| 41 | Чому query synthesis майже не для NLP? | Згенеровані тексти нечитабельні. |

### Pool-Based AL Loop (Day 13) — 9 карт

| # | Q | A |
|---|---|---|
| 42 | Де у loop "вмикається" стратегія? | На кроці 2 (Score Pool) — `strategy.query(...)`. |
| 43 | 3 stopping criteria? | Budget, plateau, target. |
| 44 | Який stop у `weak-al/`? | Лише budget-based. |
| 45 | Чому test set never touched? | Інваріант для чесної evaluation; його порушення = defense-killer. |
| 46 | Як зберігаємо labeled vs unlabeled? | Boolean mask `labeled_mask: np.ndarray[bool]`. |
| 47 | Trade-off batch_size = 1 vs 200? | 1 — найкраща якість, неможливо дорого; 200 — стандарт production. |
| 48 | Ітерацій при budget=5000, seed=500, batch=200? | 22 повних + 1 часткова з batch=100. |
| 49 | Чому in-place `labeled_mask[idx] = True`? | Щоб уникнути рестарту посилань між компонентами. |
| 50 | Що таке AULC? | Area Under Learning Curve — головна агрегована метрика AL. |

### Oracle (Day 14) — 6 карт

| # | Q | A |
|---|---|---|
| 51 | Що таке oracle у AL? | Компонент, що повертає правильні лейбли для запитуваних прикладів. |
| 52 | Файл реалізації? | `weak-al/src/weak_al/oracle/auto.py` — клас `AutoOracle`. |
| 53 | Конверсія rating → sentiment? | `1-4 → neg (0)`, `5-6 → neu (1)`, `7-10 → pos (2)`. |
| 54 | Кореляція rating ↔ sentiment? | ~0.85 за літературою. |
| 55 | Що таке noisy oracle? | Oracle з ймовірністю шуму `p`; повертає random label з ймовірністю `p`. |
| 56 | Як стратегії реагують на noisy oracle? | Entropy деградує сильніше; BADGE/CoreSet стійкіші. |

### Strong Baselines (Day 15) — 7 карт

| # | Q | A |
|---|---|---|
| 57 | 3 категорії strong baselines? | (1) SBERT+LogReg; (2) pre-trained sentiment; (3) zero-shot LLM. |
| 58 | F1-macro SBERT+LogReg на 3-class IMDb? | 0.85-0.88 за 5000 лейблів. |
| 59 | Pre-trained binary IMDb baseline? | `distilbert-base-uncased-finetuned-sst-2-english` — ~91% accuracy. |
| 60 | Pre-trained 3-class baseline? | `cardiffnlp/twitter-roberta-base-sentiment-latest`. |
| 61 | Чому Random недостатньо? | Не відповідає, чи AL б'є простий no-AL pipeline. |
| 62 | Обов'язковий параметр LogReg на 65/25/10? | `class_weight="balanced"`. |
| 63 | Чому zero-shot LLM не повний replacement? | API drift, cost, не reproducible. |

### Seed Selection (Day 16) — 5 карт

| # | Q | A |
|---|---|---|
| 64 | Що таке seed у AL? | Первинне розмічене ядро (типово 500) для першого тренування. |
| 65 | Diversity seed — алгоритм? | k-means(500) на SBERT → 1 точка з кожного кластера (найближча до центра). |
| 66 | Виграш diversity-seed над random? | +2-5% F1 на ранніх ітераціях. |
| 67 | Cold-start problem? | Початкова ітерація з малим `|L|`, де model шумна → AL scoring шумний. |
| 68 | Чому `init="k-means++"`? | Smart seeding, O(log k); інакше random-init нестабільний. |

### Stratification + Imbalance × AL (Day 17) — 6 карт

| # | Q | A |
|---|---|---|
| 69 | Stratified seed — що це? | Seed з гарантованим розподілом за класами (proportional/balanced). |
| 70 | Чим proportional від balanced? | Proportional зберігає пропорції dataset; balanced — рівна кількість на клас. |
| 71 | Що робить `StratifiedShuffleSplit`? | Proportional stratification (НЕ balanced). |
| 72 | 3 інструменти контролю imbalance × AL? | (1) stratified seed; (2) class_weight у loss; (3) batch-balancing з min_per_class. |
| 73 | Замкнене коло "imbalance × AL"? | Bad calib → wrong uncertainty → AL bias → more imbalance → bad calib. |
| 74 | Balanced seed розподіл для 500 на 3-class? | 167/167/166 (приблизно рівна кількість на клас). |

## 🎨 Блок 3: Mind-map (10 хв)
Намалюй **на папері** концептуальну карту:

- **Центр:** "Active Learning"
- **5 гілок:**
  - **Theory** → визначення AL, типи (pool/stream/synthesis/membership), Settles 2010, warm/cold start
  - **Loop** → 5 кроків (Train → Score → Select → Query → Augment), stopping criteria (budget/plateau/target), test set isolation
  - **Oracle** → real vs simulated, rating→sentiment mapping, noisy oracle, limitations
  - **Seed** → random vs diversity (k-means), stratification (proportional vs balanced), cold-start problem
  - **Baselines** → Random, SBERT+LogReg, pre-trained DistilBERT-SST2, zero-shot LLM

**Лінії зв'язку з підписами** (приклади):
- **Theory → Loop:** "AL paradigm реалізована як 5-step loop"
- **Loop → Oracle:** "крок 4 (Query) викликає oracle.query()"
- **Calibration → Entropy → AL:** "без temperature scaling → Entropy ≈ Random"
- **k-means → BADGE:** "Day 11 готує математику для Day 27 BADGE"
- **k-Center → CoreSet:** "Day 11 → Day 26 CoreSet"
- **Imbalance × AL coupling:** "stratified seed розриває коло"
- **Baselines → Defense:** "якщо AL не б'є SBERT+LogReg — захист під сумнівом"

Сфотографуй карту і додай у власну "пам'ять-теку" для періодичного перегляду перед defense.

## 🎤 Блок 4: Teach-it-back (15 хв)
Запиши (голосом або письмово) **7-хвилинне пояснення Phase 2+3a** для уявного PhD-колеги з суміжної сфери (CV-research, не sentiment):

Орієнтовний скелет:
1. **(1 хв) Чому AL:** як AL дозволяє в 5-10× зменшити витрати на лейбли; типи AL; чому pool-based для NLP/sentiment.
2. **(1.5 хв) Loop:** 5 кроків, де strategy "вмикається", як test set ізольовано; cold-start retraining у `weak-al/`.
3. **(1 хв) Oracle:** симульований oracle, mapping `rating → sentiment`, ~15% шуму через imperfect proxy; чому це чесно у Limitations.
4. **(1 хв) Calibration:** ECE, temperature scaling, **критична** передумова для uncertainty-AL.
5. **(1 хв) Seed + Imbalance:** stratified seed (167/167/166), три інструменти проти imbalance × AL coupling.
6. **(1 хв) Baselines:** Random, SBERT+LogReg, pre-trained sentiment, zero-shot LLM; defense-floor "якщо AL не б'є — нема внеску".
7. **(0.5 хв) PhD-зв'язок:** все вище — фундамент для Phase 4 (Days 20-31: BADGE, CoreSet, Entropy, QBC, BALD).

Критерій успіху: пояснення без жаргону, з аналогіями (учень-острів-репетитор-фрукти), з чіткою наративою "чому → що → як → де".

## 🔥 Слабкі місця → план
- [ ] 🔴 картки → завтра вранці повторити (перші 15 хв дня).
- [ ] Найслабша тема (наприклад, `imbalance × AL замкнене коло` або `temperature scaling процедура`) → перечитати конкретний файл сьогодні ввечері 20 хв.
- [ ] Якщо плутаєш k-means++ vs k-Center → передивись Day 11 reliability table порівняння (рядки 38-41).
- [ ] Додати додаткові flashcards-якорі для забутого (приклад: якщо не пам'ятав конверсію rating → sentiment, створи картку "5-6 → ?").
- [ ] Зробити mini-quiz на Anki: усі 74 картки в режимі "хардкор" — 3 правильні підряд = переходять у довгий ритм.

**Червоні прапорці, якщо:**
- Понад 20 🔴 карток → пройти Phase 2+3a заново (це 10 днів × 1.5 год — не страшно перед Phase 4, де стратегії стануть конкретні).
- Не можеш пояснити різницю warm-start vs cold-start retraining за 30с → перечитай Day 12 з блок "Як працює формально → Warm-start vs cold-start".
- Не пам'ятаєш формулу ECE → перечитай Day 09.
- Не пам'ятаєш конверсію rating → sentiment з ходу → Day 14.

## 🎓 PhD-зв'язок
Phase 3a — це **частина "Methodology" розділу paper'у**, на якій стоятиме весь Phase 4 (AL strategies). Без консолідації:
- Не зможеш чесно відповісти на defense-питання "чому ваш AL стартує саме з цього seed?".
- Не зможеш аргументувати, що "ваші уncertainty-результати дійсно інформативні, а не шум" — без розуміння калібровки.
- Не зможеш позиціонувати свій AL-внесок проти strong baselines.

**Слайди paper'у, що мають coverage у Phase 2+3a:**
- Methodology → Calibration → Day 09
- Methodology → AL setup → Days 12, 13
- Methodology → Oracle → Day 14
- Methodology → Baselines → Day 15
- Methodology → Initialization (seed) → Days 16, 17
- Results → Calibration table → Day 18 (PROJECT)
- Limitations → simulated oracle + class imbalance → Days 14, 17

**Захист**: рецензент може почати з кожного з цих слайдів. Готуй відповіді тут і зараз, поки матеріал ще свіжий — Phase 4 додасть ще 12 нових концептів, і чистого "ментального RAM" на повторення Phase 2+3a залишиться менше.

---

> **Готовий до Phase 4?** Відкрий [`20_uncertainty_lc_margin.md`](20_uncertainty_lc_margin.md) — першу конкретну AL-стратегію. Перед цим зробив усі 🔴 картки сьогоднішнього review? Якщо ні — спочатку вони, потім Day 20.
