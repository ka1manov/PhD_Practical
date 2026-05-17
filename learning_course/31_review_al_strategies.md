# День 31 [🔁 REVIEW]: Консолідація Phase 3b — AL Strategies (Days 20-30)

## 🎯 Ціль дня
Активне згадування Днів 20-30; виявити прогалини між AL-стратегіями (Uncertainty, Committee, Bayesian, Diversity, Hybrid), failure modes і SSL alternative; зміцнити зв'язки. Це фундамент для Phase 5+ (practical experiments + AL+SSL combinations).

## ⏱ Час
~90-120 хв (можна розбити на 2 сесії: 45 ранок + 45-75 вечір).

## 🧠 Блок 1: Free Recall (25 хв)
**Без підглядання** на чистому аркуші напиши все, що пам'ятаєш з Днів 20-30. Структуруй у 6 розділів:

1. **Uncertainty Sampling** (LC, Margin, Entropy — формули, binary equivalence, multi-class differences)
2. **Query By Committee** (vote entropy, bootstrap, echo chamber, K=5)
3. **Bayesian AL** (BALD, MC-Dropout, mutual information, epistemic vs aleatoric)
4. **Diversity AL** (CoreSet, k-Center greedy, generalization bound)
5. **Hybrid AL** (BADGE, gradient embeddings, k-means++ seeding, uncertainty + diversity)
6. **Pitfalls + SSL** (6 failure modes, AL vs SSL, FixMatch baseline)

Дай собі 20 хв на recall, потім 5 хв на порівняння з підсумком нижче.

<details>
<summary>Підсумок ключових концептів (25 bullet points)</summary>

**Uncertainty Sampling (Days 20-21):**
- **LC formula:** `score_i = 1 - max_c p(c|x_i)` — топ-1 ймовірність.
- **Margin formula:** `score_i = 1 - (p_top1 - p_top2)` — розрив топ-2.
- **Entropy formula:** `score_i = -Σ p_c log p_c` — Shannon's H.
- **На binary (C=2): LC ≡ Margin ≡ Entropy** — усі моноtonнi функції від `p_1`.
- **На C ≥ 3 Margin кращий за LC і Entropy** на нашому AGNews (Margin 0.807, Entropy 0.793, LC 0.789).
- Усі три потребують каліброваної моделі (Day 09).
- Складність `O(|U| · C)`, дешева.

**Query By Committee (Day 22):**
- **VE formula:** `VE(x) = -Σ (V_c/K) log(V_c/K + eps)` над розподілом голосів.
- **K=5** standard; bootstrap-bagging для diversity (~63% унікальних на члена).
- **Theoretical:** Freund et al. 1997 — `O(log 1/ε)` запитів у realizable case.
- **Echo chamber failure mode:** при |L|<100 всі члени конвергують → QBC = Random.
- На AGNews QBC AULC = 0.709 — **програє Random** через echo chamber.
- Cost: 5× single-model.

**Bayesian AL — BALD (Days 24-25):**
- **BALD score:** `H[E_θ p] - E_θ[H p]` — mutual information `I(Y; θ | x, D)`.
- **Перший член:** total uncertainty (Entropy of mean). **Другий:** aleatoric (mean of entropies). **Різниця:** epistemic.
- **MC-Dropout:** `model.train()` + T forward passes ≈ posterior sampling (Gal & Ghahramani 2016).
- **T=20, p_dropout=0.3** standard.
- **Найпоширеніша помилка:** забути `model.train()` → BALD=0 для всіх.
- На AGNews BALD AULC = 0.591 — **катастрофічний програш** у low-budget MLP.

**Diversity AL — CoreSet (Day 26):**
- **Objective:** `min_S max_x min_s ||φ(x) - φ(s)||_2` — k-center radius.
- **k-Center greedy:** farthest-first traversal; 2-approximation (Gonzalez 1985).
- **Generalization bound:** `Loss(θ, U) ≤ Loss(θ, L) + 2β · δ(L)` (Sener & Savarese 2018).
- **Model-agnostic:** не потребує `predict_proba`. Стійкий до калібровки і noisy oracle.
- На AGNews CoreSet AULC = 0.776 — програє Random (точки-outliers = легкі для класифікації).
- Cost: O(P·L·D) initial + O(b·P) greedy.

**Hybrid AL — BADGE (Day 27):**
- **Gradient embedding:** `g(x) = (p̂ - e_ŷ) ⊗ h(x)` ∈ R^{C·d}.
- **Норма `||g||`** = uncertainty; **напрямок** = feature+class identity.
- **Batch selection:** k-means++ seeding на gradient embeddings.
- **Approximation guarantee:** O(log k) для k-means objective (Arthur & Vassilvitskii 2007).
- На AGNews BADGE AULC = 0.790 — ≈ Random (перевага розкривається на >500 labels).
- Pseudo-label hallucination — failure mode при |L|<50.

**Pitfalls (Day 29):**
- **6 failure modes:** cold-start, poor calibration, redundancy, noisy oracle, distribution shift, model transfer.
- **Cold-start (<200):** усі крім CoreSet/Random страждають.
- **Poor calibration:** BALD катастрофічний; Entropy сильно; Margin слабше.
- **Echo chamber у QBC:** echo of identical bootstrap models.
- **Lowell et al. EMNLP 2019:** AL ranking ≠ переноситься між моделями (model transfer failure).
- **Publication bias** ~30% AL overestimate.

**AL vs SSL (Day 30):**
- **SSL** використовує unlabeled data через pseudo-labels/consistency regularization.
- **FixMatch (Sohn et al. NeurIPS 2020):** 94% CIFAR-10 з 250 labels — SOTA SSL.
- AL і SSL — **доповнення**, не суперники. Combinations (CSAL, CLUE, PEEL) dominate 2021-2024.
- AL виграє SSL у imbalanced data, high-stakes domains, poor augmentation, audit-trail.
- PhD-обов'язок: порівнювати AL з SSL baseline.

</details>

## 🃏 Блок 2: Flashcard rapid-fire (30 хв)
Прогон **усіх** flashcards з Днів 20-30 (~80-90 карт). Маркування:
- 🟢 згадав за <5с → пропусти
- 🟡 загаявся → повтори завтра вранці
- 🔴 не згадав → повтори завтра + перечитай файл цього дня

### Uncertainty: LC + Margin (Day 20) — 10 карт

| # | Q | A |
|---|---|---|
| 1 | Формула LC? | `score_i = 1 - max_c p(c|x_i)`. |
| 2 | Формула Margin? | `score_i = 1 - (p_top1 - p_top2)`. |
| 3 | Чому LC ≡ Margin на binary? | `Margin = 2·LC` — моноtonнa функція від `p_1`. |
| 4 | Чому Margin кращий на multi-class? | Бачить топ-2 розрив; LC — лише топ-1. |
| 5 | Складність LC/Margin? | `O(|U| · C)` — один forward pass. |
| 6 | Передумова застосування? | Калібрована модель (ECE ≤ 0.05). |
| 7 | Уникають LC/Margin redundancy? | Ні — можуть обрати 200 схожих. |
| 8 | AULC Margin vs LC на AGNews? | Margin=0.807, LC=0.789. |
| 9 | AULC LC vs Margin на IMDb (binary)? | Обидва 0.7049 — ідентичні. |
| 10 | Файл реалізації? | `weak-al/al_strategies/uncertainty.py:LeastConfidence, MarginSampling`. |

### Uncertainty: Entropy (Day 21) — 10 карт

| # | Q | A |
|---|---|---|
| 11 | Формула Entropy? | `score_i = -Σ p_c · log(p_c + eps)`. |
| 12 | Конвенція `0 · log 0`? | `= 0`; у коді `+ eps`. |
| 13 | Max entropy для K-class? | `log K` при uniform `p`. |
| 14 | Чому на binary LC ≡ Margin ≡ Entropy? | Усі — моноtonнi функції від `p_1`. |
| 15 | Чому Entropy найкрихкіша до калібровки? | Use of всіх K координат — over-confident → всі ≈ 0. |
| 16 | На AGNews хто кращий: Entropy чи Margin? | Margin (0.807 vs 0.793). |
| 17 | Теоретичне обґрунтування Entropy? | Shannon's information theory. |
| 18 | Складність Entropy? | `O(|U| · C)` — як LC. |
| 19 | Що враховує Entropy на C ≥ 3 проти LC? | Усі K координат, а не лише топ-1. |
| 20 | Файл реалізації? | `weak-al/al_strategies/uncertainty.py:EntropySampling`. |

### QBC (Day 22) — 10 карт

| # | Q | A |
|---|---|---|
| 21 | Що таке QBC? | Ensemble-based AL: K моделей голосують, обираємо max disagreement. |
| 22 | Vote Entropy formula? | `VE = -Σ_c (V_c/K) · log(V_c/K + eps)`. |
| 23 | Стандартний K? | 5 (літ. стандарт). |
| 24 | Bootstrap principle? | `|L|` прикладів з повторенням → ~63% унікальних. |
| 25 | Складність QBC? | 5× single-model (K=5 тренувань). |
| 26 | Першоджерело QBC? | Seung et al. (1992) "Query by Committee" COLT. |
| 27 | Theoretical guarantee QBC? | `O(log 1/ε)` запитів у realizable (Freund 1997). |
| 28 | Echo chamber? | При |L|<100 всі K членів конвергують → VE≈0 → QBC=Random. |
| 29 | AULC QBC vs Random на AGNews? | QBC=0.709 < Random=0.796. |
| 30 | Файл реалізації? | `weak-al/al_strategies/qbc.py`. |

### BALD: concept + math (Days 24-25) — 15 карт

| # | Q | A |
|---|---|---|
| 31 | Epistemic uncertainty? | Невизначеність через брак даних; AL **хоче**. |
| 32 | Aleatoric uncertainty? | Невизначеність через шум; AL **уникає**. |
| 33 | BALD-score formula? | `BALD(x) = H[E_θ p] - E_θ H[p]` — mutual information. |
| 34 | Перший член BALD = ? | Predictive entropy = total uncertainty. |
| 35 | Другий член BALD = ? | Expected entropy = aleatoric. |
| 36 | Різниця = ? | Epistemic uncertainty — що AL хоче. |
| 37 | MC-Dropout — як працює? | `model.train()` + T forward passes ≈ posterior sampling. |
| 38 | Standard T? | 20 (sweet spot accuracy-cost). |
| 39 | Standard `p_dropout`? | 0.3 для MLP. |
| 40 | Чому Bald=0 при T=1? | Degenerate: H[p] - H[p] = 0. |
| 41 | BALD-score при passes maximally розходяться? | `log K` (max epistemic). |
| 42 | Найпоширеніша помилка BALD? | Забути `model.train()` → BALD=0 для всіх. |
| 43 | Першоджерело BALD? | Houlsby et al. (2011). |
| 44 | Hу обґрунтував MC-Dropout? | Gal & Ghahramani, ICML 2016. |
| 45 | AULC BALD vs Random на AGNews? | BALD=0.591 < Random=0.796 (катастрофа). |

### CoreSet (Day 26) — 10 карт

| # | Q | A |
|---|---|---|
| 46 | Що таке CoreSet? | Pure-diversity AL: точки максимально віддалені від labeled у feature space. |
| 47 | k-Center objective? | `min_S max_x min_s ||φ(x) - φ(s)||_2`. |
| 48 | k-Center greedy approximation? | 2-approximation (Gonzalez 1985). |
| 49 | Generalization bound? | `Loss(θ, U) ≤ Loss(θ, L) + 2β · δ(L)` (Sener & Savarese 2018). |
| 50 | Чи потрібен model? | **Ні** — model-agnostic. |
| 51 | Чи залежить від калібровки? | Ні. |
| 52 | Pool subsampling розмір? | 10_000 standard. |
| 53 | Коли CoreSet виграє? | Cold-start (<50), noisy oracle, regression, continual learning. |
| 54 | AULC CoreSet vs Random на AGNews? | CoreSet=0.776 < Random=0.796. |
| 55 | Файл реалізації? | `weak-al/al_strategies/coreset.py`. |

### BADGE (Day 27) — 10 карт

| # | Q | A |
|---|---|---|
| 56 | Що таке BADGE? | Batch Active learning by Diverse Gradient Embeddings (Ash et al. NeurIPS 2020). |
| 57 | Gradient embedding formula? | `g(x) = (p̂ - e_ŷ) ⊗ h(x)` ∈ R^{C·d}. |
| 58 | Що означає `δ = p̂ - e_ŷ`? | Closed-form градієнт CE loss по weights останнього шару. |
| 59 | Норма `||g||` ↔ ? | Uncertainty (велика при uniform p̂). |
| 60 | Напрямок `g/||g||` ↔ ? | Feature+class identity. |
| 61 | Як BADGE обирає batch? | k-means++ seeding на gradient embeddings. |
| 62 | BADGE approximation guarantee? | O(log k) (Arthur & Vassilvitskii 2007). |
| 63 | BADGE vs CoreSet — у чому різниця? | CoreSet: `φ`. BADGE: `δ ⊗ φ` (feature × uncertainty). |
| 64 | Cold-start failure BADGE? | Pseudo-label hallucination → noisy gradient embeddings. |
| 65 | AULC BADGE на AGNews? | 0.790 ≈ Random (перевага на >500 labels). |

### Pitfalls + SSL (Days 29-30) — 10 карт

| # | Q | A |
|---|---|---|
| 66 | 6 failure modes AL? | Cold-start, calibration, redundancy, noisy oracle, distribution shift, model transfer. |
| 67 | Cold-start failure: стійкий метод? | CoreSet (model-agnostic) та Random. |
| 68 | Poor calibration: катастрофічний метод? | BALD; також Entropy. |
| 69 | Model transfer failure? | AL ranking ≠ переноситься між MLP/CNN/BERT (Lowell et al. 2019). |
| 70 | Що таке SSL? | Semi-Supervised Learning: використовує unlabeled через pseudo-labels/consistency. |
| 71 | FixMatch — хто і коли? | Sohn et al., NeurIPS 2020. |
| 72 | FixMatch accuracy на CIFAR-10 з 250 labels? | ~94%. |
| 73 | Чому AL і SSL не суперники? | Доповнення: AL обирає що мітити, SSL використовує unlabeled. |
| 74 | AL виграє SSL у яких сценаріях? | Imbalanced data, high-stakes, poor augmentation, audit-trail. |
| 75 | AL+SSL combinations? | CSAL, CLUE, PEEL (2021-2024). |

## 🎨 Блок 3: Mind-map (15 хв)

Намалюй **на папері** концептуальну карту:

- **Центр:** "AL Strategies"
- **6 гілок:**
  - **Uncertainty** → LC (`1 - max p`) | Margin (`1 - (p1 - p2)`) | Entropy (`-Σ p log p`); на binary ≡ , на multi-class Margin > Entropy > LC
  - **Committee (QBC)** → 5 bootstrap MLPs + vote entropy; echo chamber failure
  - **Bayesian (BALD)** → MC-Dropout T=20 + mutual information; epistemic vs aleatoric decomposition
  - **Diversity (CoreSet)** → k-Center greedy + 2-approximation; model-agnostic; generalization bound
  - **Hybrid (BADGE)** → gradient embeddings `(p̂-e_ŷ) ⊗ h` + k-means++ seeding; uncertainty AND diversity в одному
  - **Alternatives (SSL)** → FixMatch + self-training + consistency regularization; combinations AL+SSL

**Лінії зв'язку з підписами:**
- **Uncertainty → BALD:** "BALD = Entropy mins aleatoric component"
- **QBC → BALD:** "BALD = Bayesian QBC з MC-Dropout"
- **CoreSet → BADGE:** "BADGE = CoreSet у gradient space + uncertainty"
- **k-means++ → BADGE:** "Day 11 готує математику для Day 27"
- **k-Center → CoreSet:** "Day 11 → Day 26"
- **All → Pitfalls:** "усі мають свої failure modes"
- **AL → SSL:** "complementary, not competitors"
- **Margin → Defense:** "якщо складніша стратегія не б'є Margin — нема внеску"

Сфотографуй карту і додай у "пам'ять-теку" для defense-revision.

## 🎤 Блок 4: Teach-it-back (15 хв)
Запиши (голосом або письмово) **7-хвилинне пояснення Phase 3b** для уявного PhD-колеги:

Орієнтовний скелет:

1. **(1 хв) Uncertainty (LC/Margin/Entropy):** 3 формули, ідентичність на binary, перевага Margin на multi-class через топ-2 розрив.

2. **(1.5 хв) QBC + Bayesian:** ансамбль через bootstrap (QBC) → ансамбль через MC-Dropout (BALD). Spotted decomposition epistemic-aleatoric у BALD. Echo chamber failure QBC, MC-Dropout failure BALD.

3. **(1.5 хв) Diversity + Hybrid:** CoreSet pure-coverage; BADGE поєднує uncertainty (`δ`) і diversity (`h`) через outer product gradient embedding. k-means++ seeding як elegantне рішення redundancy.

4. **(1 хв) Pitfalls:** 6 failure modes. 3 з 7 стратегій програли Random на AGNews — це **documented**, не embarrassment.

5. **(1 хв) AL vs SSL:** FixMatch 94% CIFAR-10 з 250 labels. AL і SSL — доповнення, не суперники. Combinations dominate 2021-2024.

6. **(1 хв) PhD-зв'язок:** Strategies-таблиця у Results-секції; Margin/BADGE — main candidates; QBC/BALD/CoreSet — documented failure modes + theoretical baselines; SSL — must-have comparison.

Критерій успіху: пояснення без жаргону, з аналогіями (медичний консиліум, репетитор, пожежні депо), з чіткою наративою "коли який метод працює".

## 🔥 Слабкі місця → план
- [ ] 🔴 картки → завтра вранці повторити (перші 15 хв дня).
- [ ] Найслабша тема (наприклад, `BALD math` або `BADGE outer product`) → перечитати конкретний файл сьогодні ввечері 20 хв.
- [ ] Якщо плутаєш epistemic vs aleatoric → передивись Day 24 examples (студент A vs B аналогія).
- [ ] Якщо не пам'ятаєш доведення LC≡Margin на binary → Day 20 sec. "Еквівалентність на binary".
- [ ] Якщо не пам'ятаєш різницю BADGE vs CoreSet → Day 27 sec. "BADGE vs CoreSet — у чому різниця".
- [ ] Mini-quiz на Anki: усі ~75 карток у режимі "хардкор" — 3 правильні підряд = переходять у довгий ритм.

**Червоні прапорці, якщо:**
- Понад 20 🔴 карток → пройти Days 20-30 заново (це 11 днів × 1.5 год — досить швидко перед Phase 4).
- Не можеш пояснити різницю BALD vs QBC за 30с → перечитай Days 22 + 24.
- Не пам'ятаєш formula BADGE gradient embedding → Day 27 (центральна формула роботи).
- Не пам'ятаєш 6 failure modes → Day 29 (defense-critical).
- Не можеш аргументувати "чому ваш AL потрібен, коли є FixMatch" → Day 30 (defense-critical).

## 🎓 PhD-зв'язок
Phase 3b — це **частина "Methods" + "Results" розділів paper'у**. Без консолідації:
- Не зможеш чесно відповісти на defense-питання "які 7 стратегій ви тестували?".
- Не зможеш аргументувати, чому Margin або BADGE — твоя main strategy.
- Не зможеш позиціонувати свій AL проти SSL alternative.
- Не зможеш ховати failure modes за "lucky seed".

**Слайди paper'у, що мають coverage у Phase 3b:**
- Methods → AL Strategies → Days 20-27
- Methods → Failure Mode Analysis → Day 29
- Methods → SSL Baseline Comparison → Day 30
- Results → Learning Curves Comparison (Random vs 6 strategies) → Days 23, 28
- Results → AULC Table з std ± 3 seeds → Day 28
- Discussion → Documented Failures (QBC echo chamber, BALD MC-Dropout collapse, CoreSet pseudo-outliers) → Day 29
- Discussion → AL vs SSL Positioning → Day 30
- Limitations → Model Transfer + Publication Bias → Day 29

**Захист**: рецензент може почати з кожного зі цих слайдів. Готуй відповіді тут і зараз, поки матеріал свіжий. Phase 4 (наступна) додасть extension topics (DistilBERT-AL, BERT-BALD, deep ensembles) — і ментального RAM на повторення цих 11 днів буде менше.

---

> **Готовий до Phase 4?** Перед тим: завершив усі 🔴 картки сьогоднішнього review? Чи зможеш у 30 секунд пояснити: (а) чому LC≡Margin на binary; (б) чому Margin > Entropy на AGNews; (в) чому QBC failed на |L|<100; (г) чому BADGE = `δ ⊗ h`; (д) як ваш AL пов'язаний з FixMatch. Якщо так — **погоди на Phase 4** (DistilBERT-AL, BERT-BALD, deep ensembles). Якщо ні — спочатку 🔴 картки.

**Phase 3b complete:**
- ✅ 11 нових концептів освоєно (Days 20-30).
- ✅ 7 AL-стратегій (Random + LC + Margin + Entropy + QBC + BALD + CoreSet + BADGE) розібрано теоретично і у коді `weak-al/`.
- ✅ 6 failure modes documented + SSL alternative представлено.
- ✅ ~75 flashcards створено + переглянуто.
- ✅ Mind-map AL Strategies побудовано.

**Next:** Phase 4 — DistilBERT + AL у `databricks-final/`, BERT-BALD, deep ensembles, AL+SSL combinations.
