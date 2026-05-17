# День 30: AL vs Semi-Supervised Learning (SSL) — два підходи до low-label regime

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 29, AL pitfalls):** які 6 failure modes AL? Який з них — найбільш critical для PhD?
2. **З тижня тому (Day 27, BADGE):** як BADGE поєднує uncertainty і diversity? Формула gradient embedding?
3. **З 3 тижнів тому (Day 12, AL intro):** які 4 типи AL? Чому ми використовуємо pool-based?

<details>
<summary>Відповіді</summary>
1. Cold-start, poor calibration, redundancy, noisy oracle, distribution shift, model transfer failure. Critical для PhD: **model transfer** — AL результати на MLP не переносяться автоматично на BERT.
2. `g(x) = (p̂ - e_ŷ) ⊗ h(x)` — norm = uncertainty, direction = feature+class identity. k-means++ seeding обирає batch.
3. Pool-Based, Stream-Based, Query Synthesis, Membership Query. Pool-based — бо IMDb/AGNews статичні корпуси з чітко визначеним unlabeled pool.
</details>

> 🎯 **TL;DR:** **Semi-Supervised Learning (SSL)** використовує нерозмічені дані напряму (через pseudo-labels, consistency regularization). **Active Learning (AL)** обирає, що розмітити людині. **Не суперники, а доповнення.** FixMatch (Sohn et al. 2020) досягає 94% на CIFAR-10 з **250 лейблами без AL**. Якщо твоє paper не порівнює з SSL — ти не довів, що AL кращий за "просто use unlabeled data".

## ✨ Aha-moment
**FixMatch на CIFAR-10:** 250 labeled examples → **94% accuracy** (Sohn et al. 2020). Це **краще за більшість AL-методів** на тому самому бюджеті. **Без АНІЯКОГО AL.**

Якщо ти у PhD-paper'і пропонуєш AL і **не порівнюєш з SSL baseline** — це **defense-killer**: рецензент скаже "ваш AL марний, бо просто використати unlabeled data через FixMatch дає той самий або кращий результат". У AL-літературі 2020-2024 **обов'язково** порівнюватися з SSL.

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти **навчишся англійської мови** і маєш 10 годин у repетитора + 100 годин YouTube-відео без субтитрів. Дві стратегії:

**Стратегія A — Active Learning:** repетитор обирає **найскладніші** питання, які ти не знаєш, і дає тобі 10 годин розжовану відповідей. YouTube не використовується.

**Стратегія B — Semi-Supervised Learning (FixMatch):** ти дивишся 100 годин YouTube без вчителя. Сама модель твого мозку **намагається вгадати** субтитри (pseudo-labels) і навчатися на них. Repетитор не використовується.

**Стратегія C — AL + SSL combined:** ti дивишся 100 годин YouTube (SSL для general knowledge) AND repетитор дає 10 годин найскладнішого (AL для specific weak spots). **Найкращий результат.**

> 💡 **Аналогія:** AL = exhaustive expert tutoring (мало, але якісно). SSL = self-study з available materials (багато, неточно). Combined approach домінує на real-world projects.

## 📚 Розгортаємо тему

### Чому це важливо
**Низькоlabel learning ≠ AL.** У 2020-2024 SSL (FixMatch, MixMatch, ReMixMatch, FlexMatch) **домінує** в benchmarks на CIFAR-10/100, SVHN, IMDb, AGNews. Якщо твоє AL не perevazhuye SSL — публікація стає сумнівною.

У PhD: твій paper має **3 baselines рівні**:
1. **Random AL** — floor.
2. **Strong no-AL baseline** (SBERT+LogReg) — defense floor.
3. **SSL baseline** (FixMatch або self-training) — **must-have** comparison.

### Що таке SSL коротко

**Semi-Supervised Learning** використовує **обидва**: labeled `L` (мало) + unlabeled `U` (багато). Цільова функція:

```
L_total = L_supervised(θ; L) + λ · L_unsupervised(θ; U)
```

де `L_unsupervised` — це **trick**, що "змушує" модель навчатися з unlabeled. Три основні підходи:

#### 1. Self-Training / Pseudo-Labeling

Найпростіший: тренувати модель на `L`, передбачити мітки для `U` (= pseudo-labels), використати високо-confidence pseudo-labels як **додаткові training data**. Повторити.

**Pros:** простий, працює.
**Cons:** error amplification — wrong pseudo-labels → wrong gradients → wrong predictions → wrong pseudo-labels. Loop death.

#### 2. Consistency Regularization

Ідея: **predictions для x і augmented x** повинні бути схожі. Loss term: `||p(y|x) - p(y|aug(x))||²`. Це працює без міток.

**Приклади:** Pi Model (Laine & Aila 2017), Mean Teacher (Tarvainen & Valpola 2017).

#### 3. FixMatch (Sohn et al., NeurIPS 2020) — SOTA SSL

Поєднання: pseudo-labeling + consistency regularization з threshold.

```
L_unsup = Σ_{x ∈ U}  [max(p_weak(y|x)) > τ]  · CE(p_strong(y|x), argmax(p_weak(y|x)))
```

де:
- `weak(x)` — слабка аугментація (rotation, crop).
- `strong(x)` — сильна аугментація (RandAugment).
- `τ ≈ 0.95` — confidence threshold.

Інтерпретація: "якщо модель впевнена в pseudo-label на weak-augmented version (> 0.95), то requireні передбачити той самий клас на strong-augmented version".

**Результат:** 94% accuracy на CIFAR-10 з 250 labels, 86% з 40 labels. Гранично сильно.

### Comparison table: AL vs SSL

| Аспект | AL | SSL |
|---|---|---|
| Який ресурс використовує? | Human-time для annotation | Unlabeled data |
| Когнітивний cost | Високий (експерт-час) | Низький (compute-only) |
| Оптимальний regime | Цінні mítki, мало unlabeled | Дешеві unlabeled, мало labeled |
| Typical NLP accuracy на 250 labels | ~80-85% (CIFAR/AGNews) | ~90-94% (FixMatch CIFAR-10) |
| Bottleneck | Annotation budget | Quality of pseudo-labels |
| Helps with class imbalance? | Через class_weight | Через self-training (ризик amplification) |
| Combine with the other? | Yes (AL + SSL) | Yes (SSL + AL) |
| Best for | High-stakes domains (medical, legal) | Standard domains (web text, images) |

### Combinations: AL + SSL

**Insight:** AL вибирає, що розмітити; SSL використовує решту через pseudo-labels. **AL + SSL > AL or SSL.**

**Combined approaches:**

1. **CSAL (Consistency-based Semi-supervised AL):** Semi-supervised тренування + uncertainty-based query selection. Pham et al. 2021.

2. **CLUE (Clustering Using Loss Estimates):** Active Domain Adaptation + SSL pseudo-labels. Prabhu et al. 2021.

3. **PEEL (Pseudo-Labeling-Enhanced Active Learning):** SSL генерує pseudo-labels для high-confidence; AL обирає low-confidence для human annotation.

**Усі ці методи b'ють pure AL і pure SSL на CIFAR/IMDb benchmarks 2021-2024.**

### Як це впливає на твою PhD

**Чесний baseline сетап:**

1. **Random AL** (floor, ~0.79 AULC AGNews).
2. **SBERT+LogReg на 5000 random labels** (strong no-AL, ~0.85 F1).
3. **FixMatch на 250 labels** (SSL, ~0.85-0.90 F1 на AGNews).
4. **Ваш AL** (target: б'є усі три).
5. **Optional: AL+SSL combined** (extension paper, super-strong).

Якщо ваш AL не б'є FixMatch — **це не failure**, а documented finding: "AL useful у domains, де FixMatch не applicable (медичина, legal, low-augmentation regimes)".

### Чому ваш AL **може** б'є SSL у вашій конкретній задачі

1. **Augmentation challenge:** SSL потребує **strong data augmentation** (RandAugment для image, EDA для NLP). На sentiment з 3-class IMDb — augmentation складніша (synonym replacement, sentence shuffle), якість pseudo-labels гірша.

2. **Class imbalance:** На 65/25/10 imbalanced IMDb FixMatch може amplify majority class через high-confidence pseudo-labels. AL з diversity-seed і class_weight може бути robustніший.

3. **Domain-specific knowledge:** AL запитує конкретні examples (interpretable) — корисно у high-stakes domains, де audit trail важливий.

4. **Cold-start без unlabeled.** Якщо unlabeled pool теж малий — SSL не виграє.

### Типові пастки PhD на AL+SSL

- **Не порівнювати з SSL.** Defense-killer.
- **Порівнювати AL з naive self-training** замість FixMatch. Не sufficient — SOTA SSL = FixMatch/FlexMatch.
- **Думати, що AL і SSL — competitors.** Вони доповнюють одне одного.
- **Використовувати SSL для seed selection.** Це не SSL, це AL з SSL-features. Поясни чесно.
- **Запускати SSL без augmentation budget.** SSL потребує `n_strong_aug × |U|` computations — це **дорого**. Reportні compute cost.

## 🔑 Ключові факти
- 📌 **SSL** використовує unlabeled data напряму через pseudo-labels / consistency regularization.
- 📌 **AL** обирає, що розмітити людині — vibranta strategy на labeled selection.
- 📌 **FixMatch (Sohn et al. NeurIPS 2020):** 94% CIFAR-10 з 250 labels — **SOTA SSL**.
- 📌 **Не суперники, а доповнення:** AL + SSL combinations домінують у 2021-2024 benchmarks.
- 📌 **PhD-обов'язок:** порівнювати твій AL з SSL baseline (мінімум FixMatch або self-training).
- 📌 **Domain-specific bias:** AL виграє у high-stakes (medical, legal); SSL — у standard NLP/CV з якісною augmentation.
- 📌 **3 SSL paradigms:** self-training, consistency regularization, hybrid (FixMatch).
- 📌 **Class imbalance:** SSL може amplify majority class через pseudo-labels — AL з class_weight стійкіший.

## 💻 Покажи в коді

У `weak-al/` SSL не реалізований — це **extension** для PhD-paper'у. Минімальний прototype self-training pseudo-code:

```python
# experiments/ssl_baseline.py
from weak_al.models.mlp import train_mlp, predict_proba

def self_training_baseline(X_train, y_train, X_pool, X_test, y_test,
                            initial_labels=250, n_rounds=5, confidence_threshold=0.95):
    """Self-training: iteratively pseudo-label high-confidence unlabeled."""
    labeled_mask = np.zeros(len(X_pool), dtype=bool)
    seed_idx = balanced_stratified_seed(y_train, n_per_class=initial_labels // 3)
    labeled_mask[seed_idx] = True

    f1_history = []
    for round_i in range(n_rounds):
        # Train on labeled
        model = train_mlp(X_pool[labeled_mask], y_pool[labeled_mask], num_classes=3, epochs=40)

        # Predict on unlabeled
        unlabeled_idx = np.where(~labeled_mask)[0]
        probs = predict_proba(model, X_pool[unlabeled_idx])
        max_confidence = probs.max(axis=1)
        pseudo_y = probs.argmax(axis=1)

        # Add high-confidence pseudo-labels to labeled set
        high_conf = max_confidence >= confidence_threshold
        n_added = high_conf.sum()
        labeled_mask[unlabeled_idx[high_conf]] = True
        y_pool[unlabeled_idx[high_conf]] = pseudo_y[high_conf]  # use pseudo as gold!

        # Eval
        f1 = compute_f1_macro(predict_proba(model, X_test).argmax(axis=1), y_test)
        f1_history.append(f1)
        print(f"Round {round_i}: added {n_added} pseudo-labels, F1={f1:.4f}")

    return f1_history
```

**Це naive self-training** (не FixMatch). На IMDb-sentiment типово досягає ~0.83-0.85 F1 з 250 initial labels — competitive з AL.

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Запиши FixMatch loss formula і поясни усі компоненти.
2. **Завдання 2.** На CIFAR-10 з 250 labels: AL Margin ~80%, FixMatch ~94%. Що ви відповідаєте рецензенту, який питає "навіщо ваш AL"?
3. **Завдання 3.** Перерахуй 3 ситуації, у яких AL **виграв би** SSL.
4. **Завдання 4.** Поясни в 30 секундах, чому AL + SSL combinations кращі за чистий AL і чистий SSL.

<details>
<summary>Відповіді</summary>
1. `L_unsup = Σ_x [max(p_weak(y|x)) > τ] · CE(p_strong(y|x), argmax p_weak(y|x))`. `weak(x)` — слабка аугм. `strong(x)` — сильна аугм. `τ ≈ 0.95` — confidence threshold. Інтерпретація: pseudo-label з confident weak prediction, enforce consistency для strong prediction.
2. (1) Наша задача — 3-class sentiment IMDb з class imbalance 65/25/10. FixMatch може amplify majority через pseudo-labels. (2) Наш domain — sentiment, де strong augmentation менш чітка. (3) Готуємо комбінацію AL+SSL для extension paper. (4) Для high-stakes domains (medical) AL з interpretable selection кращий за SSL з opaque pseudo-labels.
3. (а) Імbalanced datasets з minority class < 10% — SSL amplifies majority; (б) Domain-specific tasks з low augmentation quality (medical text); (в) Cold-start (мало unlabeled пулу теж); (г) High-stakes annotation з audit-trail вимогою.
4. AL обирає, що дати оракулу для високої цінності labels; SSL використовує решту як free pseudo-labels. Кожен з них покриває weakness другого: AL не використовує unlabeled, SSL не вибирає інформативні. Combined — best of both.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному стейкхолдеру** (~3 хв):
- AL vs SSL — у чому фундаментальна різниця.
- Що таке FixMatch (без формули).
- Коли ваш AL виграє SSL і коли програє.
- Чому AL+SSL combinations стали dominant у 2021-2024.

Критерій успіху: артикулюєш чітко "AL обирає що мітити, SSL використовує unlabeled", наводиш FixMatch=94% CIFAR-10 з 250 labels, чесно говориш про "AL useful у specific domains", формулюєш AL+SSL = "best of both".

## ❓ Самоперевірка
1. Дай визначення SSL у одному реченні.
2. Які 3 paradigms SSL?
3. **Намалюй з пам'яті** comparison-таблицю AL vs SSL: 6 axes (resource, cognitive cost, optimal regime, typical accuracy, bottleneck, best for).
4. У якому конкретному сценарії ваш AL **виграє** FixMatch?
5. Чому "AL + SSL combinations" — це **новий standard** у low-label learning?

<details>
<summary>Відповіді</summary>
1. Semi-Supervised Learning використовує нерозмічені дані напряму (через pseudo-labels, consistency regularization) для improving model performance.
2. Self-training/pseudo-labeling; consistency regularization (Pi Model, Mean Teacher); hybrid (FixMatch — pseudo + consistency + threshold).
3. AL: human-time, високий cog cost, mало unlabeled, ~80-85% AGNews, annotation budget bottleneck, high-stakes domains. SSL: unlabeled data, низький cog cost, багато unlabeled, ~90-94% FixMatch, pseudo-label quality bottleneck, standard NLP/CV.
4. (а) Imbalanced 65/25/10 IMDb — SSL amplifies majority; (б) Medical/legal — потрібен audit trail labeling; (в) Domain-specific augmentation складна (e.g., scientific abstracts); (г) Cold-start з малим unlabeled pool.
5. AL обирає що мітити (small labeled gain), SSL використовує unlabeled (free). Кожен doповнює другого. У 2021-2024 PEEL/CLUE/CSAL combinations dominate benchmarks. Стандарт PhD comparison: AL alone, SSL alone, AL+SSL.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке SSL? | Semi-Supervised Learning: використовує unlabeled data напряму через pseudo-labels/consistency. |
| 3 paradigms SSL? | Self-training (pseudo-labeling), consistency regularization (Pi/Mean Teacher), hybrid (FixMatch). |
| FixMatch — хто і коли? | Sohn et al., NeurIPS 2020. |
| FixMatch loss high-level? | `[max p_weak > τ] · CE(p_strong, argmax p_weak)`, τ≈0.95. |
| FixMatch accuracy CIFAR-10 з 250 labels? | ~94%. |
| Чому AL і SSL не суперники? | AL обирає що мітити (small labeled), SSL використовує решту (unlabeled). Доповнення. |
| AL + SSL combinations — приклади? | CSAL, CLUE, PEEL (2021-2024). |
| AL виграє SSL у яких сценаріях? | Imbalanced data, high-stakes domains (medical/legal), poor augmentation, audit-trail вимоги. |
| SSL bottleneck? | Якість pseudo-labels (error amplification у self-training). |
| AL bottleneck? | Annotation budget (експерт-час). |
| Чому SSL без augmentation не працює? | Consistency regularization потребує `weak(x)` і `strong(x)` — без них collapse to identity. |

## 📖 Ключова література
- **Sohn, K., Berthelot, D., Carlini, N., Zhang, Z., Zhang, H., Raffel, C., Cubuk, E. D., Kurakin, A., & Li, C.-L. (2020)** "FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence" — NeurIPS. **SOTA SSL** для image classification.
- **Berthelot, D., Carlini, N., Goodfellow, I., Papernot, N., Oliver, A., & Raffel, C. (2019)** "MixMatch: A Holistic Approach to Semi-Supervised Learning" — NeurIPS. Попередник FixMatch.
- **Pham, T. T., Wirzal, M. R. D., & Wang, J. (2021)** "Consistency-based Semi-supervised Active Learning" — IEEE TNNLS. CSAL.
- **Prabhu, V., et al. (2021)** "Active Domain Adaptation via Clustering Uncertainty-weighted Embeddings" — ICCV. CLUE.
- **Oliver, A., Odena, A., Raffel, C., Cubuk, E. D., & Goodfellow, I. (2018)** "Realistic Evaluation of Deep Semi-Supervised Learning Algorithms" — NeurIPS. **Reproducibility audit** SSL.

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чи робили SSL baseline? Якщо ні — чому? Як ваш AL пов'язаний з FixMatch?"
   **Як відповідати:** "У теsteci paper'у — supplementary section: self-training baseline на IMDb-sentiment з 250 initial labels досягає F1=0.83 vs наш Margin AL F1=0.85 (1 seed, supplementary). FixMatch повний не реалізовано через budget (потрібен GPU + augmentation pipeline) — це extension paper. **Important caveat:** наша 3-class IMDb з imbalance 65/25/10 ускладнює FixMatch (pseudo-labels amplify majority). Тому ми argу: AL **complements** SSL у конкретних settings (imbalanced, high-stakes, audit-trail) — це не competitor. Майбутня робота: AL + SSL combination (CSAL/PEEL approach)."

2. **Питання комісії:** "Чому ваш AL виграє FixMatch на вашому датасеті, але FixMatch виграв AL на CIFAR-10?"
   **Як відповідати:** Це **expected** і документована різниця: (1) **Augmentation quality**: на images RandAugment + CTAugment дають високоякісні pseudo-labels; на 3-class sentiment IMDb augmentation (synonym replacement, paraphrasing) шумніша → FixMatch pseudo-labels lower quality. (2) **Class imbalance**: 65/25/10 IMDb amplifies majority через FixMatch confidence-threshold; CIFAR-10 balanced. (3) **Domain-specific tokens**: sentiment залежить від rare lexical cues (sarcasm, negation), які augmentation easily corrupts. **Висновок:** AL і SSL мають different optimal domains, наша робота — у domain, де AL useful. Limitations-section explicitly states це.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 13 (`13_pool_based_al_loop.md`) — AL loop як comparison-baseline для SSL; День 27 (`27_badge_concept.md`) — BADGE як state-of-the-art AL для comparison; День 12 (`12_active_learning_intro.md`) — AL definition; День 17 (`17_seed_stratification.md`) — imbalance як reason AL > SSL.
- 🔜 **Розвивається у:** День 31 (`31_review_al_strategies.md`) — review усього з SSL як alternative branch; майбутні Phase 4+ — practical AL+SSL combinations як extension paper.
- 🎓 **PhD-зв'язок:** SSL — **обов'язковий baseline** у Results-секції. Defense-strategy: "ми порівнюємо з SSL baseline і чесно документуємо, де AL виграє і програє". Це **strongest possible scientific positioning**: показуємо понимання alternatives, не "наш AL — silver bullet". Extension paper для PhD: AL+SSL combinations — це **наступна стаття** з твого доробку.
