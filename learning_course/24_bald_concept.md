# День 24: BALD — концепція (epistemic vs aleatoric uncertainty)

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 23, project):** яка стратегія найшвидше досягала F1=0.85 на AGNews у твоєму запуску? Чи QBC обіграла Random?
2. **З тижня тому (Day 22, QBC):** як 5 моделей у комітеті отримують різні параметри? Чому K=5, а не 10?
3. **З 3 тижнів тому (Day 09, calibration):** чому AL без temperature scaling = Random для uncertainty-методів?

<details>
<summary>Відповіді</summary>
1. Margin (~0.807 AULC, F1=0.85 при ~150-180 labels). QBC не обіграла Random на AGNews — програла через echo chamber.
2. Bootstrap-bagging: кожен член тренується на вибірці `|L|` з повторенням → ~63% унікальних прикладів. Плюс різний `torch.manual_seed` → різна initialization weights. K=5: <3 нестабільно, >10 marginal gain, лінійне зростання cost.
3. Over-confident модель видає `[0.99, 0.005, 0.005]` майже на все → entropy/margin/LC всіх прикладів ≈ 0 → ранжування шумне → AL = Random.
</details>

> 🎯 **TL;DR:** BALD (Bayesian Active Learning by Disagreement) розрізняє **два типи невизначеності**: epistemic ("модель не знає, лікується даними") vs aleatoric ("дані inherently шумні, лейблами не виправити"). AL **хоче перший**. BALD-score = mutual information `I(Y; θ | x, D)` між prediction і model parameters; апроксимується через **MC-Dropout** з T=10-20 stochastic forward passes.

## ✨ Aha-moment
BALD теоретично — це **mutual information** між прогнозом і параметрами моделі: `I(Y; θ | x, D)`. Звучить абстрактно? Конкретно:
- Якщо модель **впевнена**, але **різні версії її ваг** (різні Dropout-маски) **погоджуються** → epistemic ≈ 0 → не запитувати.
- Якщо модель **невпевнена**, але **різні версії однаково невпевнені** (всі бачать "невизначений приклад") → aleatoric. Запитати марно — людина теж не знатиме.
- Якщо модель **впевнена кожним dropout-pass, але по-різному** (один pass каже "клас 1", інший — "клас 2") → **epistemic uncertainty** → саме той приклад, що потрібен оракулу.

**Робиться це через 10-20 forward passes** з активним Dropout під час inference (MC-Dropout). Кожен pass — це "посемпльована" модель з апроксимованого Bayesian posterior.

## 🧒 Пояснення «як для 10-річного»

Уяви двох студентів-учнів:

**Студент A (epistemic uncertainty):** ще не вчив цю тему. Не знає, бо нема даних/знань. Якщо дати йому підручник — навчиться. **Корисно вчити.**

**Студент B (aleatoric uncertainty):** не спав три ночі, у нього хаос у голові. Може знати тему, але зараз не може скласти зв'язок між думками. **Підручник не допоможе** — потрібен сон, не лекції.

BALD каже: AL мусить шукати студентів A (нема знань → запит міток допоможе), а не студентів B (inherent noise → марно витрачаємо бюджет).

**Як це формально розрізнити?** Запитай студента кілька разів у різні моменти часу (= різні MC-Dropout passes):
- Студент A відповідає **різне** щоразу (то "так", то "ні", то "не знаю") — справді не знає, кожна "версія" має свою думку.
- Студент B стабільно каже **одне і те ж** "не знаю" або щоразу плутається однаково — стабільно неоднозначний.

Різниця між "ентропією усередненої відповіді" і "усередненою ентропією окремих відповідей" — це і є BALD-score.

> 💡 **Аналогія:** Епістемічна невизначеність = "у нас прогалини в знаннях". Алеаторна = "у даних є шум". AL виправляє перше, не друге. BALD — найточніший інструмент розрізнення.

## 📚 Розгортаємо тему

### Чому це важливо
До BALD усі uncertainty-методи (LC/Margin/Entropy) **не розрізняли два типи uncertainty**. Це призводить до конкретної failure mode: на noisy/ambiguous датасетах AL запитує "природно неоднозначні" приклади (де навіть людина-експерт вагається) — це **марна трата бюджету**. У медицині, де частина випадків inherently складна — це критично. У PhD-roboti BALD — це наша зброя проти "AL programmes Random" failure mode.

### Як це працює (intuition)

**Епістемічна невизначеність** = "розкид між гіпотетичними моделями". Якщо у нас Bayesian posterior `p(θ | D)` (а не точка-оцінка), ми можемо посемплити кілька `θ_t ~ p(θ | D)` і для кожного порахувати prediction `p(y|x, θ_t)`. Якщо ці predictions **розходяться між собою** — модель колективно не знає правильної відповіді.

**Алеаторна невизначеність** = "невизначеність окремого `θ`". Кожен індивідуальний `θ_t` каже "не знаю, шум у даних" — стабільно неоднозначний.

**MC-Dropout** — практичний трюк (Gal & Ghahramani, ICML 2016): під час inference залишити Dropout **активним** (тобто `model.train()`). Кожен forward pass з різною Dropout-маскою — це апроксимація semplу з Bayesian posterior. Робимо T таких passes — отримуємо T різних predictions `p(y|x, θ_t)`.

### Як це працює (formal)

BALD-score:

```
BALD(x) = I(Y; θ | x, D)
        = H[E_θ[p(y|x, θ)]] - E_θ[H[p(y|x, θ)]]
```

де:
- `H[E_θ[p]]` — **predictive entropy** ентропія усередненого розподілу = total uncertainty (як в Entropy Sampling).
- `E_θ[H[p]]` — **expected entropy** середня ентропія окремих posterior samples = aleatoric uncertainty.
- **Різниця** = epistemic uncertainty.

Інтуїція:
- Якщо всі `T` posterior samples дають `[0.99, 0.005, 0.005]` (всі впевнені й погоджуються) → `H_mean ≈ 0`, `E_H ≈ 0`, **BALD ≈ 0**. Епістемічно — модель знає. Не запитувати.
- Якщо всі `T` samples дають `[1/3, 1/3, 1/3]` (всі однаково "не знаю") → `H_mean = log 3`, `E_H = log 3`, **BALD = 0**. Алеаторно — приклад inherently неоднозначний. Не запитувати.
- Якщо `T=3` samples дають `[0.9, 0.05, 0.05]`, `[0.05, 0.9, 0.05]`, `[0.05, 0.05, 0.9]` (всі впевнені, але кожен в інший клас) → `H_mean ≈ log 3`, `E_H ≈ 0`, **BALD ≈ log 3**. Епістемічно — модель колективно не знає, кожна "версія" впевнена у різному. **Запитувати!**

### Деталі MC-Dropout

**Ключова теза Gal & Ghahramani (2016):** якщо нейромережа має Dropout(p) на кожному шарі, то Bayesian posterior `p(θ | D)` апроксимується **Bernoulli distribution** над weights: `q(W_l) = p·δ(0) + (1-p)·δ(Ŵ_l)`. Inference з активним Dropout = sampling з цього approximate posterior.

**Hyperparam-и MC-Dropout:**
- `T` (number of MC samples): 10-20 типово. T=1 — тривіально single forward pass. T>50 — marginal gain.
- `p_dropout` (dropout rate): 0.1-0.5. Менше → ближче до deterministic → менша посamplinga diversity. Більше → шумніша апроксимація. Типово 0.2-0.3.
- **`model.train()` під час inference!** Звичайно `model.eval()` вимикає Dropout. Для MC-Dropout — ОБОВ'ЯЗКОВО залишити `model.train()`. Якщо забув — `T` passes дають однаковий результат → BALD = 0 для всіх.

### Сильні та слабкі сторони BALD

**Переваги:**
- Єдина стратегія, що **явно розрізняє** epistemic vs aleatoric.
- Теоретично оптимальна (mutual information максимально знижує очікувану posterior entropy).
- Природно extends на BERT-class моделі через MC-Dropout.

**Недоліки:**
- T× cost проти single-pass стратегій (T=20 → 20× повільніше).
- Якість залежить від якості MC-Dropout як posterior approximation — на малому `|L|` погана.
- **Catastrophic failure mode**: при `|L| < 100` MLP погано навчений → всі MC-passes ≈ ідентичні → BALD ≈ 0 для всіх → стратегія degenerates до Random або гірше. У `weak-al/` на AGNews BALD AULC = 0.591 < Random 0.796 (програш ~25%).

### Чому BALD ≠ QBC?

| Аспект | QBC | BALD |
|---|---|---|
| Кількість моделей | K=5 окремих MLPs | 1 MLP з T MC-passes |
| Diversity джерело | bootstrap + різний seed | Dropout-маски |
| Theoretical basis | Version space, PAC | Bayesian posterior, MI |
| Розрізняє epistemic/aleatoric? | Ні (vote entropy) | **Так** (decomposition) |
| Cost | K× training | T× inference (cheaper!) |
| Posterior model | Empirical (K точок) | Approximate Bayesian |

Концептуально BALD = "Bayesian QBC" з phasing-out явного ensemble на користь implicit posterior через Dropout.

### Типові пастки
- **Забути `model.train()` під час MC-Dropout inference.** Найпоширеніша помилка. Без Dropout усі T passes ідентичні → BALD=0 для всіх → AL=Random. У `weak-al/models/mlp.py:148` явно стоїть `model.train()` перед циклом, і `model.eval()` після.
- **T=1.** Це звичайний Entropy Sampling без posterior. T мусить бути ≥10 для меaningful estimate.
- **`p_dropout=0`** — нема stochasticity → MC-passes ідентичні. Мінімум 0.1, типово 0.3.
- **Експерименти на дуже малому |L| (~20).** BALD катастрофічно колапсує тут. Потрібно ≥100-200 labels для meaningful BALD.

## 🔑 Ключові факти
- 📌 **Епістемічна uncertainty** = модель не знає; **лікується даними**. AL **хоче** цей тип.
- 📌 **Алеаторна uncertainty** = шум у даних; **не лікується даними**. AL **уникає** цього типу.
- 📌 **BALD = mutual information** `I(Y; θ | x, D)` = `H[E_θ p] - E_θ H[p]`.
- 📌 **MC-Dropout:** `model.train()` під час inference + T forward passes ≈ semplу з Bayesian posterior.
- 📌 **T = 10-20** типово; `p_dropout = 0.2-0.3`.
- 📌 **Houlsby et al. (2011)** — першоджерело BALD.
- 📌 **Gal & Ghahramani (ICML 2016)** — обґрунтування Dropout as Bayesian Approximation.
- 📌 **На AGNews у `weak-al/`:** BALD AULC = 0.591 — катастрофічний програш (low-budget MLP regime).

## 💻 Покажи в коді
Сьогодні — концептуальний день, повний код розглянемо завтра (Day 25 — math day).

Файл `weak-al/src/weak_al/models/mlp.py:128-160` — функція `predict_proba_mc` робить T forward passes з активним Dropout:

```python
def predict_proba_mc(model, X, T=20, batch_size=256, device=None):
    """MC-Dropout forward passes. Returns (T, N, C) probabilities."""
    model.train()  # KEEP DROPOUT ACTIVE
    all_probs = []
    with torch.no_grad():
        for _ in range(T):
            probs = []
            for i in range(0, len(X), batch_size):
                xb = torch.tensor(X[i:i+batch_size], dtype=torch.float32).to(device)
                probs.append(torch.softmax(model(xb), dim=-1).cpu().numpy())
            all_probs.append(np.concatenate(probs, axis=0))
    model.eval()
    return np.stack(all_probs, axis=0)  # (T, N, C)
```

Без `model.train()` — Dropout вимкнено → всі T passes ідентичні → BALD не працює.

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Уяви T=3 MC-passes для одного прикладу: (а) `[[0.99, 0.005, 0.005], [0.98, 0.01, 0.01], [0.99, 0.005, 0.005]]`; (б) `[[1/3, 1/3, 1/3], [1/3, 1/3, 1/3], [1/3, 1/3, 1/3]]`; (в) `[[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]]`. Для кожного випадку інтуїтивно класифікуй: epistemic чи aleatoric? Чи запитувати?
2. **Завдання 2.** Чому **завжди** мусить бути `T ≥ 2`? Що буде з BALD-score при `T=1`?
3. **Завдання 3.** Поясни своїми словами різницю: "модель не знає бо мало даних" vs "модель не знає бо приклад inherently ambiguous". Наведи приклад з sentiment-classification.

<details>
<summary>Відповіді</summary>
1. (а) Низька epistemic + низька aleatoric → BALD ≈ 0. Не запитувати (модель знає).
   (б) Висока aleatoric, низька epistemic → BALD ≈ 0. Не запитувати (приклад inherently noisy).
   (в) Низька aleatoric (кожен confident), висока epistemic (вони розходяться) → BALD ≈ log 3. **Запитувати!** Це той ідеальний приклад.
2. `T=1` означає одне посseplення. BALD = `H[p_1] - H[p_1] = 0` для всіх прикладів → стратегія не дискримінує. Потрібно мінімум 2, на практиці 10-20.
3. Епістемічна: рецензія "Прочитав книгу за вихідні" — модель не знає, бо ніколи не бачила подібних коротких рецензій. Запит міток допоможе. Алеаторна: рецензія "Фільм не без певних достоїнств" — навіть експерт вагається positive/negative. Запит марний.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному пилотчану-розробнику ML** (~3 хв):
- Що таке epistemic vs aleatoric uncertainty (з прикладом).
- Чому MC-Dropout апроксимує Bayesian posterior.
- Чому BALD = H[E p] - E[H p] (інтуїтивно).
- Чому BALD катастрофічно колапсує при `|L| < 100`.

Критерій успіху: пишеш `I(Y; θ | x, D) = H[E p] - E[H p]` з пам'яті, наводиш приклад "студент A vs B", чітко артикулюєш "забути model.train() = головна помилка".

## ❓ Самоперевірка
1. Дай визначення epistemic uncertainty одним реченням.
2. Дай визначення aleatoric uncertainty одним реченням.
3. **Намалюй по пам'яті** діаграму: 3 точки на симплексі 3-class для T=3 MC-passes у трьох сценаріях (повна згода / повна неуверenность / розходження). Поруч — приблизне значення BALD.
4. Чому `model.train()` обов'язково під час BALD inference? Що буде, якщо забути?
5. Який зв'язок BALD з QBC і Entropy Sampling? (одне речення кожному)

<details>
<summary>Відповіді</summary>
1. Невизначеність моделі через брак даних/знань — лікується розширенням labeled set.
2. Невизначеність через inherent noise/ambiguity у самих даних — не лікується анотаціями.
3. (а) Повна згода: всі 3 точки в одному кутi симплекса → BALD ≈ 0 (epistemic 0). (б) Повна "неуверenностi": всі 3 точки в центрі симплекса → BALD ≈ 0 (aleatoric high). (в) Розходження: 3 точки в 3 різних кутах → BALD ≈ log 3 (epistemic high).
4. `model.eval()` вимикає Dropout → всі T passes ідентичні → `mean_probs = probs_t` для всіх t → `H[mean_probs] = H[probs_t]` → `H_mean - E_H = 0` для всіх прикладів → стратегія deteruje (ранжування випадкове).
5. BALD vs QBC: BALD використовує **одну модель** з T MC-passes замість K окремих моделей. BALD vs Entropy: BALD = `H[E p] - E[H p]` — це Entropy minus aleatoric component; Entropy = `H[p]` (тільки перший член).
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке epistemic uncertainty? | Невизначеність через брак даних — лікується розширенням labeled set; AL **хоче** цей тип. |
| Що таке aleatoric uncertainty? | Невизначеність через шум у даних — не лікується мітками; AL **уникає** цього типу. |
| BALD-score формула? | `I(Y; θ | x, D) = H[E_θ p(y|x,θ)] - E_θ H[p(y|x,θ)]`. |
| Що таке MC-Dropout? | Inference з активним Dropout (`model.train()`); кожен pass — semp з approximate Bayesian posterior. |
| Скільки MC-passes T? | 10-20 типово; T=1 = degenerate (BALD=0); T>50 — marginal gain. |
| Який dropout rate для MC-Dropout? | 0.2-0.3 типово; <0.1 — мала diversity, >0.5 — занадто шумно. |
| Найпоширеніша помилка BALD? | Забути `model.train()` під час inference → Dropout вимкнено → MC-passes ідентичні → BALD=0. |
| Хто запропонував BALD? | Houlsby, Hernández-Lobato, Hutton, Ghahramani (2011). |
| Хто обґрунтував MC-Dropout? | Gal & Ghahramani, "Dropout as Bayesian Approximation", ICML 2016. |
| Чим BALD відрізняється від QBC? | BALD = одна модель + T MC-Dropout passes; QBC = K окремих bootstrap-моделей. |
| AULC BALD vs Random на AGNews у `weak-al/`? | BALD=0.591 < Random=0.796 — катастрофічний програш low-budget regime. |

## 📖 Ключова література
- **Houlsby, N., Huszár, F., Ghahramani, Z., & Lengyel, M. (2011)** "Bayesian Active Learning for Classification and Preference Learning" — arXiv:1112.5745. Першоджерело BALD.
- **Gal, Y. & Ghahramani, Z. (2016)** "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning" — ICML. Обґрунтування MC-Dropout.
- **Gal, Y., Islam, R., & Ghahramani, Z. (2017)** "Deep Bayesian Active Learning with Image Data" — ICML. BALD + MC-Dropout на CNN.
- **Kirsch, A., van Amersfoort, J., & Gal, Y. (2019)** "BatchBALD: Efficient and Diverse Batch Acquisition for Deep Bayesian Active Learning" — NeurIPS. Batch-extension BALD з submodular greedy.

## 🎤 Анонс defense-питань
1. **Питання комісії:** "У чому різниця BALD з QBC concept-wise? Обидва вимірюють disagreement."
   **Як відповідати:** Концептуально обидва вимірюють "розкид думок". Але джерело розкиду різне: QBC — K **окремих** моделей з bootstrap-bagging (empirical ensemble); BALD — **одна** модель з T MC-Dropout passes (approximate Bayesian posterior). Це робить BALD теоретично потужнішим: (1) явна формальна основа через information theory (`I(Y; θ)`), (2) розрізнення epistemic vs aleatoric (QBC не розрізняє), (3) дешевше inference при `T < K × epochs` (типово T=20, K×epochs=5×40=200). На практиці у low-budget regime обидва провалюються через ту саму причину: при малому `|L|` всі "погляди" (моделі/passes) збігаються → нульова disagreement.

2. **Питання комісії:** "Чи MC-Dropout справді approximates Bayesian inference, чи це heuristic?"
   **Як відповідати:** Це предмет активної дискусії в literature. Gal & Ghahramani (2016) дають **формальне доведення**: під певними припущеннями (правильний prior, Bernoulli approximate posterior) MC-Dropout інтерпретується як approximate variational inference. Але якість апроксимації **сильно залежить** від: (а) `p_dropout` value, (б) кількості шарів, (в) розміру labeled set. На малому `|L|` Bernoulli-prior не reflective реального posterior → BALD-scores хаотичні. Альтернативи з ліпшою теоретичною основою: deep ensembles (Lakshminarayanan et al. 2017), Stochastic Weight Averaging Gaussian (SWAG, Maddox et al. 2019), Laplace approximation. Для PhD-сетапу MC-Dropout — pragmatic compromise: feasible на frozen-SBERT + MLP, формально обґрунтований, добре task-relevant у літературі (Kirsch BatchBALD).

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 21 (`21_uncertainty_entropy.md`) — Entropy Sampling як перший член BALD-decomposition; День 22 (`22_qbc_query_by_committee.md`) — QBC як empirical ensemble подібного концепту; День 09 (`09_calibration_uncertainty_quality.md`) — calibration критична для BALD; День 10 (`10_math_entropy_information.md`) — `H` як основа MI.
- 🔜 **Розвивається у:** День 25 (`25_bald_math_mc_dropout.md`) — точна математика + код; День 28 (`28_project_badge_deep.md`) — порівняння BALD з BADGE; День 29 (`29_al_pitfalls_failure_modes.md`) — BALD catastrophic failure як documented case; День 30 (`30_al_vs_ssl.md`) — BALD vs SSL для use of unlabeled data.
- 🎓 **PhD-зв'язок:** BALD — теоретично найбільш привабливий метод у Strategies-таблиці. **Defense-attractive:** "у нас є метод, що **формально** розрізняє epistemic vs aleatoric — рідкісна властивість". Якщо BALD емпірично програв у твоєму експерименті — це **documented failure mode** (Day 29) і matter for Discussion. Не "ховай" BALD як невдалий, навпаки — поясни, **чому** він не спрацював у low-budget regime. Це і є PhD-level analysis.
