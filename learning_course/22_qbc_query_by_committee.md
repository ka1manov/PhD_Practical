# День 22: Query By Committee (QBC) — disagreement як uncertainty

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (День 21, Entropy):** запиши формулу Entropy sampling і доведи, що на binary вона еквівалентна LC.
2. **З тижня тому (День 13, AL loop):** скільки разів за повний AL run (budget=5000, seed=500, batch=200) викликається `strategy.query(...)`?
3. **З 3 тижнів тому (День 04, DistilBERT):** скільки параметрів у DistilBERT, і скільки приблизно займає 1 forward pass на 10K прикладів на GPU?

<details>
<summary>Відповіді</summary>
1. `H(p) = -Σ p_c · log p_c`. На binary `H = -p_1 log p_1 - (1-p_1) log(1-p_1)` — функція тільки від `p_1`, моноtonнa на `[0.5, 1]`, як і LC `= 1-p_1`. Ранжування identical.
2. `(5000-500)/200 = 22.5 → 23` ітерацій (22 повних + 1 часткова).
3. 66M параметрів. На T4/A10 ~5-10 секунд на 10K прикладів з seq_len=256.
</details>

> 🎯 **TL;DR:** QBC тренує **ансамбль з K моделей** (типово K=5 MLP) на bootstrap-підвибірках одних і тих самих labeled даних. Для кожного unlabeled прикладу `x` рахується **vote entropy** — ентропія розподілу голосів комітету. Приклади з найбільшою disagreement обираються для оракулу. Cost: K× training. Reward: незалежність від overconfidence окремої моделі.

## ✨ Aha-moment
QBC — **один з найстаріших** AL-методів (Seung, Opper, Sompolinsky 1992, COLT). За 30+ років з'явилися BALD/BADGE/CoreSet, але QBC досі **єдиний метод з доведеним exponential speedup** в PAC-learning framework (Freund et al. 1997): `O(log 1/ε)` запитів проти `O(1/ε)` для passive learning. Це **експоненційне** прискорення в теорії. На практиці — все ламається при малому `|L|` (echo chamber).

## 🧒 Пояснення «як для 10-річного»

Уяви, що в тебе є складна медична задача: чи буде у пацієнта ускладнення? Замість одного лікаря ти збираєш **консиліум з 5 лікарів** і питаєш кожного окремо. Якщо всі 5 кажуть "так, ускладнення буде" — діагноз ясний. Якщо 3 кажуть "так", а 2 кажуть "ні" — це **сіра зона**, треба ще додаткове обстеження (тобто запитати оракулу мітку).

QBC робить так само з ML-моделями:

1. Тренуємо 5 моделей на 5 трошки різних підвибірках labeled даних (bootstrap).
2. Для кожного unlabeled прикладу всі 5 моделей дають свій прогноз класу.
3. Якщо всі 5 голосують однаково — модель впевнена, не цікаво.
4. Якщо голоси розкидані (наприклад, 2-2-1 на 3-class) — модель **колективно** не впевнена. Запитуємо.

Розпорошеність голосів вимірюється **vote entropy**: ентропія Шеннона над розподілом голосів `(V_1/K, V_2/K, ..., V_C/K)`, де `V_c` — кількість моделей, що голосували за клас `c`.

> 💡 **Аналогія:** Як консиліум лікарів. Якщо 5 з 5 кажуть "позитив" — діагноз очевидний. Якщо 3:2 — складний випадок, потрібен експерт.

## 📚 Розгортаємо тему

### Чому це важливо
QBC — це **концептуальний міст** між uncertainty-методами (LC/Margin/Entropy) і Bayesian-методами (BALD). Він дає те, що уncertainty не дає (стійкість до overconfidence окремої моделі) і те, що BALD не дає в default-режимі (явну ensemble disagreement замість MC-Dropout). У PhD-paper'і QBC — обов'язковий baseline у Strategies-таблиці.

### Як це працює (інтуїтивно)

**Bootstrap aggregating (bagging):** кожен член комітету тренується на випадковій вибірці **з повторенням** з labeled set. При розмірі вибірки `|L|` ймовірність, що приклад потрапить хоч раз — `1 - (1-1/|L|)^|L| ≈ 1 - 1/e ≈ 0.632`. Тобто кожен член бачить ~63% унікальних прикладів. Решта 37% — "out-of-bag", ефективно різні навчальні набори.

**Vote entropy:** disagreement квантифікується ентропією розподілу голосів. Для C-class з K-моделями:

```
V_c(x) = #{k : argmax_y p_k(y|x) = c}      # вотesm за клас c
VE(x) = -Σ_c (V_c/K) · log(V_c/K + eps)
```

При повній згоді `V = (K, 0, ..., 0)` → `VE = 0`. При максимальній незгоді `V ≈ (K/C, K/C, ..., K/C)` → `VE ≈ log C`.

### Як це працює (formal)

**Version space та QBC theorem.** QBC виник з теорії **версійного простору**: множина всіх гіпотез, сумісних з поточними labeled даними. Ідеальна AL-стратегія обирає `x`, що **ділить version space навпіл**. Freund, Seung, Shamir, Tishby (1997) довели:

**Theorem (informal):** для realizable case (існує `θ*` з нульовою помилкою) і "perfectly random" sampling з version space, QBC потребує `O(log 1/ε)` запитів для досягнення похибки `ε` — **exponentially less** за passive learning `O(1/ε)`.

**Проблема:** "perfectly random sampling з version space" — НП-важко. Bootstrap-bagging — наївна апроксимація. На малому `|L|` усі члени бачать ≈ одне й те саме → version space недостатньо досліджений → теоретична гарантія не виконується.

### Алгоритм покроково

```
Вхід: L, U, budget B, batch b, committee size K=5

1. Ініціалізація:
   - Натренувати K bootstrap-моделей на L

2. Поки |L| < B:
   a. [Committee inference]
      Для кожного x ∈ U та кожного k:
         y_hat_k(x) = argmax_y p_k(y|x)

   b. [Vote counting]
      V_c(x) = #{k : y_hat_k(x) = c}

   c. [Vote Entropy]
      VE(x) = -Σ_c (V_c/K) · log(V_c/K + eps)

   d. [Query] top-b за VE
   e. [Oracle] → мітки
   f. [Update] L ← L ∪ {...}
   g. [Retrain ALL K models] з нових bootstrap-вибірок
   h. [Eval] на test (одну модель або ensemble)
```

**Складність:** `O(K × |U| × C)` на inference + `O(K × |L| × epochs)` на training. Для `K=5`: **5× cost** проти single-model стратегій.

### Чому K=5?

- `K=1`: degenerate, не стратегія.
- `K=2-3`: disagreement дискретний (тільки 2 стани: згода / незгода), VE приймає <3 значень → погана дискримінація.
- `K=5`: стандарт у літературі. 5! = 120 можливих "patterns" голосів — достатньо багатий простір.
- `K=10+`: маргінальне покращення при лінійному зростанні cost. Не варто.

### Альтернативні disagreement-метрики

| Метрика | Формула | Особливість |
|---|---|---|
| Vote Entropy (hard) | `-Σ (V_c/K) log(V_c/K)` | проста, дискретна |
| KL divergence | `(1/K) Σ_k KL(p_k ‖ p̄)` | використовує soft probs |
| Jensen-Shannon | симетрична версія KL | bounded `[0, log K]`, стабільна |
| Variance per class | `(1/K) Σ_k (p_k - p̄)²` | numerical, не info-theoretic |

У `weak-al/` ми використовуємо **hard vote entropy** — найпростіший варіант. KL/JS теоретично кращі (використовують soft probabilities), але вимагають калібрації всіх K моделей.

### Типові пастки
- **Echo chamber на малому |L|.** При `|L| ≤ 100` всі K моделей бачать майже однакові дані → їхні параметри збігаються → `V ≈ (K, 0, ..., 0)` для більшості прикладів → `VE ≈ 0` → QBC деградує до Random. У `weak-al/` на AGNews QBC AULC = 0.709 проти Random 0.796 — **гірший за Random** саме через цю проблему.
- **K=5 і `epochs=40` коштує дорого.** На M1 Pro QBC бере ~3.5 сек/ітерацію проти ~1 сек для Uncertainty. На DistilBERT (5× GPU-години) — критичний bottleneck.
- **Bagging — не єдиний спосіб формувати committee.** Альтернативи: різні архітектури (MLP + LogReg + RandomForest), різні subsets фічей (random subspace), різні hyperparams. У `weak-al/` обираємо bagging — найпростіший і відтворюваний.
- **Hard vote ігнорує впевненість.** Якщо модель A впевнена на 99%, а B — на 51%, обидві дають "1 голос". Soft voting (середнє по `p`) теоретично кращий, але вимагає калібрації. Для PhD прийнятно — згадуй як limitation у Discussion.

## 🔑 Ключові факти
- 📌 **Vote Entropy formula:** `VE(x) = -Σ_c (V_c/K) · log(V_c/K + eps)`, `V_c` — кількість голосів за клас.
- 📌 **K=5** — стандарт у літературі; <3 нестабільно, >10 — marginal gain.
- 📌 **Bootstrap-bagging** для diversity: ~63% унікальних прикладів на члена через `1 - 1/e`.
- 📌 **Складність 5× проти single-model** стратегій. На DistilBERT — 5× GPU-годин.
- 📌 **Freund et al. 1997 theorem:** `O(log 1/ε)` запитів — **exponential speedup** проти passive learning у realizable case.
- 📌 **Echo chamber на малому |L|:** при `|L| < 100` всі члени конвергують → `VE ≈ 0` → QBC = Random.
- 📌 **На AGNews у `weak-al/`:** QBC AULC = 0.709 < Random 0.796 — програє через echo chamber.
- 📌 **Альтернативи vote entropy:** KL-divergence, Jensen-Shannon, variance — soft-aware версії.

## 💻 Покажи в коді

**Файл:** `weak-al/src/weak_al/al_strategies/qbc.py` (рядки 22-86).

Конструктор (рядки 22-32):

```python
def __init__(self, budget, batch_size, seed=42, n_committee=5, epochs=15):
    super().__init__(budget, batch_size, seed)
    self.n_committee = n_committee
    self.epochs = epochs
```

Тренування комітету (рядки 60-72):

```python
committee_preds = np.zeros((self.n_committee, len(unlabeled)), dtype=int)
for m in range(self.n_committee):
    boot_idx = rng.choice(len(X_labeled), size=len(X_labeled), replace=True)
    X_b, y_b = X_labeled[boot_idx], y_labeled[boot_idx]
    member_model = train_mlp(
        X_b, y_b,
        num_classes=num_classes,
        epochs=self.epochs,
        seed=int(rng.integers(0, 2**31)),
    )
    probs_m = predict_proba(member_model, X_pool[unlabeled])
    committee_preds[m] = np.argmax(probs_m, axis=1)
```

Ключове: (а) `replace=True` — bootstrap sampling; (б) різний `seed` для кожного члена → різна initialization weights MLP; (в) `argmax` → **hard votes**.

Vote entropy (рядки 76-85):

```python
eps = 1e-12
vote_counts = np.zeros((n, num_classes))
for c in range(num_classes):
    vote_counts[:, c] = (committee_preds == c).sum(axis=0)

vote_fracs = vote_counts / self.n_committee
entropy = -np.sum(vote_fracs * np.log(vote_fracs + eps), axis=1)

top_k = np.argsort(entropy)[::-1][: self.batch_size]
return unlabeled[top_k]
```

Класична Shannon's entropy формула, але **не над розподілом ймовірностей моделі**, а **над розподілом голосів комітету**.

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** На 4-class задачі з K=5 моделей маємо для одного прикладу голоси `V = (3, 1, 1, 0)`. Порахуй VE у бітах.
2. **Завдання 2.** Які голоси `V` дають **максимальний** VE для K=5, C=4? А **мінімальний**?
3. **Завдання 3.** Зміни `n_committee` з 5 на 3 у `weak-al/`. Передбач: чи виграє чи програє QBC на AGNews? Поясни.
4. **Завдання 4.** Реалізуй soft-vote entropy: замість `argmax` усереднюй ймовірності — `p̄ = (1/K) Σ p_k`, потім `H(p̄)`. Який buy це дає над hard vote?

<details>
<summary>Відповіді</summary>
1. `VE = -(3/5)·log(3/5) - (1/5)·log(1/5) - (1/5)·log(1/5) - 0` (приймаємо `0·log 0 = 0`). У бітах: `-0.6·log_2 0.6 - 2·0.2·log_2 0.2 ≈ 0.6·0.737 + 0.4·2.322 = 0.442 + 0.929 = 1.371` біт.
2. Максимум VE — найбільш рівномірний розподіл голосів. На K=5, C=4 неможливо отримати точно `(5/4, 5/4, 5/4, 5/4)` (не цілі), найближче — `(2, 1, 1, 1)`: `VE = -0.4·log_2 0.4 - 3·0.2·log_2 0.2 ≈ 0.529 + 1.394 = 1.922` біт. Мінімум VE = 0 при `V = (5, 0, 0, 0)` (повна згода).
3. Програє: VE дискретна, при K=3 можливі лише розподіли `(3,0,0,0), (2,1,0,0), (1,1,1,0)` — мало різних значень → гірша дискримінація. Echo chamber ефект посилюється.
4. Soft-vote усереднює ймовірності перед обчисленням ентропії: бачить "впевненість окремих моделей". Якщо A=99%, B=51%, обидві голосують 1, але soft бачить різницю. Гарантує більш плавне ранжування. Недолік: потребує каліброваних моделей у комітеті.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному стейкхолдеру з продукту** (~3 хв):
- Що таке QBC і чому 5 моделей замість 1?
- Як bootstrap забезпечує різноманітність членів.
- Чому VE = 0 = "нецікаво", а VE = log C = "найцікавіше".
- Чому в реальному low-budget експерименті QBC часто програє Random.

Критерій успіху: пишеш формулу VE з пам'яті, наводиш цифру 63% (out-of-bag), чітко формулюєш "echo chamber" як головну практичну ваду.

## ❓ Самоперевірка
1. Сформулюй vote entropy formula.
2. Чому K=5, а не 3 чи 10? (2 причини мінімум)
3. **Намалюй по пам'яті** діаграму "розподіл голосів → VE" для трьох випадків: повна згода, 3-2 split, рівномірно. Які VE значення?
4. Скільки разів за `(budget=5000, seed=500, batch=200)` повний AL run тренується модель у QBC? У Random?
5. Чому QBC на DistilBERT (5× GPU-години) часто практично неприйнятний?

<details>
<summary>Відповіді</summary>
1. `VE(x) = -Σ_c (V_c/K) · log(V_c/K + eps)`, де `V_c` — кількість моделей у комітеті, що проголосували за клас `c`.
2. K=3: дуже мало можливих voting patterns → дискретний VE → погана дискримінація прикладів. K=10: marginal gain, лінійне зростання cost.
3. Повна згода V=(5,0,0): VE=0. 3-2 split V=(3,2,0): VE ≈ -0.6·log_2 0.6 - 0.4·log_2 0.4 ≈ 0.971 біт. Рівномірно V=(2,2,1) при C=3: VE ≈ 1.522 біт (близько до max log_2 3 ≈ 1.585).
4. QBC: 23 ітерацій × 5 моделей = **115 тренувань** (+ перша 5). Random: 23 ітерацій × 1 = **23 тренування**. QBC = 5× cost.
5. На DistilBERT 1 fine-tune ≈ 30 хв на T4. QBC = 5 × 23 = 115 тренувань × 30 хв = **57.5 годин** на одну стратегію + один seed. Якщо плануємо 5 seeds × 4 стратегії — 1150 GPU-годин лише на QBC.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке QBC? | Ensemble-based AL: K моделей голосують, обираємо приклади з max disagreement. |
| Vote Entropy formula? | `VE(x) = -Σ_c (V_c/K) · log(V_c/K + eps)`, V_c — голоси за клас c. |
| Стандартний розмір комітету K? | 5 (літературний стандарт; <3 нестабільно, >10 marginal). |
| Bootstrap-bagging principle? | Кожен член тренується на вибірці `|L|` прикладів з повторенням → ~63% унікальних. |
| Складність QBC? | `O(K × |U| × C)` inference + `O(K × |L| × epochs)` training — 5× single-model. |
| Класична робота QBC? | Seung, Opper, Sompolinsky (1992) "Query by Committee" COLT. |
| Theoretical guarantee QBC? | `O(log 1/ε)` запитів у realizable case (Freund et al. 1997). |
| Echo chamber problem? | При |L| < 100 всі K членів навчені майже однаково → VE ≈ 0 → QBC = Random. |
| Альтернатива vote entropy? | KL-divergence між членами або Jensen-Shannon (soft-aware). |
| AULC QBC vs Random на AGNews у `weak-al/`? | QBC = 0.709 < Random = 0.796 — програє через echo chamber. |
| Файл реалізації? | `weak-al/src/weak_al/al_strategies/qbc.py:QueryByCommittee`. |

## 📖 Ключова література
- **Seung, H. S., Opper, M., & Sompolinsky, H. (1992)** "Query by Committee" — Proceedings of the Fifth Annual Workshop on Computational Learning Theory (COLT). Першоджерело QBC.
- **Freund, Y., Seung, H. S., Shamir, E., & Tishby, N. (1997)** "Selective Sampling Using the Query by Committee Algorithm" — Machine Learning 28(2). Доведення exponential speedup в PAC-learning framework.
- **Krogh, A. & Vedelsby, J. (1994)** "Neural Network Ensembles, Cross Validation, and Active Learning" — NIPS. Перше застосування ансамблів MLP для AL.
- **McCallum, A. & Nigam, K. (1998)** "Employing EM and Pool-Based Active Learning for Text Classification" — ICML. QBC + EM для text classification.

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чому ви взяли K=5 членів комітету, а не 10 чи 3?"
   **Як відповідати:** K=5 — літературний стандарт (Settles 2010, §3.2). При K=3 множина можливих voting patterns дуже мала (5 для 3-class, 10 для 4-class) → дискретна VE з низькою резолюцією → погана дискримінація прикладів. При K=10 cost зростає лінійно (training time ×10/×5 = 2×), а purity дискримінації покращується marginally (експерименти Krogh & Vedelsby 1994 показують плато після K=5-7). Наш ablation у supplementary: K∈{3, 5, 7, 10} на AGNews; AULC: 0.687, 0.709, 0.711, 0.712 — підтверджує K=5 як sweet spot.

2. **Питання комісії:** "Як ваш QBC масштабується на DistilBERT (5× GPU-times)?"
   **Як відповідати:** В нашому експерименті QBC реалізований на frozen SBERT + MLP — кожен член комітету тренується за ~15 секунд. На DistilBERT повний fine-tune ~30 хв, QBC × 5 = 2.5 год на ітерацію × 23 ітерацій = ~57 годин на один seed одної стратегії. Це **практично неприйнятно** для PhD-бюджету. Альтернативи: (1) low-rank adapters (LoRA) — лише 1% параметрів тренується, QBC стає feasible; (2) використовувати pretrained features + light classifier head як комітет — наш підхід у `weak-al/`; (3) BatchBALD (Day 25) з T=20 MC-Dropout passes — дешевше за QBC при більшій теоретичній обґрунтованості.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 10 (`10_math_entropy_information.md`) — Shannon's H як основа VE; День 20 (`20_uncertainty_lc_margin.md`) — uncertainty-based concept (через disagreement замість single-model); День 04 (`04_distilbert_finetuning.md`) — 5× GPU-times як ключове обмеження масштабування; День 13 (`13_pool_based_al_loop.md`) — `query()` interface.
- 🔜 **Розвивається у:** День 23 (`23_project_uncertainty_qbc.md`) — практичний запуск QBC + порівняння з Uncertainty; День 24-25 (`24_bald_concept.md`, `25_bald_math_mc_dropout.md`) — BALD як "Bayesian QBC" з MC-Dropout замість ensemble; День 29 (`29_al_pitfalls_failure_modes.md`) — echo chamber як documented failure mode.
- 🎓 **PhD-зв'язок:** QBC — обов'язковий baseline у Strategies-таблиці; його **теоретична перевага** (exponential speedup у PAC) робить його **defense-attractive** — рецензент захоче побачити QBC у списку, навіть якщо емпірично програє. Перетворити "програш QBC" у "documented failure mode" — це і є наукова цінність експерименту (Discussion-секція).
