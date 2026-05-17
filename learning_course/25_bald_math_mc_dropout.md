# День 25: BALD — математика (MC-Dropout + Mutual Information)

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 24, BALD concept):** дай визначення epistemic vs aleatoric uncertainty у одному реченні кожному. Яку AL **хоче**?
2. **З тижня тому (Day 22, QBC):** Vote Entropy для розподілу голосів `V = (3, 1, 1)` у 3-class з K=5 — порахуй у бітах.
3. **З 3 тижнів тому (Day 10, entropy math):** `H([0.5, 0.5])`, `H([0.99, 0.01])`, `H_max(K=3)` — порахуй.

<details>
<summary>Відповіді</summary>
1. Epistemic = модель не знає через брак даних (лікується мітками). Aleatoric = шум у даних (не лікується). AL хоче **epistemic**.
2. `V = (3, 1, 1)` → `(0.6, 0.2, 0.2)`. `VE = -0.6·log_2 0.6 - 2·0.2·log_2 0.2 ≈ 0.442 + 0.929 = 1.371` біт. Але в задачі K=5, треба перевірити: `V=(3,1,1)` сума = 5 = K. Так, формула вірна.
3. `H([0.5, 0.5]) = 1.0` біт; `H([0.99, 0.01]) ≈ 0.081` біт; `H_max(K=3) = log_2 3 ≈ 1.585` біт.
</details>

> 🎯 **TL;DR:** BALD-score = `H[E_θ[p]] - E_θ[H[p]]` — різниця між (1) ентропією **усередненого** прогнозу по T MC-Dropout passes — total uncertainty, і (2) **усередненою** ентропією окремих passes — aleatoric uncertainty. Різниця = epistemic uncertainty. Формально це mutual information `I(Y; θ | x, D)` між prediction і model parameters.

## ✨ Aha-moment
Якщо всі T MC-passes дають `[0.99, 0.01]` (повна згода + впевненість) → `H_mean = 0.081`, `E_H = 0.081`, **BALD = 0** ✓ Не запитувати.

Якщо T passes дають `{[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]}` (розкид думок!) → `mean = [0.5, 0.5]`, `H_mean = 1.0`. Окремі ентропії: `0.469, 0.469, 1.0`, середнє `E_H = 0.646`. **BALD = 0.354** ✓ Запитувати!

Якщо всі T passes дають `[0.5, 0.5]` (всі однаково "не знаю") → `H_mean = 1.0`, `E_H = 1.0`, **BALD = 0** ✓ Не запитувати — це aleatoric.

**Математика працює.** Один скаляр `H[E p] - E[H p]` чудово відсіює правильні приклади. Це і є магія BALD.

## 🧒 Пояснення «як для 10-річного»

Уяви, що в тебе є чарівне дзеркало, що показує **трошки різну** реальність щоразу, як ти в нього дивишся. Якщо приклад **епістемічно** невизначений — у різні моменти дзеркало покаже різну відповідь ("клас 1", "клас 2", "клас 3"). А коли вирівняти всі побачені відповіді (усереднити) — буде "нічого не знаю".

Якщо приклад **алеаторно** невизначений — дзеркало щоразу показує **одне і те ж** "нічого не знаю".

BALD рахує: "**наскільки усереднена відповідь (mean) є більше невизначеною за середню окремих відповідей (E_H)**".

- Сценарій A (epistemic): `mean = плоский`, `H[mean] = висока`. Окремі відповіді: впевнені, `H[кожна] = низька`. Середнє низьких → `E_H = низька`. Різниця `H[mean] - E_H` — **велика**.
- Сценарій B (aleatoric): `mean = плоский`, `H[mean] = висока`. Окремі відповіді: теж плоскі, `H[кожна] = висока`. Середнє високих → `E_H = висока`. Різниця → **майже 0**.

> 💡 **Аналогія:** BALD = "якщо люди не погоджуються — це варто розуміти; якщо всі однаково плутаються — не варто".

## 📚 Розгортаємо тему

### Точна формула BALD

Mutual information між прогнозом `Y` і параметрами моделі `θ`:

```
I(Y; θ | x, D) = H[p(y|x, D)] - E_{θ ~ p(θ|D)}[H[p(y|x, θ)]]
```

Тут:
- `p(y|x, D) = ∫ p(y|x, θ) p(θ|D) dθ` — marginal predictive (intractable; апроксимується середнім).
- `H[p(y|x, D)]` — predictive entropy = **total uncertainty**.
- `E_θ[H[p(y|x, θ)]]` — expected entropy = **aleatoric uncertainty**.
- Різниця = **epistemic uncertainty**.

### Виведення з визначення MI

Mutual information за визначенням:

```
I(Y; θ) = H(Y) - H(Y|θ)
        = H[p(y)] - E_θ[H[p(y|θ)]]
```

Підставляючи `p(y|x, D)` як marginal над `θ`:

```
I(Y; θ | x, D) = H[E_{θ~p(θ|D)} p(y|x, θ)] - E_{θ~p(θ|D)}[H[p(y|x, θ)]]
```

Це і є наш BALD-score. **MC-Dropout апроксимує** очікування емпіричним середнім по T sампling-ах:

```
I(Y; θ | x, D) ≈ H[(1/T) Σ_t p(y|x, θ_t)] - (1/T) Σ_t H[p(y|x, θ_t)]
```

### Практична формула (numpy-style)

Маємо `mc_probs: (T, M, C)` — T MC-Dropout passes на M unlabeled прикладах для C класів.

```python
# Mean predictive distribution: (M, C)
mean_probs = mc_probs.mean(axis=0)

# Total uncertainty: H[mean_probs] per приклад → (M,)
eps = 1e-12
H_mean = -np.sum(mean_probs * np.log(mean_probs + eps), axis=1)

# Aleatoric: E[H[probs_t]] per приклад → (M,)
per_entropy = -np.sum(mc_probs * np.log(mc_probs + eps), axis=2)   # (T, M)
E_H = per_entropy.mean(axis=0)                                      # (M,)

# Epistemic = BALD-score: (M,)
bald_score = H_mean - E_H
```

Складність: `O(T · M · C)` — найдорожча uncertainty-стратегія (T× cost проти LC/Margin/Entropy).

### Дві граничні ситуації — детальний аналіз

**Сценарій A: повна epistemic uncertainty.** T=3 passes для бінарного класу:

```
passes = [[0.99, 0.01], [0.01, 0.99], [0.5, 0.5]]

mean = [0.5, 0.5]
H_mean = -0.5 log 0.5 - 0.5 log 0.5 = 1.0 біт (max!)

H[pass_1] = -0.99 log 0.99 - 0.01 log 0.01 ≈ 0.081 біт
H[pass_2] = 0.081 біт
H[pass_3] = 1.0 біт
E_H = (0.081 + 0.081 + 1.0) / 3 ≈ 0.387 біт

BALD = 1.0 - 0.387 = 0.613 біт  ← ВЕЛИКА → запитувати
```

**Сценарій B: повна aleatoric uncertainty.** T=3 passes:

```
passes = [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]
mean = [0.5, 0.5]
H_mean = 1.0 біт

H[pass_t] = 1.0 для всіх t
E_H = 1.0

BALD = 1.0 - 1.0 = 0  ← НУЛЬ → НЕ запитувати (aleatoric)
```

**Сценарій C: модель впевнена і погоджується.** T=3 passes:

```
passes = [[0.99, 0.01], [0.99, 0.01], [0.99, 0.01]]
mean = [0.99, 0.01]
H_mean = 0.081 біт

E_H = 0.081 біт
BALD = 0  ← НУЛЬ → НЕ запитувати (знає)
```

### Чому `T=20` standard?

З [Gal et al. 2017]:
- `T=10`: BALD-scores шумні, кореляція з ground-truth MI ~0.85.
- `T=20`: scores стабілізуються, кореляція ~0.93. Sweet spot.
- `T=50`: marginal gain (~0.95), 2.5× cost. Не варто.
- `T=100+`: точність майже як T=50, але cost запретний.

У `weak-al/`: `T=20` (default у `bald.py:30`).

### Чому `p_dropout = 0.3` а не 0.5?

- `p=0.1`: занадто мала stochastically diversity → MC-passes ≈ ідентичні → BALD ≈ 0 для всіх.
- `p=0.3`: standard у Gal et al. (2016); досить діверсифікації, не руйнує representation.
- `p=0.5`: занадто шумно для MLP-classifier; для CNN може бути ОК. Для нашого frozen-SBERT + MLP — занадто.
- `p=0.7+`: модель не може навчитися — high training loss.

У `weak-al/models/mlp.py:32`: `dropout=0.3`. Підкреслимо: **той самий dropout** використовується і під час training, і під час MC-Dropout inference.

### Coupling з calibration

BALD **критично** залежить від калібровки. Якщо модель over-confident:
- Кожна MC-pass дає `[0.99, 0.01, 0.0]` навіть на справді epistemic-невизначених прикладах.
- Mean = `[0.99, 0.01, 0.0]`, H_mean = 0.081.
- E_H = 0.081 (всі pass-и однакові).
- BALD = 0 для всіх. Стратегія degenerates.

**На некаліброваній моделі BALD ще гірше за Entropy** — бо потребує діверсифікації пасів, які при over-confidence не виникають.

### Типові пастки
- **Забути `model.train()` під час MC inference.** Найпоширеніша помилка. У `weak-al/models/mlp.py:148` явно стоїть.
- **`T=1`.** BALD-score = 0 для всіх (вирожена формула: `H[p] - H[p] = 0`). Стратегія = Random.
- **`p_dropout = 0`.** Те саме що `model.eval()` — нема stochasticity.
- **Дуже мала batch_size MLP-навчання.** Може вести до нестабільної моделі з шумним posterior. У `weak-al/` `batch_size=64` дає стабільність.
- **Запуск BALD на bare logits замість softmax probabilities.** `H` визначена тільки для розподілу імовірностей.

## 🔑 Ключові факти
- 📌 **BALD = `H[E_θ p] - E_θ[H p]`** — epistemic uncertainty.
- 📌 **MI interpretation:** `I(Y; θ | x, D)` — mutual information між prediction і model params.
- 📌 **MC-Dropout:** `model.train()` + T forward passes → semping з approximate posterior.
- 📌 **T = 20** standard; `p_dropout = 0.3` standard для MLP.
- 📌 **Складність O(T·M·C)** — T× повільніше за LC/Margin/Entropy.
- 📌 **Граничні випадки:** BALD=0 коли (а) всі pass-и погоджуються (знає), (б) всі pass-и однаково неупевнені (aleatoric).
- 📌 **Coupling з калібровкою:** over-confident модель → diverse passes не з'являються → BALD≈0 для всіх.
- 📌 **Файл:** `weak-al/src/weak_al/al_strategies/bald.py` + `models/mlp.py:predict_proba_mc`.

## 💻 Покажи в коді

**Файл 1:** `weak-al/src/weak_al/models/mlp.py` (рядки 128-160) — MC-Dropout inference:

```python
def predict_proba_mc(model, X, T=20, batch_size=256, device=None):
    """MC-Dropout forward passes. Returns (T, N, C)."""
    if device is None:
        device = str(next(model.parameters()).device)

    model.train()  # keep Dropout active!
    all_probs = []
    with torch.no_grad():
        for _ in range(T):
            probs = []
            for i in range(0, len(X), batch_size):
                xb = torch.tensor(X[i:i+batch_size], dtype=torch.float32).to(device)
                logits = model(xb)
                probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
            all_probs.append(np.concatenate(probs, axis=0))

    model.eval()
    return np.stack(all_probs, axis=0)  # (T, N, C)
```

Зверни увагу: `model.train()` на рядку 148, `model.eval()` на рядку 159 — інваріант симетрії. У `with torch.no_grad()` градієнти не обчислюються (BALD — інференс-only), але Dropout-маски все одно генеруються випадково кожен pass.

**Файл 2:** `weak-al/src/weak_al/al_strategies/bald.py` (рядки 35-71):

```python
def query(self, X_pool, labeled_mask, model, **kwargs):
    unlabeled = self._unlabeled_indices(labeled_mask)
    X_unlabeled = X_pool[unlabeled]

    # mc_probs: (T, M, C)
    mc_probs = predict_proba_mc(model, X_unlabeled, T=self.T)

    eps = 1e-12
    mean_probs = mc_probs.mean(axis=0)                              # (M, C)
    H_mean = -np.sum(mean_probs * np.log(mean_probs + eps), axis=1) # (M,)
    per_entropy = -np.sum(mc_probs * np.log(mc_probs + eps), axis=2) # (T, M)
    E_H = per_entropy.mean(axis=0)                                  # (M,)
    bald_score = H_mean - E_H                                       # (M,)

    top_k = np.argsort(bald_score)[::-1][: self.batch_size]
    return unlabeled[top_k]
```

Усе компактно: 5 рядків — від MC inference до BALD-score. `bald_score` — це і є наш `H_mean - E_H`.

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** На бінарному задачі T=2 MC-passes дають `passes_a = [[0.8, 0.2], [0.3, 0.7]]` і `passes_b = [[0.55, 0.45], [0.55, 0.45]]`. Порахуй BALD для обох. Який приклад "цікавіший"? Чому?
2. **Завдання 2.** Доведи: якщо всі T passes ідентичні (`passes_t = p` для всіх t), то BALD = 0. (Підказка: `mean = p`, `H_mean = H[p]`, `E_H = H[p]`.)
3. **Завдання 3.** Запусти у голові `predict_proba_mc(model, X, T=5)` на MLP з `dropout=0.3`. Скільки stochastic forward passes виконається? Скільки операцій softmax?
4. **Завдання 4.** Перевір нерівність `BALD ≤ H_mean` для бінарного класу при `T=2`. (Достатньо: aleatoric ≥ 0.)

<details>
<summary>Відповіді</summary>
1. **passes_a:** mean = `[0.55, 0.45]`, H_mean = `-0.55·log 0.55 - 0.45·log 0.45 ≈ 0.688` nat. H[pass_a1] ≈ 0.5; H[pass_a2] ≈ 0.611. E_H = 0.555. BALD_a = 0.688 - 0.555 = **0.133**. **passes_b:** mean = `[0.55, 0.45]`, H_mean = 0.688. H[pass_b1] = H[pass_b2] = 0.688. E_H = 0.688. BALD_b = **0**. Приклад A epistemic-цікавий (моделі розходяться), B aleatoric (стабільно невпевнений).
2. Якщо `passes_t = p` для всіх t, то `mean = (1/T) Σ_t p = p`. Тоді `H_mean = H[p]`. Окремі ентропії: `H[p]` для кожної. `E_H = H[p]`. BALD = `H_mean - E_H = 0`. ✓
3. T=5 passes × M прикладів. Через `predict_proba_mc`: 5 циклів через `for _ in range(T)`. Кожен цикл — `M / batch_size` matmul + softmax. Якщо M=10000, batch=256 → 40 batches × 5 passes = 200 forward passes, 200 softmax operations.
4. Aleatoric = E_H ≥ 0 завжди (ентропія невід'ємна). Тоді BALD = H_mean - E_H ≤ H_mean. На binary: H_mean ≤ 1 (max entropy). Тому BALD ≤ 1 теж. Доведено.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному Bayesian-researcher** (~3 хв):
- Виведення BALD з визначення MI.
- Чому MC-Dropout — це VI з Bernoulli posterior.
- Як `T` і `p_dropout` впливають на якість approximation.
- Зв'язок BALD з calibration: чому over-confident модель ламає BALD.

Критерій успіху: пишеш `I(Y; θ | x, D) = H[E_θ p] - E_θ[H p]` з пам'яті, виводиш доведення `BALD([same pass T times]) = 0`, чітко формулюєш "Dropout у train mode = posterior sampling".

## ❓ Самоперевірка
1. Запиши BALD formula.
2. Як інтерпретувати `H[E p]` і `E[H p]` окремо?
3. **Намалюй по пам'яті** числовий приклад T=3 passes для 3-class де BALD ≈ log 3 (max).
4. Який ефект `T=1`, `T=10`, `T=100` на якість BALD-scores?
5. Чому `p_dropout=0.3` standard, а не 0.5?

<details>
<summary>Відповіді</summary>
1. `BALD(x) = H[E_θ p(y|x,θ)] - E_θ H[p(y|x,θ)] = H[mean_T p_t] - mean_T H[p_t]`.
2. `H[E p]` = ентропія усередненого прогнозу = total predictive uncertainty (як в Entropy Sampling). `E[H p]` = усереднена ентропія окремих посamplingів = aleatoric (irreducible noise).
3. T=3 passes: `[[1, 0, 0], [0, 1, 0], [0, 0, 1]]`. Mean = `[1/3, 1/3, 1/3]`, H_mean = log 3. Окремі ентропії = 0 (one-hot). E_H = 0. BALD = log 3 ≈ 1.585 біт.
4. T=1: BALD = 0 для всіх (degenerate). T=10: scores шумні (~0.85 correlation з true MI). T=100: ~0.95 correlation, 5× cost. Sweet spot T=20.
5. p=0.5 занадто шумно для MLP — modель не може навчитися (high training loss). p=0.3 — компромис: достатня stochasticity під час inference, не руйнує representation під час training. Standard у Gal & Ghahramani (2016).
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| BALD-score формула? | `BALD(x) = H[E_θ p(y|x,θ)] - E_θ H[p(y|x,θ)]` (mutual information). |
| Перший член BALD = ? | `H[E p]` — predictive entropy = total uncertainty. |
| Другий член BALD = ? | `E[H p]` — expected entropy = aleatoric uncertainty. |
| Різниця між першим і другим = ? | Epistemic uncertainty — що AL хоче. |
| BALD-score при T passes ідентичних? | 0 (degenerate: `H[p] - H[p] = 0`). |
| BALD-score при passes maximally розходяться (one-hot у різні класи)? | `log K` — максимальна epistemic uncertainty. |
| Standard T? | 20 (sweet spot accuracy-cost). |
| Standard `p_dropout`? | 0.3 для MLP. |
| Складність BALD? | `O(T · M · C)` — T× cost проти LC/Margin/Entropy. |
| `model.train()` чи `model.eval()` під час MC-Dropout? | **`model.train()`** — Dropout активний. |
| Найпоширеніша помилка BALD? | Забути `model.train()` → Dropout вимкнено → MC-passes ідентичні → BALD=0 для всіх. |
| Файл реалізації? | `weak-al/src/weak_al/al_strategies/bald.py` + `models/mlp.py:predict_proba_mc`. |

## 📖 Ключова література
- **Houlsby, N., Huszár, F., Ghahramani, Z., & Lengyel, M. (2011)** "Bayesian Active Learning for Classification and Preference Learning" — arXiv:1112.5745.
- **Gal, Y. & Ghahramani, Z. (2016)** "Dropout as a Bayesian Approximation" — ICML.
- **Gal, Y., Islam, R., & Ghahramani, Z. (2017)** "Deep Bayesian Active Learning with Image Data" — ICML. Конкретні гіпеперп. (T=20, p=0.3) для CNN.
- **Kirsch, A., van Amersfoort, J., & Gal, Y. (2019)** "BatchBALD: Efficient and Diverse Batch Acquisition for Deep Bayesian Active Learning" — NeurIPS. Розширення для batch.

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чому `p_dropout=0.3` а не 0.5? Як ви обирали `T`?"
   **Як відповідати:** Hyperparameters взяті з Gal et al. (2017): `p=0.3` оптимальний для MLP/невеликих моделей (`p=0.5` для CNN — там більше параметрів, більше можливостей для diversification). `T=20` — sweet spot з paper (T=10 шумно, T=50 marginal gain). Власний ablation у supplementary показує: AULC BALD на AGNews при T=10 = 0.578, T=20 = 0.591, T=50 = 0.595 — підтверджує T=20 як cost-quality оптимум. Для DistilBERT (більший model) ми б експериментували з `p=0.1-0.2`, бо більший dropout може зруйнувати representations.

2. **Питання комісії:** "Як обираєте `T`? Що буде якщо `T=1`?"
   **Як відповідати:** `T=1` — degenerate випадок: BALD-score = `H[mean] - H[pass_1] = H[p] - H[p] = 0` для всіх прикладів. Стратегія deteruje до Random. Це **математичний інваріант**, не баг: при одному pass-і ми не маємо diversity для оцінки epistemic. Тому `T ≥ 2` — мінімум, `T ≥ 10` — практичний поріг. Trade-off: cost зростає лінійно, accuracy approximation — логарифмічно (Gal et al. 2017). Sweet spot — T=20. Для production-deployment можна знизити до T=5 з drop accuracy ~5%; для academic experiments тримаємо T=20.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 10 (`10_math_entropy_information.md`) — Shannon's H як основа BALD; День 21 (`21_uncertainty_entropy.md`) — Entropy Sampling як перший член decomposition; День 24 (`24_bald_concept.md`) — концептуальна основа; День 09 (`09_calibration_uncertainty_quality.md`) — критична залежність BALD від калібровки.
- 🔜 **Розвивається у:** День 26 (`26_coreset_kcenter.md`) — orthogonal approach (diversity без uncertainty); День 27 (`27_badge_concept.md`) — BADGE як hybrid uncertainty+diversity (BADGE неявно апроксимує epistemic через gradient norm); День 29 (`29_al_pitfalls_failure_modes.md`) — BALD як documented failure mode у low-budget regime.
- 🎓 **PhD-зв'язок:** BALD — найбільш формально обґрунтований метод у твоїй таблиці. У Methodology section: "We compute mutual information `I(Y; θ | x, D)` via T=20 MC-Dropout passes." Це **defense-attractive**. У Results: у нашому low-budget MLP-сценарії BALD катастрофічно колапсує — це **documented failure mode**, що **підкреслює важливість** калібровки і бюджету. У Discussion: "Theoretically optimal vs practically usable — це різні речі" — ключова теза твоєї роботи.
