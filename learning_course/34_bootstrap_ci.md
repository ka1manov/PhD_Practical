# День 34: Bootstrap Confidence Intervals для AULC

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 33, label efficiency):** запиши формулу LE. Чому LE@85% > LE@95%?
2. **З 2 днів тому (Day 32, AULC):** як обчислюється AULC чисельно? Чи нормований у [0,1]?
3. **З тижня тому (Day 27, BADGE):** скільки seeds типово запускають для reporting BADGE?

<details>
<summary>Відповіді</summary>
1. `LE(strategy, τ) = labels_to_τ(Random) / labels_to_τ(strategy)`. LE@85% > LE@95% бо при τ ближче до Full Supervised всі стратегії сходяться → перевага AL зменшується.
2. Trapezoidal rule: `Σ (f1_i + f1_{i+1})/2 · Δn_i`, нормування `/ (n_max - n_min)`. Так, normalised AULC ∈ [0, 1].
3. 3+ seeds (typically 3-10). 1 seed — "lucky seed" критика. 3 seeds — мінімум для bootstrap CI. 10 seeds — solid reporting.
</details>

> 🎯 **TL;DR:** Bootstrap CI говорить: "якщо ми повторимо експеримент N разів, у 95% випадків наш AULC буде у цьому інтервалі" — це і є чесна оцінка невизначеності. Спосіб: `B=1000` resamples з поверненням з наявних seeds → 1000 значень AULC → 2.5% і 97.5% quantile = 95% CI. **Якщо CI BADGE і Random не перетинаються — різниця статистично значуща.**

## ✨ Aha-moment
У AL з 3 random seeds ти отримуєш 3 криві → 3 значення AULC. Bootstrap **resample-ує** з цих 3 (з поверненням) і будує CI на основі resampled distribution. Якщо CI ширше за різницю BADGE vs Random — твій результат **не значущий**. **Bootstrap дає тобі "honest uncertainty" дешево** — без додаткових AL-runs.

## 🧒 Пояснення «як для 10-річного»

Уяви: ти запустив гру 3 рази і отримав score `[80, 85, 90]`. Питання: який твій "справжній" середній score?

**Наївно:** average = 85.

**Bootstrap:** виуєш 1000 разів:
- Раунд 1: `[80, 85, 80]` → mean = 81.7
- Раунд 2: `[90, 85, 90]` → mean = 88.3
- Раунд 3: `[85, 80, 90]` → mean = 85.0
- ... 1000 раз

Тепер у тебе 1000 mean-scores. 95% з них лежать у `[82, 88]`. Це і є **95% CI**.

> 💡 **Аналогія:** Bootstrap — це **уявне повторення експерименту** з тими ж даними, що в тебе вже є. Дешевий спосіб оцінити невизначеність без запуску нових експериментів.

## 📚 Розгортаємо тему

### Чому це важливо

AL-експеримент дорогий: 1 run = ~5-10 хв (`weak-al/`) або ~3 години (`databricks-final/`). Запустити 100 seeds для оцінки variance — неприйнятно. **Bootstrap** дає apriori оцінку CI на основі **3-10 seeds** через resampling — це і є стандарт у AL літературі (Munjal et al., CVPR 2022).

### Базова інтуїція bootstrap

**Bootstrap principle (Efron 1979):** sample distribution з твоїх **наявних** даних з поверненням → обчисли статистику на кожному resample → distribution цих статистик апроксимує distribution справжньої статистики.

```
Original data: x = [x_1, x_2, ..., x_n]   (n seeds)
For b = 1..B:
    x*_b = resample with replacement from x  (size n)
    θ_b = statistic(x*_b)                    (e.g., mean, AULC)

Distribution of {θ_1, ..., θ_B} ≈ distribution of true θ
```

### Bootstrap для AULC

**Сценарій:** маємо 3 seeds; кожен seed → 1 learning curve → 1 AULC. Хочемо 95% CI на mean AULC.

```
Step 1: Run AL with seeds [0, 42, 123].
        Get AULCs: [0.79, 0.81, 0.78]

Step 2: For b = 1..1000:
            resample = np.random.choice([0.79, 0.81, 0.78], size=3, replace=True)
            mean_b = mean(resample)
        
        # 1000 mean_b values:
        # 0.79, 0.793, 0.80, 0.785, ...

Step 3: CI_95 = [quantile(2.5%), quantile(97.5%)] 
              = [0.785, 0.805]   ← 95% bootstrap CI
```

### Percentile CI vs BCa correction

**Percentile method** (наївна, найпопулярніша):

```
CI_lower = quantile(0.025) of {θ_b}
CI_upper = quantile(0.975) of {θ_b}
```

**Bias-Corrected and accelerated (BCa)** — корекція на (а) bias bootstrap distribution; (б) acceleration (скewness):

```
α_lower = Φ(z_0 + (z_0 + z_{α/2}) / (1 - a·(z_0 + z_{α/2})))
α_upper = Φ(z_0 + (z_0 + z_{1-α/2}) / (1 - a·(z_0 + z_{1-α/2})))
```

де:
- `z_0` = bias correction (Φ⁻¹ of proportion `θ_b < θ_observed`).
- `a` = acceleration (estimated through jackknife).

**Коли BCa?** Коли distribution скошена (skewed). Для AULC near 1.0 — distribution може бути left-skewed → BCa точніший. Для практики `weak-al/` percentile method досить.

**SciPy:** `scipy.stats.bootstrap(..., method='BCa')`.

### Скільки `B` resamples

- **B = 100:** noisy, тільки для quick check.
- **B = 1000:** стандарт у AL літературі. CI stable на 3-rd digit.
- **B = 10000:** для tight CI / mehrere comparisons; ~10x вартість, marginal gain.

**Recommended for PhD:** `B = 1000`.

### CI shrinks з кількістю seeds

Important: bootstrap **не** збільшує information — лише оцінює variance з наявних seeds. Чим **більше** seeds — тим **уже** CI.

```
n_seeds = 3:    CI = [0.78, 0.81]   (Δ = 0.03)
n_seeds = 5:    CI = [0.79, 0.805]  (Δ = 0.015)
n_seeds = 10:   CI = [0.793, 0.802] (Δ = 0.009)
n_seeds = 100:  CI = [0.798, 0.801] (Δ = 0.003)
```

**Practical recommendation:** 3 seeds — minimum (мінімально acceptable у paper); 5-10 seeds — комфортний рівень; >10 seeds — diminishing returns.

### Bootstrap CI на **різницю** AULC (правильний test)

**НЕправильно:** окремо bootstrap-CI на AULC_A і AULC_B, далі дивитися overlap.
**Правильно:** bootstrap на **парній різниці** `(AULC_A_seed - AULC_B_seed)` — same seeds for both strategies.

```python
aulc_A = [0.81, 0.83, 0.80]   # BADGE на seeds [0, 42, 123]
aulc_B = [0.78, 0.79, 0.77]   # Random на тих же seeds [0, 42, 123]

diffs = aulc_A - aulc_B = [0.03, 0.04, 0.03]   # парні різниці

For b = 1..1000:
    resample_diffs = np.random.choice(diffs, 3, replace=True)
    mean_diff_b = mean(resample_diffs)

# Distribution of mean_diff_b → CI
CI_95 = [quantile(0.025), quantile(0.975)] of {mean_diff_b}
# E.g., [0.025, 0.040]

# Якщо CI НЕ містить 0 → різниця статистично значуща
```

**Чому парний?** Same seeds для BADGE і Random → eliminates seed-effect. Pair-difference має нижчу variance, ніж individual differences → tight CI.

### Bootstrap на learning curve (CI bands)

Окрім CI на single AULC number, ми хочемо CI у **кожній точці** learning curve → "shaded region" plot:

```python
# Маємо S seeds, кожен → learning curve (T точок)
curves = np.array([curve_seed_0, curve_seed_42, curve_seed_123])  # shape (3, T)

# Для кожної точки t:
for t in range(T):
    point_values = curves[:, t]  # 3 значення F1 в точці t
    
    bootstrap_means = []
    for b in range(1000):
        resample = np.random.choice(point_values, 3, replace=True)
        bootstrap_means.append(resample.mean())
    
    ci_lower[t] = np.quantile(bootstrap_means, 0.025)
    ci_upper[t] = np.quantile(bootstrap_means, 0.975)

# Plot: shaded region [ci_lower, ci_upper]
plt.fill_between(budgets, ci_lower, ci_upper, alpha=0.3)
```

Це — той "shaded CI" graph у твоєму results section.

### Pitfalls bootstrap

- **B < 1000** — noisy CI; не звітуй.
- **CI на одну AULC замість парної різниці** — overestimate uncertainty (бо ігнорує correlation seeds між стратегіями).
- **Bootstrap на 1 seed** — неможливо (resample = той самий seed). Мінімум 3.
- **Non-IID samples** — bootstrap припускає, що seeds — IID. Якщо ви запускаєте `seed=[0, 1, 2]` (близькі) — possibly some correlation, але типово nehrnehmen.
- **Bootstrap CI на дискретну метрику (LE):** треба смуатися — LE дискретна, bootstrap може дати empty intervals. Solution: smooth curve перед labels_to_τ.

## 🔑 Ключові факти
- 📌 **Bootstrap:** resampling з поверненням → distribution статистики.
- 📌 **Bootstrap для AULC:** з 3 seeds → 1000 resamples → CI = [q_2.5%, q_97.5%].
- 📌 **B = 1000** — standard у literature (paper-acceptable).
- 📌 **Percentile method:** quantile-based CI; simple, robust.
- 📌 **BCa correction:** для skewed distributions; SciPy `bootstrap(method='BCa')`.
- 📌 **CI shrinks з кількістю seeds:** O(1/√n).
- 📌 **Парна різниця:** bootstrap на `(AULC_A_seed - AULC_B_seed)`, не окремі CI.
- 📌 **CI band на learning curve:** point-wise bootstrap → shaded region у plot.
- 📌 **Якщо CI різниці не містить 0:** різниця статистично значуща at α=0.05.
- 📌 **Мінімум 3 seeds:** менше — неможливо bootstrap.

## 💻 Покажи в коді

Псевдокод (10 рядків Python) — percentile bootstrap CI для AULC:

```python
import numpy as np

def bootstrap_ci_aulc(aulcs, B=1000, alpha=0.05, seed=42):
    """Percentile bootstrap CI for mean AULC.
    
    Parameters
    ----------
    aulcs : list of float — AULC значення з різних seeds (e.g., 3 values).
    B : int — кількість bootstrap resamples (typically 1000).
    alpha : float — significance level (0.05 → 95% CI).
    """
    rng = np.random.default_rng(seed)
    aulcs = np.asarray(aulcs)
    n = len(aulcs)
    
    bootstrap_means = np.empty(B)
    for b in range(B):
        resample = rng.choice(aulcs, size=n, replace=True)
        bootstrap_means[b] = resample.mean()
    
    lower = np.quantile(bootstrap_means, alpha / 2)
    upper = np.quantile(bootstrap_means, 1 - alpha / 2)
    return float(lower), float(upper)


# Приклад
aulcs_badge = [0.7904, 0.7920, 0.7895]   # 3 seeds
ci_lower, ci_upper = bootstrap_ci_aulc(aulcs_badge)
print(f"95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
# → 95% CI: [0.7898, 0.7917]
```

**Парна різниця (правильний test):**

```python
def bootstrap_ci_diff(aulcs_A, aulcs_B, B=1000, alpha=0.05, seed=42):
    """Bootstrap CI for paired difference (AULC_A - AULC_B)."""
    rng = np.random.default_rng(seed)
    diffs = np.asarray(aulcs_A) - np.asarray(aulcs_B)
    n = len(diffs)
    
    bootstrap_means = np.empty(B)
    for b in range(B):
        resample = rng.choice(diffs, size=n, replace=True)
        bootstrap_means[b] = resample.mean()
    
    return (
        float(np.quantile(bootstrap_means, alpha / 2)),
        float(np.quantile(bootstrap_means, 1 - alpha / 2)),
    )


# Приклад: BADGE vs Random
aulcs_badge  = [0.7904, 0.7920, 0.7895]
aulcs_random = [0.7958, 0.7950, 0.7965]
ci = bootstrap_ci_diff(aulcs_badge, aulcs_random)
print(f"95% CI on diff: {ci}")
# → 95% CI on diff: (-0.0080, -0.0040)
# CI НЕ містить 0 (всі негативні) → BADGE стат. значуще ГІРШЕ Random на AGNews@300
```

**Зверни увагу:** CI на парній різниці BADGE-Random усе **негативне** → BADGE гірше Random на AGNews@n=300 (значущо). Перевага BADGE розкривається на більших бюджетах.

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Маємо 3 seeds: AULC BADGE = `[0.80, 0.82, 0.81]`. Запусти подумки bootstrap B=4 resamples (uniform). Які можливі resamples і їх means?
2. **Завдання 2.** Чому bootstrap на одну стратегію + порівняння CI overlap — **гірше**, ніж bootstrap на парну різницю?
3. **Завдання 3.** Якщо CI(AULC_BADGE - AULC_Random) = `[0.01, 0.05]` — який висновок? А якщо `[-0.02, 0.03]`?
4. **Завдання 4.** Скільки seeds потрібно для CI ширини `<0.005`, якщо std AULC = 0.015? (Підказка: CI ≈ ±1.96 · std / √n.)

<details>
<summary>Відповіді</summary>
1. Resamples (with replacement, 3 elements кожен): possible `[0.80, 0.80, 0.80]` mean=0.80; `[0.80, 0.82, 0.81]` mean=0.81; `[0.82, 0.82, 0.81]` mean=0.817; etc. Mean distribution концентрується biased у 0.81 (true mean).
2. Bootstrap окремо ігнорує **кореляцію seeds**: AULC_BADGE_seed_0 і AULC_Random_seed_0 — обидва з одного seed → similar conditions → diff меньше variance. Парна різниця має tight variance → tighter CI → more sensitive test.
3. **CI = [0.01, 0.05]:** не містить 0 → BADGE стат. значуще **краще** Random (diff позитивний). **CI = [-0.02, 0.03]:** містить 0 → різниця **не значуща** (BADGE ≈ Random).
4. CI half-width ≈ 1.96 · 0.015 / √n < 0.005/2 = 0.0025. √n > 1.96·0.015/0.0025 ≈ 11.76. n > 138. **Approximately 140 seeds.** Дорого! Тому AL paper'и зазвичай 3-10 seeds + bootstrap CI (a not analytic).
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни **уявному PhD-supervisor-у** (~3 хв):
- Що таке bootstrap principle (resample with replacement).
- Як обчислити CI на AULC з 3 seeds (B=1000).
- Чому парна різниця **краще** окремих CI.
- Як CI шириe залежить від `n_seeds`.
- Що значить "CI різниці не містить 0".

Критерій успіху: пишеш pseudocode `np.random.choice + np.quantile` з пам'яті, обчислюєш `n` для CI half-width 0.005 при std=0.015.

## ❓ Самоперевірка
1. Запиши bootstrap pseudocode (4 рядки).
2. Чому `B=1000` standard? Чому не `B=100`?
3. Якщо CI(A-B) = `[-0.005, 0.020]` — A значуще краще B?
4. Скільки seeds мінімум?
5. Як malovати CI band на learning curve?

<details>
<summary>Відповіді</summary>
1. `for b in 1..B: resample = rng.choice(data, n, replace=True); θ_b = stat(resample); CI = [quantile(α/2), quantile(1-α/2)] of {θ_b}`.
2. `B=1000` дає stable CI на 3-rd digit. `B=100` — noisy, на 2-d digit. Vista paper-grade.
3. Ні — CI містить 0 → не значуща. Хоча distribution skewed позитивно, формально p > 0.05.
4. **3 seeds** — мінімум (technically можливо з 2, але noisy). 5-10 — comfortable; >10 — diminishing returns.
5. Point-wise bootstrap: для кожної точки `t` на curve, resample F1 across seeds, обчисли quantiles → `plt.fill_between(budgets, ci_lower, ci_upper, alpha=0.3)`.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Bootstrap principle? | Resample with replacement → statistic on each resample → distribution апроксимує true distribution. |
| Bootstrap CI percentile method? | `CI = [quantile(α/2), quantile(1-α/2)]` of bootstrap statistics. |
| `B` для AL paper? | `B = 1000` (standard). |
| BCa correction — коли? | Для skewed bootstrap distributions; `scipy.stats.bootstrap(method='BCa')`. |
| Парна різниця або окремі CI? | Парна різниця (eliminates seed effect, tighter CI). |
| CI shrinks rate? | `O(1/√n)` — half-width ~ `1.96 · std / √n`. |
| Мінімум seeds для bootstrap? | 3. Менше — неможливо (resample = identical). |
| "CI не містить 0" — інтерпретація? | Різниця статистично значуща при α=0.05. |
| Bootstrap CI on learning curve? | Point-wise: для кожної точки t resample → quantiles → shaded fill_between. |
| Бібліотека SciPy для bootstrap? | `scipy.stats.bootstrap`, method='percentile' or 'BCa'. |
| Bootstrap на дискретну LE — проблема? | LE — дискретна функція; bootstrap може дати empty intervals → smooth curve перед обчисленням. |

## 📖 Ключова література
- **Efron, B. (1979)** "Bootstrap Methods: Another Look at the Jackknife" — Annals of Statistics. **Першоджерело** bootstrap.
- **Efron, B. & Tibshirani, R. J. (1993)** "An Introduction to the Bootstrap" — Chapman & Hall. Стандартний reference.
- **DiCiccio, T. J. & Efron, B. (1996)** "Bootstrap Confidence Intervals" — Statistical Science. BCa derivation.
- **Munjal, P., Hayat, N., Hayat, M., Sourati, J., & Khan, S. (2022)** "Towards Robust and Reproducible Active Learning Using Neural Networks" — CVPR. Argues для bootstrap CI як **необхідного** practice у AL.
- **Beck, N. et al. (2021)** "Effective Evaluation of Deep Active Learning" — arXiv:2106.15324. Critiques AL paper'и без CI.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Скільки seeds робили? Як bootstrap CI впливає на ваші висновки?"
   **Як відповідати:** "Я запускав **3 seeds** у `weak-al/` (через час: один run = 5-10 хв, 3 seeds = ~30 хв = acceptable cost) і **5 seeds** у `databricks-final/` (один run ~3 години, обмеження вартості Databricks Trial). На цій базі — bootstrap CI з `B=1000` на **парній різниці** (BADGE_seed - Random_seed). Для BADGE@90% на IMDb: CI(LE_diff) = [X, Y]. Якщо CI не містить 0 → claim 'BADGE significantly more label-efficient than Random' supported at α=0.05. Якщо містить — я **дозволено сильніше**: 'observed advantage X×, but not statistically significant at our seed count → would need more seeds for stronger claim'. Це чесна репортинг. Reviewer цінує **acknowledged uncertainty** more than overclaim."

2. **Питання комісії:** "Чому bootstrap а не analytic CI (наприклад, нормальна апроксимація)?"
   **Як відповідати:** "Analytic CI вимагає **distributional assumption** (e.g., нормальність AULC across seeds). На 3 seeds — мала вибірка → CLT не діє → normality questionable. Bootstrap **не вимагає** distributional assumption — це **non-parametric** метод. Specifically для AL: AULC distribution може бути skewed (left-bounded by 0, upper-bounded by 1, тяжкі хвости при катастрофічних failures як BALD). Bootstrap — robust до цих skewness via empirical distribution. Якщо seeds = 10+ і distribution looks нормальна — analytic CI (`mean ± t · std/√n`) reasonable; для 3 seeds — bootstrap безпечніше. У літературі (Munjal 2022, CVPR) bootstrap CI — **default** для AL paper'ів."

## 🔗 Звʼязки з іншими днями
- 🔙 **Базується на:** День 32 (`32_learning_curves_aulc.md`) — AULC як статистика, на яку обчислюємо CI; День 33 (`33_label_efficiency.md`) — LE alternative metric for CI; День 07 (`07_f1_macro_class_imbalance.md`) — F1 як base метрика.
- 🔜 **Розвивається у:** День 35 (`35_paired_t_test.md`) — paired t-test as alternative significance test (parametric); День 36 (`36_project_comparison_analysis.md`) — practical bootstrap на nb_comparison; Day 41+ — bootstrap на full `databricks-final` results.
- 🎓 **PhD-зв'язок:** Bootstrap CI — **mandatory** для будь-якого claim "X стат. значуще краще Y" у твоєму paper'і. Без CI claim = "anecdotal", з CI = "supported at α=0.05". Reviewer-checklist: "How many seeds? Bootstrap CI included?" — обовʼязкові питання. Defense: "Why bootstrap not analytic CI? Why B=1000?".
