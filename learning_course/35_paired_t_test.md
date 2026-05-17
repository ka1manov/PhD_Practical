# День 35: Paired t-test + Multiple Comparisons (inline)

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 34, bootstrap CI):** як обчислити bootstrap CI на парній різниці AULC? Скільки `B`?
2. **З 3 днів тому (Day 32, AULC):** запиши формулу AULC. Чому normalised AULC ∈ [0, 1]?
3. **З 2 днів тому (Day 33, label efficiency):** яка інтерпретація "BADGE 10× label efficiency"?

<details>
<summary>Відповіді</summary>
1. `diffs = AULC_A_seeds - AULC_B_seeds`; bootstrap resample diffs (B=1000); CI = quantile [α/2, 1-α/2] of bootstrap means. `B = 1000` standard.
2. `AULC = ∫ f1(n) dn / (n_max - n_min)`, чисельно trapezoidal rule. Normalised ∈ [0, 1] бо `f1 ∈ [0, 1]` і ми ділимо на span budget.
3. Strategy досягає target F1 за 10× менше лейблів, ніж Random. Сильна PhD-теза.
</details>

> 🎯 **TL;DR:** Paired t-test порівнює дві стратегії на **однакових seeds** — тестує H0: `mean(AULC_A - AULC_B) = 0`. Парний — бо same seeds eliminate seed-effect. Багато тестів одночасно (5 стратегій → 10 порівнянь) → **false positive inflation** → корекція через **Bonferroni** (divides α), **Holm** (sequential), або **Benjamini-Hochberg/FDR** (controls false discovery rate).

## ✨ Aha-moment
Якщо порівнюєш 5 стратегій парно — це 10 t-tests (`C(5,2) = 10`). При α=0.05 кожен тест має 5% chance false positive → **очікувано 0.5 false positives на family** of 10 tests. **Family-wise error rate (FWER)** = `1 - (1-α)^10 ≈ 40%` (а не 5%!). Bonferroni: `α_corrected = 0.05/10 = 0.005` для кожного тесту → відновлює FWER до 5%. **Без correction твої claims про significance — заколегаt nadto generous**.

## 🧒 Пояснення «як для 10-річного»

Уяви: твоя сестра і ти запускаєте 2 ракети 3 рази кожен. Ти хочеш довести, що твоя ракета летить вище. У вас однакові пускові установки (seeds).

**Naive test:** average heights твої = 100m, її = 90m → "я виграв!". Але різниця може бути випадковою.

**Paired t-test:** дивимось на **різниці в кожному запуску**:
- Запуск 1: ти 95, вона 88 → diff = +7
- Запуск 2: ти 105, вона 92 → diff = +13
- Запуск 3: ти 100, вона 90 → diff = +10

Differences = `[7, 13, 10]`. Mean = 10. Std = 3. **t = 10 / (3/√3) = 5.77** — велика статистика → ймовірність випадковості p < 0.05. **Висновок: твоя ракета значущо вище**.

**Multiple comparisons:** тепер уяви, що порівнюєш **5 типів ракет** парно (10 пар тестів). При α=0.05 у одному тесті — 5% помилки. У 10 тестах — `1 - 0.95^10 ≈ 40%` хоч одна помилка. Це багато! Bonferroni каже: "OK, перевіряй p < 0.05/10 = 0.005" → знизив family-wise error до 5%.

> 💡 **Аналогія:** Paired t-test — це **парне порівняння учнів на однаковому контрольному**. Multiple comparisons — це **поправка на те, що ти зробив 10 контрольних поспіль** (у деяких комусь обов'язково повезе).

## 📚 Розгортаємо тему

### Чому paired а не independent t-test

**Independent t-test:** припускає, що дві вибірки незалежні (наприклад, AULC BADGE з різних seeds [s_1, s_2, s_3] і AULC Random з **інших** seeds [s_4, s_5, s_6]).

**Paired t-test:** ОДНІ І ТІ Ж seeds для обох стратегій → BADGE_seed_0 і Random_seed_0 — пара. Це eliminates **seed effect** (random initialisation, batch composition variance) → tighter test, higher power.

**У AL:** ми ЗАВЖДИ використовуємо ті ж seeds для всіх стратегій (для fair comparison) → завжди paired.

### Формальний paired t-test

**H0:** `mean(d_i) = 0`, де `d_i = AULC_A_seed_i - AULC_B_seed_i`.
**H1:** `mean(d_i) ≠ 0` (two-sided) або `> 0` (one-sided).

**Test statistic:**

```
t = mean(d) / (std(d) / √n)

де:
- mean(d) = (1/n) · Σ d_i
- std(d)  = sqrt((1/(n-1)) · Σ (d_i - mean(d))²)
- n       = число seeds
```

**Degrees of freedom:** `df = n - 1`.

**P-value:** `P(|T_{df}| ≥ |t_observed|)`, де `T_{df}` — Student-t distribution. У SciPy:

```python
from scipy.stats import ttest_rel
t_stat, p_value = ttest_rel(aulc_A, aulc_B)
```

### Інтерпретація p-value

- `p < 0.05` → reject H0 at α=0.05 → "AULC_A ≠ AULC_B статистично значуще".
- `p < 0.01` → strong evidence.
- `p ≥ 0.05` → fail to reject H0 → "не маємо доказів різниці".

**Не путати:** `p-value` ≠ "ймовірність H0 істинна". Це `P(observe |t| ≥ |t_obs| | H0 true)`.

### Multiple comparisons — проблема

Якщо тестуєш **K** strategies парно — `C(K, 2)` t-tests:
- K=3: 3 tests.
- K=5: 10 tests.
- K=8: 28 tests.

**False positive inflation:** при α=0.05 кожен тест → 5% chance Type-I error. У K tests **expected false positives** = `α · K`.

**Family-Wise Error Rate (FWER):**
```
FWER = P(хоча б один false positive) = 1 - (1 - α)^K
```

- K=10: FWER ≈ `1 - 0.95^10 = 40%`.
- K=28: FWER ≈ `1 - 0.95^28 = 76%`.

**Без correction — половина твоїх claims може бути false positives.**

### Корекція 1: Bonferroni (найпростіша)

```
α_corrected = α / K
```

Кожен test перевіряється проти `α_corrected`. Якщо `p_i < α/K` → reject.

**FWER guarantee:** `FWER ≤ α` (Boole inequality).

**Pros:** проста, robust.
**Cons:** **conservative** — низька power (багато tests не пройдуть, навіть якщо є справжній effect).

**Приклад:** K=10, α=0.05 → `α_corrected = 0.005`. Reject лише якщо `p < 0.005`. Tests з `0.005 < p < 0.05` — раніше "significant", тепер ні.

### Корекція 2: Holm (Holm-Bonferroni step-down)

Sequential test: sort p-values ascending, перевіряй з найменшого:

```
1. Sort: p_(1) ≤ p_(2) ≤ ... ≤ p_(K)
2. For i = 1..K:
       if p_(i) < α / (K - i + 1):
           reject H_(i)
       else:
           stop (всі solgende — not significant)
```

**FWER guarantee:** `FWER ≤ α`.
**Pros:** uniformly **more powerful** than Bonferroni — never rejects fewer hypotheses.
**Cons:** slightly складніша implementation.

**Приклад:** K=10. `p_(1) < 0.005` → reject. `p_(2) < 0.05/9 ≈ 0.0056` → reject if p < 0.0056. ... `p_(K) < 0.05/1 = 0.05`.

### Корекція 3: Benjamini-Hochberg (FDR / BH)

**FDR (False Discovery Rate):** expected proportion of false positives **серед rejected hypotheses**.

```
1. Sort: p_(1) ≤ p_(2) ≤ ... ≤ p_(K)
2. Find largest k where p_(k) ≤ (k/K) · α
3. Reject all H_(1), ..., H_(k)
```

**FDR guarantee:** `FDR ≤ α`.

**Pros:** **значно** more powerful, ніж Bonferroni/Holm — багато реальних rejections. Стандарт у genomics / large-scale testing.
**Cons:** weaker guarantee (FDR not FWER) — допускає **деякі** false positives, але обмежує їх proportion.

**Приклад:** K=10, α=0.05. p_(1)=0.001 ≤ 0.005 → reject. p_(2)=0.008 ≤ 0.01 → reject. p_(3)=0.030 ≤ 0.015 → не reject. → stop. Rejected: H_(1), H_(2).

### Коли яку корекцію використовувати

| Correction | Guarantee | Power | Use case |
|---|---|---|---|
| **Bonferroni** | FWER ≤ α | Low | Конс ervative; small K; safety-critical claims |
| **Holm** | FWER ≤ α | Medium | "Better Bonferroni"; default for AL paper |
| **BH (FDR)** | FDR ≤ α | High | Many tests (K>20); exploratory analysis |
| **No correction** | Чомусь немає | High | НЕ ДЛЯ PUBLISHED RESULTS |

**Для AL paper recommended:** **Bonferroni** (просто, conservative — reviewer-safe) або **Holm** (трохи more powerful, ще robust). FDR — для exploratory tables; not main claims.

### Practical example: BADGE vs усі стратегії

Сценарій: 5 strategies (BADGE, LC, Margin, Random, CoreSet), 3 seeds. Парні t-tests:

```
Pair               t-stat   p-value (raw)
BADGE vs Random    +2.3     0.041
BADGE vs LC        +1.8     0.092
BADGE vs Margin    -1.2     0.230
BADGE vs CoreSet   +3.5     0.018
LC vs Random       -0.5     0.625
LC vs Margin       -2.1     0.055
LC vs CoreSet      +1.9     0.083
Margin vs Random   +0.8     0.450
Margin vs CoreSet  +2.5     0.035
Random vs CoreSet  +1.5     0.155
```

K = 10 tests. Bonferroni: `α/K = 0.005`. **Жоден** p-value < 0.005 → **0 значущих** після correction!

Holm: sort ascending. p_(1)=0.018, threshold = 0.05/10 = 0.005. p_(1) > threshold → stop. **0 rejections**.

BH (FDR): p_(1)=0.018, threshold = (1/10)·0.05 = 0.005. p_(1) > threshold → stop. **0 rejections**.

**Урок:** 3 seeds — **замало** для significant pairwise differences. Потрібно 10+ seeds **або** обмежити comparisons (наприклад, тільки BADGE vs Random — 1 test, без correction).

### Альтернатива: один primary comparison

**PhD-friendly approach:**

1. Обери **primary hypothesis** заздалегідь (e.g., "BADGE > Random for label efficiency").
2. **Один** paired t-test → один p-value.
3. **Без correction** (бо 1 test = no multiple comparison).
4. Усі інші comparisons — **secondary**, звітуй p-values без strong claims.

Це **pre-registration** approach — стандарт у clinical trials, тепер adopted у ML.

### Pitfalls

- **Independent t-test замість paired** — strawman test, much lower power.
- **`p-value` interpret як P(H0)** — НЕ те. `p` = `P(data | H0)`.
- **K=1 + correction** — useless complexity.
- **Cherry-pick best p-value** — `p < 0.05` для кожного 20-го test by chance.
- **Reporting "p=0.000"** — never zero; `p < 0.001` коректно.
- **Non-normal differences** — t-test припускає approx normal `d_i`. Якщо distribution heavily skewed, краще non-parametric (Wilcoxon signed-rank test).
- **3 seeds → t-test** — `df=2`, very wide t-distribution → low power. Min 5 для practical use.

## 🔑 Ключові факти
- 📌 **Paired t-test:** `t = mean(d) / (std(d)/√n)`, `df = n-1`.
- 📌 **Paired бо same seeds** — eliminates seed-effect.
- 📌 **H0:** mean diff = 0; **H1:** mean diff ≠ 0 (two-sided typical).
- 📌 **Multiple comparisons:** `C(K,2)` tests при K стратегіях → false positive inflation.
- 📌 **FWER без correction:** `1 - (1-α)^K`. K=10 → 40%.
- 📌 **Bonferroni:** `α_corrected = α/K`. Conservative, robust.
- 📌 **Holm:** sequential `α/(K-i+1)`. More powerful than Bonferroni, FWER guarantee.
- 📌 **BH (FDR):** controls false discovery rate, not FWER. More powerful.
- 📌 **3 seeds — замало:** `df=2`, very low power. Min 5-10 для practical t-test.
- 📌 **Bootstrap CI (Day 34) ↔ t-test:** дають consistent results; bootstrap — non-parametric, t-test — parametric (normality assumption).
- 📌 **SciPy:** `scipy.stats.ttest_rel(a, b)` для paired t-test.

## 💻 Покажи в коді

Paired t-test з multiple comparisons correction:

```python
import numpy as np
from scipy.stats import ttest_rel
from itertools import combinations


def paired_t_test_matrix(strategy_aulcs, alpha=0.05, correction="bonferroni"):
    """Paired t-test для всіх пар стратегій з correction.
    
    Parameters
    ----------
    strategy_aulcs : dict[str, list[float]]
        {strategy_name: [AULC_seed_0, AULC_seed_1, ...]}
    correction : str — 'bonferroni' | 'holm' | 'bh' | 'none'
    """
    names = list(strategy_aulcs.keys())
    pairs = list(combinations(names, 2))
    K = len(pairs)
    
    results = []
    for name_A, name_B in pairs:
        a = np.asarray(strategy_aulcs[name_A])
        b = np.asarray(strategy_aulcs[name_B])
        t_stat, p_value = ttest_rel(a, b)
        results.append({
            "pair": f"{name_A} vs {name_B}",
            "t_stat": float(t_stat),
            "p_raw": float(p_value),
        })
    
    p_raw = np.array([r["p_raw"] for r in results])
    
    if correction == "bonferroni":
        p_adj = np.minimum(p_raw * K, 1.0)
        threshold = alpha / K
    
    elif correction == "holm":
        order = np.argsort(p_raw)
        p_adj = np.empty_like(p_raw)
        for rank, idx in enumerate(order):
            p_adj[idx] = min(p_raw[idx] * (K - rank), 1.0)
        # enforce monotonicity
        for rank in range(1, K):
            i_prev = order[rank - 1]
            i_curr = order[rank]
            p_adj[i_curr] = max(p_adj[i_curr], p_adj[i_prev])
        threshold = alpha
    
    elif correction == "bh":
        order = np.argsort(p_raw)
        p_adj = np.empty_like(p_raw)
        for rank, idx in enumerate(order):
            p_adj[idx] = min(p_raw[idx] * K / (rank + 1), 1.0)
        threshold = alpha
    
    else:  # 'none'
        p_adj = p_raw
        threshold = alpha
    
    for i, r in enumerate(results):
        r["p_adjusted"] = float(p_adj[i])
        r["significant"] = bool(p_adj[i] < threshold)
    
    return results


# Приклад
strategies = {
    "BADGE":  [0.790, 0.792, 0.789],
    "Random": [0.796, 0.795, 0.797],
    "Margin": [0.807, 0.809, 0.806],
}
results = paired_t_test_matrix(strategies, correction="bonferroni")
for r in results:
    print(f"{r['pair']}: t={r['t_stat']:.2f}, p_raw={r['p_raw']:.4f}, "
          f"p_adj={r['p_adjusted']:.4f}, sig={r['significant']}")
```

**Зверни увагу:** `ttest_rel` обчислює paired t. На 3 seeds — `df=2`, `t_critical ≈ 4.3` для α=0.05 — потрібен дуже великий effect для значущості.

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Маємо diffs (BADGE - Random) = `[0.005, 0.008, 0.003]`. Обчисли `t-stat` і подивися: p < 0.05?
2. **Завдання 2.** K=6 strategies, парне порівняння. Скільки t-tests? FWER без correction (α=0.05)?
3. **Завдання 3.** З 10 p-values: `[0.001, 0.008, 0.020, 0.030, 0.040, 0.060, 0.10, 0.20, 0.50, 0.90]`. Які significant after Bonferroni? Holm? BH?
4. **Завдання 4.** Чому Holm uniformly **more powerful** ніж Bonferroni? Інтуїція.

<details>
<summary>Відповіді</summary>
1. `mean(d) = 0.00533`. `std(d) = 0.00252`. `t = 0.00533 / (0.00252/√3) = 0.00533 / 0.00145 = 3.67`. `df = 2`. `t_critical(α=0.05, df=2) ≈ 4.30`. `t=3.67 < 4.30` → fail to reject. **p ≈ 0.067 > 0.05.** Не значуще на 3 seeds.
2. K=6 → `C(6,2) = 15` tests. FWER = `1 - 0.95^15 ≈ 0.537 = 53.7%` — більше половини шансів хоча б один false positive!
3. **Bonferroni:** `α/K = 0.005`. Significant: p_(1)=0.001 < 0.005 ✓. Решта > 0.005. **1 significant.** **Holm:** p_(1)=0.001 vs `0.05/10=0.005` ✓ reject; p_(2)=0.008 vs `0.05/9≈0.0056` — 0.008 > 0.0056, stop. **1 significant.** **BH:** p_(1)=0.001 vs `(1/10)·0.05=0.005` ✓; p_(2)=0.008 vs `(2/10)·0.05=0.010` ✓; p_(3)=0.020 vs `(3/10)·0.05=0.015`, 0.020 > 0.015, stop. **2 significant.** BH більш generous.
4. Bonferroni: всі tests перевіряються проти `α/K` (constant). Holm: smallest p проверяется проти `α/K`, наступне — `α/(K-1)`, ..., останнє — `α/1=α`. Тобто пізні tests мають **mehr lenient** threshold. Якщо найменший p проходить — наступний може пройти при більш generous threshold. **Same FWER guarantee**, більш rejections.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни **уявному PhD-supervisor-у** (~3 хв):
- Формулу paired t-test: `t = mean(d) / (std(d)/√n)`.
- Чому paired а не independent у AL.
- Multiple comparisons inflation problem (FWER формулу).
- 3 corrections: Bonferroni (`α/K`), Holm (sequential), BH (FDR).
- Чому 3 seeds замало для significant claims.

Критерій успіху: пишеш t-stat formula з пам'яті, обчислюєш FWER при K=10, обираєш correction виходячи з context.

## ❓ Самоперевірка
1. Запиши формулу paired t-stat.
2. Чому paired краще independent у AL?
3. FWER при K=20 без correction?
4. Bonferroni vs Holm vs BH — який найпотужніший? Який найбезпечніший?
5. SciPy функція для paired t-test?

<details>
<summary>Відповіді</summary>
1. `t = mean(d) / (std(d) / √n)`, `d_i = AULC_A_i - AULC_B_i`, `df = n-1`.
2. Same seeds eliminate seed-effect (random init, batch composition). Differences `d_i` мають менше variance, ніж individual AULCs → tighter test, higher power.
3. `1 - 0.95^20 ≈ 0.642 = 64.2%`. Дві третини false positive risk!
4. **Найпотужніший** (most rejections): BH. **Найбезпечніший** (strongest guarantee): Bonferroni (FWER). Holm — middle ground (same FWER as Bonferroni, more power).
5. `from scipy.stats import ttest_rel; t, p = ttest_rel(a, b)`.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Paired t-test formula? | `t = mean(d) / (std(d)/√n)`, `df = n-1`, `d_i = A_i - B_i`. |
| Чому paired в AL? | Same seeds для усіх strategies → eliminates seed-effect → tighter test. |
| H0 paired t-test? | `E[d] = 0`. H1: `E[d] ≠ 0` (two-sided). |
| Multiple comparisons problem? | K tests at α each → FWER inflates до `1-(1-α)^K`. |
| FWER при K=10, α=0.05? | `≈ 40%` — без correction. |
| Bonferroni correction? | `α_corrected = α/K`. Conservative, robust, low power. |
| Holm correction? | Sequential: `p_(i) < α/(K-i+1)`. Uniform більш powerful than Bonferroni, same FWER guarantee. |
| BH/FDR correction? | Controls false discovery rate. Most powerful; weaker guarantee. |
| Скільки seeds мінімум for t-test? | 3 — technically; 5-10 — practical (df>2 → reasonable power). |
| SciPy функція? | `scipy.stats.ttest_rel(a, b)`. |
| Bootstrap CI vs t-test — equivalent? | Корельовані: parametric (t) vs non-parametric (bootstrap). Both valid; bootstrap robust до non-normality. |

## 📖 Ключова література
- **Student (W. S. Gosset) (1908)** "The Probable Error of a Mean" — Biometrika. Originatesаль t-test.
- **Bonferroni, C. E. (1936)** "Teoria statistica delle classi e calcolo delle probabilità" — Italian. Origin of Bonferroni correction.
- **Holm, S. (1979)** "A Simple Sequentially Rejective Multiple Test Procedure" — Scandinavian Journal of Statistics. Holm correction.
- **Benjamini, Y. & Hochberg, Y. (1995)** "Controlling the False Discovery Rate" — JRSS Series B. BH/FDR.
- **Demšar, J. (2006)** "Statistical Comparisons of Classifiers over Multiple Data Sets" — JMLR. Stand-de-facto reference для multiple ML comparisons. **Прочитай — стандарт у AL paper'ах**.
- **García, S. & Herrera, F. (2008)** "An Extension on Statistical Comparisons of Classifiers over Multiple Data Sets for All Pairwise Comparisons" — JMLR. Practical guidance для AL/ML.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Як ви обчислюєте significance? Як коригуєте за multiple comparisons?"
   **Як відповідати:** "Я використовую **paired t-test** (`scipy.stats.ttest_rel`) для кожної пари стратегій — paired бо ВСІ стратегії запускалися на однакових seeds (`[0, 42, 123]`), що eliminates seed-effect і дає tighter test. Для multiple comparisons я використовую **Holm-Bonferroni correction** — це більш powerful, ніж pure Bonferroni, з тією ж FWER guarantee. При K стратегіях `C(K,2)` tests; correction обов'язкова, бо без неї FWER inflates (e.g., K=10 → 40%). У Table 1 я звітую **raw p-value** і **adjusted p-value** (after Holm). Significance threshold = α=0.05 на adjusted. Додатково для robustness — **bootstrap CI на парній різниці** (Day 34) — non-parametric перевірка; consistent з parametric t-test."

2. **Питання комісії:** "Чому Holm а не FDR? Чому не просто Bonferroni?"
   **Як відповідати:** "Bonferroni — найбільш conservative, гарантує FWER ≤ α, але **низька power** — багато реальних effects ми не reject. На моїх 3-5 seeds power вже limited, додати ще more conservative correction — claim 'no significant differences' навіть при clear visual differences. **Holm** має той same FWER guarantee, але uniformly **more powerful** — sequential thresholds дають більше rejections at same safety level. **FDR/BH** ще більш powerful, але **weaker guarantee** — controls expected proportion of false positives, не їх absence. Для PhD claim 'BADGE significantly better than Random' я хочу **strong FWER control** (reviewer-safe), не FDR. Тому **Holm** — balance: правильний guarantee + reasonable power. FDR використовував би у **exploratory** Table з 20+ comparisons (genomics-style); для main paper claim — Holm."

## 🔗 Звʼязки з іншими днями
- 🔙 **Базується на:** День 34 (`34_bootstrap_ci.md`) — bootstrap CI як non-parametric alternative; День 33 (`33_label_efficiency.md`) — LE як metric для t-test; День 32 (`32_learning_curves_aulc.md`) — AULC source data; День 07 (`07_f1_macro_class_imbalance.md`) — F1 metrics.
- 🔜 **Розвивається у:** День 36 (`36_project_comparison_analysis.md`) — practical t-tests з correction на nb_comparison_executed; Day 41+ — application у `databricks-final` main results table.
- 🎓 **PhD-зв'язок:** Paired t-test + multiple comparisons correction — **mandatory** для будь-якої "X significantly better than Y" claim. Без correction → reviewer fail. У defense: "Як обираєш correction (Bonferroni/Holm/FDR)? Скільки seeds мінімум для t-test? Як interpret p-value?" — обовʼязкові питання. Це **statistical hygiene** PhD paper'у — наряду з bootstrap CI.
