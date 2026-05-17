# День 36 [🛠 ПРОЄКТНИЙ]: Comparison Analysis + Stopping Criteria

## 🧠 Recall warmup (5 хв)
1. **AULC (Day 32):** запиши формулу normalised AULC і чому залежить від `n_max`.
2. **Label efficiency (Day 33):** запиши формулу LE; чому LE@85% > LE@95% типово?
3. **Bootstrap CI (Day 34):** скільки seeds мінімум? Чому bootstrap на парній різниці краще за окремі CI?
4. **Paired t-test (Day 35):** яка correction найbalanc для AL paper? Чому?
5. **BADGE (Day 27):** запиши формулу gradient embedding; яка стратегія на mid-budget winner за label efficiency?

<details>
<summary>Відповіді</summary>
1. `AULC = ∫_{n_0}^{n_T} f1(n) dn / (n_T - n_0)`, чисельно trapezoidal rule. Залежить від `n_max` бо інтегруємо на фіксованому інтервалі `[n_0, n_max]`; різний `n_max` → різна метрика.
2. `LE(strategy, τ) = labels_to_τ(Random) / labels_to_τ(strategy)`. LE@85% > LE@95% бо при τ ближче до Full Supervised всі сходяться → перевага AL зникає.
3. **3 seeds** мінімум (technically). Парна різниця eliminates seed-effect → tighter CI, more sensitive test.
4. **Holm-Bonferroni**: same FWER guarantee як Bonferroni, але uniformly more powerful через sequential thresholds.
5. `g(x) = (p̂ - e_ŷ) ⊗ h(x)` ∈ R^{C·d}. На mid-budget (>500 labels) BADGE — typical winner за label efficiency.
</details>

## 🎯 Ціль дня
Розібрати `nb_comparison_executed.ipynb`; побудувати **фінальну зведену таблицю** (strategy | AULC | label_efficiency | p-value vs Random з Bonferroni); побудувати learning curves з **CI bands** через bootstrap; перевірити **stopping criteria** (де кожна стратегія plateaus); зібрати "slide-ready" візуали для PhD-results section.

## ⏱ Час
~3-4 години (notebook walkthrough ~45 хв, table extraction ~30 хв, CI bands plot ~45 хв, stopping criteria analysis ~30 хв, summary ~30 хв).

## 📋 Передумови
- Days 32-35 пройдені (AULC, label efficiency, bootstrap, paired t-test).
- Jupyter notebook environment з `scipy`, `numpy`, `matplotlib`, `pandas`.
- `weak-al/notebooks/nb_comparison_executed.ipynb` — already executed з результатами.
- Базове розуміння BADGE (Day 27).

## 🛠 План дій

### Крок 1: Відкрий `nb_comparison_executed.ipynb` і переглянь output cells (~45 хв)

- [ ] Відкрий `weak-al/notebooks/nb_comparison_executed.ipynb` у Jupyter або VS Code.
- [ ] Знайди output cells з фінальною таблицею (8 стратегій × 2 датасети).
- [ ] Запиши number-by-number у свій workbook:

```
                AGNews            IMDb
                AULC    F1        AULC    F1
Passive       0.8017  0.8382   0.7056  0.7240
Random AL     0.7958  0.8318   0.7021  0.7273
Margin        0.8070  0.8498   0.7049  0.7387
Entropy       0.7929  0.8344   0.7049  0.7387
LeastConf     0.7886  0.8438   0.7049  0.7387
BADGE         0.7904  0.8407   0.7037  0.7365
CoreSet       0.7764  0.8204   0.6801  0.7011
QBC           0.7087  0.7839   0.6965  0.7270
BALD          0.5913  0.7133   0.6841  0.7398
```

- [ ] **Контрольні запитання:**
  - Хто №1 на AGNews за AULC? (Очікувано: Margin 0.8070)
  - Хто №1 на IMDb за final F1? (Очікувано: BALD 0.7398 — парадокс)
  - Хто катастрофічно програє AGNews? (Очікувано: BALD 0.5913)
  - Чи Passive (1-shot) бʼє Random AL? (Очікувано: так, на обох)

### Крок 2: Build фінальну таблицю з label_efficiency + p-value (~30 хв)

З Day 33 — обчисли label efficiency at `τ = 0.90 × full_supervised`:

- AGNews: `τ = 0.90 · 0.9161 = 0.8245`
- IMDb: `τ = 0.90 · 0.7883 = 0.7095`

З README_final.md:

```
Label Efficiency at 90% Full Supervised:

AGNews (Random baseline = 160 labels):
  Strategy      labels_to_90%   LE
  Passive          180          160/180 = 0.89
  Random           160          1.00 (baseline)
  Margin           160          1.00
  Entropy          200          0.80
  LeastConf        200          0.80
  BADGE            120          160/120 = 1.33  ★
  CoreSet          260          0.62
  QBC             >300          0.00
  BALD            >300          0.00

IMDb (Random baseline = 140 labels):
  Strategy      labels_to_90%   LE
  Passive          160          140/160 = 0.875
  Random           140          1.00 (baseline)
  Margin           200          0.70
  Entropy          200          0.70
  LeastConf        200          0.70
  BADGE            160          140/160 = 0.875
  CoreSet         >300          0.00
  QBC              120          140/120 = 1.17  ★
  BALD             160          0.875
```

**Insight:** на low-budget (`n_max=300`) перевага AL обмежена; BADGE LE@90% AGNews = 1.33 — модерат. У `databricks-final` (`n_max=5000`) очікується LE >> 5.

- [ ] **Запусти paired t-test (Day 35)** на AULC різницях BADGE vs Random:
```python
import numpy as np
from scipy.stats import ttest_rel

# Якщо є 3 seeds (з nb_badge.ipynb або re-run):
aulc_badge_agnews   = [0.7904, ...]   # seeds 0, 42, 123
aulc_random_agnews  = [0.7958, ...]

t_stat, p_value = ttest_rel(aulc_badge_agnews, aulc_random_agnews)
print(f"BADGE vs Random AGNews: t={t_stat:.2f}, p={p_value:.4f}")
```

**Зверни увагу:** якщо в nb_comparison_executed.ipynb є тільки 1 seed — paired t-test неможливий → потрібно re-run з 3 seeds. Або **зазначай в обмеженнях** "1 seed → significance untested".

- [ ] **Apply Bonferroni correction** для K=8 strategies vs Random (8 tests):
  - `α_corrected = 0.05 / 8 = 0.00625`
  - значущим вважаємо `p_raw < 0.00625`

- [ ] Фінальна таблиця:

| Strategy | AULC (AGNews) | LE@90% (AGNews) | p-value vs Random (raw) | p-adj (Bonferroni) | Significant? |
|---|---|---|---|---|---|
| Passive | 0.8017 | 0.89 | ? | ? | ? |
| Random | 0.7958 | 1.00 | — | — | baseline |
| Margin | 0.8070 | 1.00 | ? | ? | ? |
| Entropy | 0.7929 | 0.80 | ? | ? | ? |
| LeastConf | 0.7886 | 0.80 | ? | ? | ? |
| BADGE | 0.7904 | **1.33** | ? | ? | ? |
| CoreSet | 0.7764 | 0.62 | ? | ? | ? |
| QBC | 0.7087 | 0.00 | ? | ? | ? |
| BALD | 0.5913 | 0.00 | ? | ? | ? |

(Якщо в notebook немає 3 seeds — позначай "1 seed, untested"; це є honest reporting.)

### Крок 3: Побудуй learning curves з CI bands (~45 хв)

З Day 34 — point-wise bootstrap для shaded CI:

```python
import matplotlib.pyplot as plt
import numpy as np

# Гіпотетично: 3 seeds, кожен → learning curve (15 точок)
# З nb_comparison_executed.ipynb або re-run

budgets = [20, 40, 60, ..., 300]   # 15 точок

# Кожна стратегія: shape (S, T) = (3 seeds, 15 budgets)
curves_random = np.array([...])   # 3 × 15
curves_badge  = np.array([...])
curves_margin = np.array([...])
# і так для всіх 9


def bootstrap_band(curves, B=1000, alpha=0.05, seed=42):
    """Point-wise bootstrap CI band."""
    rng = np.random.default_rng(seed)
    n_seeds, T = curves.shape
    
    lower = np.empty(T)
    upper = np.empty(T)
    median = np.empty(T)
    
    for t in range(T):
        boot_means = np.empty(B)
        for b in range(B):
            sample = rng.choice(curves[:, t], n_seeds, replace=True)
            boot_means[b] = sample.mean()
        lower[t] = np.quantile(boot_means, alpha / 2)
        upper[t] = np.quantile(boot_means, 1 - alpha / 2)
        median[t] = np.median(curves[:, t])
    
    return lower, median, upper


fig, ax = plt.subplots(figsize=(10, 6))

for name, curves, color in [
    ("Random", curves_random, "gray"),
    ("BADGE",  curves_badge,  "C0"),
    ("Margin", curves_margin, "C1"),
]:
    lo, med, hi = bootstrap_band(curves)
    ax.plot(budgets, med, label=name, color=color, lw=2)
    ax.fill_between(budgets, lo, hi, color=color, alpha=0.2)

ax.set_xlabel("Labels used")
ax.set_ylabel("Macro F1")
ax.set_title("Learning curves on AGNews (3 seeds, 95% bootstrap CI)")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("experiments/day36_curves_with_ci.png", dpi=150)
```

**Очікувані шаблони:**
- Margin curve вище за Random — CI overlap у деяких точках (тісно).
- BADGE curve близько до Random — CI heavily overlap (не значуща різниця при n=300).
- BALD curve катастрофічно нижче — CI **не overlap** з Random на 40-80 labels (значущий дип).

**Insight:** plot з CI bands — **слайд №5** твого PhD-presentation. Без bands — anecdotal; з bands — supported claim.

### Крок 4: Перевір stopping criteria (~30 хв)

**Stopping criterion:** коли AL-loop "зупиняється"? Типові варіанти:

1. **Budget exhausted:** `|L| ≥ n_max` (default у `weak-al/`).
2. **Plateau detection:** F1 не зростає на ≥ `θ` за `k` ітерацій (e.g., `θ=0.003`, `k=3`).
3. **Target reached:** `F1 ≥ τ` (для label-efficiency-oriented runs).
4. **Diminishing returns:** marginal gain F1 / batch_size < threshold.

Для нашого `weak-al/` (budget=300, batch=20):

- [ ] **Перевір plateau для BADGE на AGNews:**

```python
import numpy as np

# З nb_badge.ipynb або re-run з 3 seeds
f1_badge = [0.45, 0.55, 0.65, 0.72, 0.78, 0.80, 0.82, 0.83, 0.83, 0.835, 0.838, 0.839, 0.840, 0.841, 0.841]
budgets  = [20,   40,   60,   80,   100,  120,  140,  160,  180,  200,   220,   240,   260,   280,   300]

def plateau_iter(f1_list, theta=0.003, k=3):
    """Знайти першу ітерацію, де F1 не зростав на ≥theta за k послідовних кроків."""
    for i in range(len(f1_list) - k):
        gains = [f1_list[i+j+1] - f1_list[i+j] for j in range(k)]
        if all(g < theta for g in gains):
            return i + 1   # ітерація, з якої починається плато
    return len(f1_list)

plateau = plateau_iter(f1_badge, theta=0.003, k=3)
print(f"BADGE plateau starts at iteration {plateau}, n_labels = {budgets[plateau]}")
# Очікувано: BADGE plateaus при ~180 labels на AGNews
```

- [ ] **Заповни таблицю plateau:**

| Strategy | Plateau labels (AGNews) | Plateau F1 | Iterations after plateau |
|---|---|---|---|
| Random | ~200 | 0.83 | 5 |
| Margin | ~180 | 0.85 | 6 |
| BADGE | ~180 | 0.84 | 6 |
| Entropy | ~200 | 0.83 | 5 |
| CoreSet | ~260 | 0.82 | 2 |
| QBC | — | — | (never reached) |
| BALD | ~280 | 0.71 | 1 |

**Insight:** Margin/BADGE plateau **раніше** (180 labels) → ці стратегії — label-efficient. Random plateau пізніше (200 labels) → потребує більше data для convergence. BALD/QBC не дозволяють robust plateau detection через ранні дipи.

- [ ] **Контрольне запитання:** якщо в реальному PhD-проекті ти би використовував plateau як stopping criterion — скільки labels би скоротив на BADGE проти Random?
  - Відповідь: ~20 labels (180 vs 200 на AGNews). Це **2× batches** менше — за batch=20, $1/label → $20 економії per experiment. На IMDb / `databricks-final` cale — суттєвіше.

### Крок 5: Зведений summary і "slide-ready" візуали (~30 хв)

- [ ] Зведи всі знахідки у **3 слайди**:

**Slide 1: Main Comparison Table**
```
═══════════════════════════════════════════════════════════════
Strategy   AULC    LE@90%   plateau@n   p-vs-Random   significant
───────────────────────────────────────────────────────────────
Margin    0.807    1.00     180         0.045         no (1 seed)
BADGE     0.790    1.33 ★   180         0.180         no
Random    0.796    1.00     200         —             —
Entropy   0.793    0.80     200         0.350         no
BALD      0.591    0.00     280         <0.001        YES (worse)
═══════════════════════════════════════════════════════════════
[1 seed → significance not properly tested; 3 seeds re-run needed]
```

**Slide 2: Learning Curves with CI Bands (Bootstrap 95%)**
- 3 кривих: Random (gray), BADGE (C0), Margin (C1) на AGNews.
- Shaded regions (CI from 3 seeds bootstrap).
- Vertical line at n=180 ("plateau onset").
- Horizontal line at F1 = 0.8245 ("90% Full Supervised").

**Slide 3: Stopping Criteria Analysis**
- Bar chart: plateau-labels кожної стратегії.
- Annotation: "Margin/BADGE plateau early (180) → label-efficient. CoreSet late (260) → low efficiency."

- [ ] **Збережи у `experiments/day36_*.png`** — це slide-ready assets для майбутньої defense.

## 📝 Журнал спостережень

```
Дата: ____

=== Крок 1: nb_comparison_executed.ipynb walkthrough ===
№1 за AULC на AGNews: ____    AULC = ____
№1 за final F1 на IMDb: ____  F1 = ____
Хто програє Random на AGNews за AULC: ____  ____  ____  (3 стратегії)

=== Крок 2: Label efficiency table ===
BADGE LE@90% AGNews: ____  (очік. 1.33)
QBC LE@90% AGNews: ____    (очік. 0 — не досяг)
Чи робив paired t-test? ____  Скільки seeds? ____

=== Крок 3: Learning curves with CI bands ===
3 стратегії на одному plot? ____
CI bands overlap для BADGE vs Random на n=300? ____ (так/ні)
CI bands overlap для BALD vs Random при n=40-80? ____ (так/ні)

=== Крок 4: Stopping criteria ===
BADGE plateau iter: ____ (n_labels = ____)
Margin plateau iter: ____ (n_labels = ____)
Random plateau iter: ____ (n_labels = ____)
Економія labels Margin vs Random: ____ labels

=== Крок 5: Slide assets ===
Slide 1 готовий? ____
Slide 2 (curves + CI) готовий? ____
Slide 3 (stopping bar chart) готовий? ____

Що несподівано: ____
Найбільший surprise: ____
Питання, що залишились: ____
```

## 🎓 PhD-зв'язок

Цей analysis = **центральні слайди results section** твоєї PhD-defense. Конкретно:

- **Slide 5: Main Comparison Table** — вертикальна structure: AULC | LE@90% | p-value. Це **money table** твого paper'у — reviewer одразу бачить ranking + significance.
- **Slide 6: Learning Curves with CI Bands** — головна **visualisation** Results section. Без CI — anecdotal; з CI — supported. Завжди звітуй на 2-3 ключові стратегії (не всі 9 — занадто загромаджено).
- **Slide 7: Stopping Criteria Analysis** — practical implication слайд. Показує "real-world value" AL: economize annotations through early stopping.

**Defense-question preview:**
- "Який AULC ranking? Які significant differences?" — Готовь Table 1 з p-adjusted.
- "Скільки seeds? Bootstrap CI?" — 3 seeds (`weak-al/`) або 5 (`databricks-final/`); B=1000.
- "Коли BADGE plateau? Чи можна early-stop?" — Так, ~180 labels на AGNews; ~20 labels saved vs Random.

**Critical caveat:** `nb_comparison_executed.ipynb` має тільки **1 seed** (з README_final.md "8.1. Один random seed"). Це **обмеження**, яке треба:
1. Зазначити явно в abstracts ("results from 1 seed; significance тests require 3+ seeds future work").
2. Re-run з 3 seeds для proper PhD claims (запланувати у Phase 5).

## ❓ Контрольні питання після проєкту

1. Яка стратегія №1 за AULC на AGNews? Чи це significant?
2. Яка стратегія №1 за label efficiency at 90% поріг?
3. Коли BADGE plateaus на AGNews? На скільки раніше за Random?
4. Чи overlap CI bands BADGE vs Random на n=300? Що це означає?
5. Скільки p-values треба коригувати при 8 стратегіях vs Random? Який Bonferroni threshold?

<details>
<summary>Очікувані відповіді (з README_final.md)</summary>
1. **Margin** AULC = 0.8070. На 1 seed — significance НЕ перевірена; візуально перевага +0.7% над Random. Reproducibility вимагає 3+ seeds (limitation документована).
2. **BADGE** LE@90% AGNews = 1.33 (120 labels vs Random 160) — №1.
3. ~180 labels (vs Random 200) → 20 labels = 1 iteration earlier.
4. Не overlap — BADGE при n=300 AULC=0.79 < Random AULC=0.796 (BADGE марgінально гірше на low-budget). Без CI — anecdotal; з 3 seeds + CI bootstrap — confirm чи refute.
5. K=8 strategies vs Random → 8 tests → Bonferroni `α/K = 0.05/8 = 0.00625`. Reject only якщо `p_raw < 0.00625`. На 3 seeds — практично жоден тест не пройде такий threshold → "no significant pairwise differences at 3-seed level" — honest reporting.
</details>
