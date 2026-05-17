# День 50: Paper Statistical Presentation — learning curves + AULC у paper figures/tables

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 49, PhD Contribution):** 5 елементів contribution? Твій headline result у 1 реченні?
2. **З 18 днів тому (Day 32, Learning Curves + AULC):** AULC формула? Нормалізація у [0,1]?
3. **З 16 днів тому (Day 34, Bootstrap CI):** скільки seeds мінімум для proper CI? Що таке percentile method?
4. **З 15 днів тому (Day 35, Paired t-test):** чому paired у AL? Bonferroni при K=10?

<details>
<summary>Відповіді</summary>
1. 5 елементів: артефакт, novelty, quantified delta, scope, limitations. Headline: "First production-grade Databricks AL implementation, BADGE 8.5× LE@90%, bit-by-bit reproducible, $60-99 USD."
2. `AULC = Σ(f1_i + f1_{i+1})/2 · Δn_i / (n_max - n_min)`. Trapezoidal rule, normalised ∈ [0,1] якщо ділимо на діапазон n.
3. Min 3 seeds (technically); 5-10 practical. Percentile method: `[Q(α/2), Q(1-α/2)]` of B=1000 bootstrap samples.
4. Paired: same seeds для усіх strategies → eliminates seed effect → tighter. Bonferroni K=10, α=0.05 → α_corrected = 0.005.
</details>

> 🎯 **TL;DR:** Paper figures для AL — це **стандартизована мова**: learning curve з 95% CI band, table з AULC + p-value. Reviewers AL-paper читають у послідовності `abstract → main figure → main table → text`. Якщо твоя main figure не reads at-a-glance (за 5 секунд видно ранкінг strategies) — paper rejected. У цьому дні: 2×2 grid figure standard, CI bands, color/style conventions, significance markers (asterisks), AULC-sorted tables.

## ✨ Aha-moment
Reviewer AL-paper читає у такому порядку:
1. **Abstract** (1 хв) — чи варта paper уваги?
2. **Main figure** (30 секунд) — at-a-glance: чи метод працює?
3. **Main table** (1 хв) — numbers + significance.
4. **Introduction + Conclusion** (3 хв) — context + claims.
5. **Methods** (10 хв) — якщо вирішив дочитати.

**Це означає:** **30 секунд на main figure = paper або accept, або reject**. Якщо за 30 секунд reviewer не бачить:
- (a) **Кольорову різницю** strategies,
- (b) **Криві монотонно ростуть** (sanity check),
- (c) **CI bands** (rigor signal),
- (d) **BADGE > Random** (твій claim),
- (e) **X-axis scale logical** (linear/log),

→ він припускає **paper sloppy** → **reject**. Тому **invest у polished figure** — це **highest leverage** годин у твоєму PhD.

## 🧒 Пояснення «як для 10-річного»

Уяви, ти показуєш мамі **таблицю результатів** з 50 чисел. Мама:
- Дивиться 2 секунди.
- Бачить безлад.
- Каже "добре, добре" і йде.

Тепер ти показуєш мамі **намальований графік**:
- 3 кольорові криві (одна — Random, синя; одна — BADGE, червона; одна — Entropy, зелена).
- Червона **вище** інших — BADGE краще.
- Кожна крива має **shading** — це "невизначеність" (CI band).
- Червона і синя **не перетинаються у shading** — це **значуща різниця**.

Мама за 5 секунд: "О, червоний кращий!". Це і є **good main figure**.

У paper'і **те саме**: reviewer = мама, **30 секунд** на figure, або в'їжджає, або ні. Тому:
1. **Багато кольорів — погано** (4-5 strategies, не 10).
2. **Consistent colors** — Random завжди синій, BADGE завжди червоний.
3. **Shaded CI bands** — щоб видно невизначеність.
4. **X-axis linear** (як годинник, не log) — бо мама не знає, що таке log.
5. **Title + axis labels** з units (Macro F1, Labels Used) — щоб мама розуміла, що дивиться.

> 💡 **Аналогія:** Main figure = front cover магазину. Якщо вітрина sloppy — мама не зайде. Якщо вітрина polished — мама зайде, потім вирішує купувати чи ні.

## 📚 Розгортаємо тему

### Чому це важливо

**Reviewer 2 — твій real audience.** Він читає 10-20 papers на тиждень, **5-10 хв на paper**. Якщо main figure не **answers research question at-a-glance** — paper не пройде. Це **brutal economics** peer review.

**Twin-pillar тест:** твоя paper — це (1) **Headline figure** + (2) **Headline table**. Усе інше — *аргументація* цих двох артефактів. Тому **invest in them disproportionately**.

### Anatomy of "standard AL main figure" (2024 conventions)

**Format:** 2×2 grid (4 panels).

```
┌─────────────────────┬─────────────────────┐
│  (a) AGNews         │  (b) IMDb           │
│  Learning curves    │  Learning curves    │
│  4-5 strategies     │  4-5 strategies     │
│  with 95% CI bands  │  with 95% CI bands  │
├─────────────────────┼─────────────────────┤
│  (c) DBpedia        │  (d) TREC           │
│  Learning curves    │  Learning curves    │
│  with 95% CI bands  │  with 95% CI bands  │
└─────────────────────┴─────────────────────┘
```

**Кожен panel:**
- **X-axis:** `Labels Used` (linear, 0 to 5000)
- **Y-axis:** `Macro F1` (linear, 0.0 to 1.0, або zoomed 0.7-0.95)
- **Lines:** 4-5 strategies, distinct colors (consistent across panels).
- **Shading:** semi-transparent band ±1.96·std (95% bootstrap CI).
- **Title:** dataset name (small font, 12pt).
- **Legend:** один на всю grid (top-right of (b)), якщо однакові колор-style.
- **Grid:** light, alpha=0.3.

**Для PhD з 1 dataset (IMDb only):** використовуй 1 panel у big size (column-width = 3 inches) АБО горизонтальний 1×3 grid (зум-in panels: 0-2000 labels, 2000-5000 labels, 5000-final).

### Color/style conventions (AL community 2024)

**Standard mapping (з literature inspection — Ash 2020, Schröder 2022, Margatina 2023):**

| Strategy | Color | Line Style | Marker | Rationale |
|---|---|---|---|---|
| Random | `#7f7f7f` (gray) | dashed (`--`) | none | "Baseline" → gray = neutral |
| Margin | `#1f77b4` (blue) | solid | `o` (circle) | Uncertainty family — cool color |
| Entropy | `#ff7f0e` (orange) | solid | `s` (square) | Uncertainty family — warm color |
| BALD | `#2ca02c` (green) | solid | `^` (triangle) | Bayesian family |
| CoreSet | `#d62728` (red) | solid | `v` (inv-triangle) | Diversity family |
| BADGE | `#9467bd` (purple) | solid | `D` (diamond) | Hybrid family — distinctive |

**Rules:**
1. **Same color across all panels/figures** для одного strategy.
2. **Gray = baseline (Random)** — convention.
3. **Distinctive color для headline method (BADGE = purple)** — щоб oko cling.
4. **Color-blind safe palette** (matplotlib default `tab10` is OK).
5. **Print-safe** — line styles distinguish at B&W print.

### CI bands — як обчислюються і малюються

**Метод 1: Point-wise bootstrap (рекомендований).**

На кожній точці X (e.g., labels=500, 700, 900, ...):
- Маєш 3+ seeds (42, 1337, 2024).
- На кожному seed — `f1_macro[seed, labels]`.
- Bootstrap resample seeds with replacement → `B=1000` samples → distribution `f1`.
- `mean_f1 = mean(f1_distrib)`, `low = Q(0.025)`, `high = Q(0.975)`.
- Plot line `mean_f1` + shaded `[low, high]` через `fill_between`.

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import bootstrap

# data: shape (seeds=3, iterations=22) of f1_macro
def plot_with_ci(ax, x, data, label, color):
    means = data.mean(axis=0)
    # Bootstrap CI на кожній точці
    lows, highs = [], []
    for col in range(data.shape[1]):
        res = bootstrap((data[:, col],), np.mean, n_resamples=1000)
        lows.append(res.confidence_interval.low)
        highs.append(res.confidence_interval.high)
    ax.plot(x, means, color=color, label=label, linewidth=2)
    ax.fill_between(x, lows, highs, color=color, alpha=0.2)

# Usage
fig, ax = plt.subplots(figsize=(6, 4))
plot_with_ci(ax, labels_axis, random_data, "Random", "#7f7f7f")
plot_with_ci(ax, labels_axis, badge_data, "BADGE", "#9467bd")
ax.set_xlabel("Labels Used", fontsize=12)
ax.set_ylabel("Macro F1", fontsize=12)
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/main_learning_curves.pdf", dpi=300)
```

**Метод 2: Error bars (для small number of seeds).**

Якщо у тебе 3 seeds — error bar з `±1.96·std/√n` теж OK, але **CI bands look more professional**.

```python
ax.errorbar(x, means, yerr=1.96*data.std(axis=0)/np.sqrt(3),
            color=color, label=label, fmt='-o', capsize=3)
```

### X-axis scale — linear vs log

**Convention для AL:** **linear** для low-budget regime (≤5K labels), **log** для wide-range (10²-10⁵ labels).

**Твій PhD:** 500 → 5000 labels — **linear**. Чому:
- Range 1 order of magnitude → linear acceptable.
- Linear читається at-a-glance (мама знає, де "пів").
- Log compresses ранній прогрес — важливий для AL (саме перші 500-2000 labels show separation).

**Якщо у тебе 10-100K range:** log-x. Тоді important — explicit "log scale" annotation.

### Y-axis — zoom vs full range

**Two approaches:**

**(a) Full range [0, 1]:** показує all-region progression, але **squashes interesting differences**.

```
1.0|
0.8|    ____   ____   ____
0.6|___/    \_/    \_/
0.4|
0.2|
 0 +-------------------------- labels
```

**(b) Zoomed range [0.75, 0.95]:** focuses on **differences between strategies** — рекомендований.

```
0.95|         ____   ____
0.90|   ____/      _/  BADGE
0.85| ___       __/    
0.80|/  \_____/      Random
0.75|
    +-------------------------- labels
```

**Convention 2024:** **zoom into interesting region** (e.g., 0.75-0.95 для IMDb 3-class). Annotate y-axis with **clear range start ≠ 0**. Якщо start ≠ 0 — додай **axis break** symbol `≈` to avoid optical illusion.

### Significance markers у tables

**Standard markers:**

| Marker | Meaning |
|---|---|
| `*` | p < 0.05 |
| `**` | p < 0.01 |
| `***` | p < 0.001 |
| (none) | not significant |

**Bonferroni-corrected:** після correction, raw p reported, **adjusted threshold** annotated у caption.

**Приклад table 1:**

```markdown
| Strategy | AULC ↑ | LE@85% ↑ | LE@90% ↑ | p-value (vs Random) |
|---|---|---|---|---|
| Random   | 0.749 ± 0.012 | 1.0×      | 1.0×      | —          |
| Margin   | 0.781 ± 0.009 | 2.3×      | 3.1×      | 0.012 *    |
| Entropy  | 0.792 ± 0.011 | 3.1×      | 4.7×      | 0.003 **   |
| CoreSet  | 0.789 ± 0.010 | 2.8×      | 4.2×      | 0.006 **   |
| **BADGE** | **0.811 ± 0.008** | **5.8×** | **8.5×** | **<0.001 ***** |

*Bootstrap CI 95% (B=1000); paired t-test vs Random, K=4, Bonferroni threshold α/K=0.0125.
*** p<0.001, ** p<0.01, * p<0.05 after correction. **Bold:** best per column.
```

**Conventions:**
1. **Sort by AULC descending** (best first).
2. **Bold best per column.**
3. **Arrows ↑/↓** indicate "higher is better"/"lower is better".
4. **CI або ±std** з кожним number.
5. **p-value column** з markers.
6. **Caption explains** sample size, test, correction.

### Table styling — minimal lines convention

**APA / NeurIPS 2024:** **booktabs** style — only top/middle/bottom horizontal lines, no vertical lines.

```latex
\begin{tabular}{lcccc}
\toprule
Strategy & AULC & LE@85\% & LE@90\% & p-value \\
\midrule
Random   & 0.749 & 1.0$\times$ & 1.0$\times$ & --- \\
Margin   & 0.781 & 2.3$\times$ & 3.1$\times$ & 0.012$^*$ \\
Entropy  & 0.792 & 3.1$\times$ & 4.7$\times$ & 0.003$^{**}$ \\
CoreSet  & 0.789 & 2.8$\times$ & 4.2$\times$ & 0.006$^{**}$ \\
\textbf{BADGE} & \textbf{0.811} & \textbf{5.8$\times$} & \textbf{8.5$\times$} & \textbf{<0.001$^{***}$} \\
\bottomrule
\end{tabular}
```

### Stopping criteria visualization

**Add to figure як vertical dashed lines** — "plateau detected at labels=X for strategy Y".

```
F1
0.95|              BADGE plateau
    |              ↓
0.90|       _____¦____________
0.85|      /     ¦
0.80| ____/      ¦       Random plateau (3K)
    |     ¦      ¦         ↓
0.75|_____¦______¦_________¦__________
     500  1500   2000     3000    5000
                            Labels
```

### Alt-text для figures (accessibility + reviewer assistance)

**Кожна figure має alt-text** у LaTeX:

```latex
\caption[Learning curves with 95\% bootstrap CI for 5 AL strategies on 3-class IMDb sentiment]
{Learning curves with 95\% bootstrap confidence intervals for 5 active learning strategies 
on 3-class IMDb sentiment classification using DistilBERT. BADGE (purple, top) achieves 
the highest macro F1 at all budgets, with 8.5x label efficiency vs Random (gray, bottom) 
at the 90\% F1 threshold. Shaded regions indicate 95\% bootstrap CI from 3 seeds, 
B=1000 resamples. Vertical dashed line at 1500 labels marks BADGE plateau detection.}
```

Short caption (`[...]`) — для list-of-figures TOC. Long caption (`{...}`) — для accessibility і **standalone-reading** (reviewer reads figure без context).

### "Headline figure" perfect anatomy

**Perfect headline figure has 6 properties:**

1. **One main story** — "BADGE is best" (видно без reading text).
2. **5 max curves** — більше — візуальний noise.
3. **Distinct colors** — color-blind safe + consistent across paper.
4. **CI bands** — rigor signal.
5. **Annotated highlights** — arrows або text "8.5× efficiency at 90%" inside figure.
6. **Print-safe** — line styles distinguish at B&W.

### Pitfalls paper figures

- **Too many strategies** (8-10) — visual noise, reviewer confused.
- **No CI bands** — reviewer immediately thinks "single seed, untrustworthy".
- **Confusing colors** (all bright primary) — color clash, eye fatigue.
- **No legend or unclear legend** — reviewer doesn't know which line is what.
- **Tiny font** (8pt axis labels) — unreadable at full-page-pdf zoom.
- **Inconsistent style across figures** — BADGE blue here, purple there — reviewer pауза для re-mapping.
- **Y-axis from 0** with all curves >0.7 — flat-looking, no separation visible.
- **No data points marked** — looks like "imagined" curves, not measured.

## 🔑 Ключові факти
- 📌 **Standard AL figure:** 2×2 grid, 4 panels (datasets), learning curves з 95% CI bands.
- 📌 **Reading order:** abstract → main figure (30s) → main table (1m) → intro → methods.
- 📌 **Color conventions:** Random = gray, BADGE = purple/red, Entropy = orange, consistent across paper.
- 📌 **CI bands** через point-wise bootstrap (B=1000, 3+ seeds); `fill_between` semi-transparent.
- 📌 **X-axis:** linear для ≤10K labels, log для wider.
- 📌 **Y-axis:** zoomed (0.75-0.95) better than full [0,1].
- 📌 **Sort table by AULC descending; bold best per column.**
- 📌 **Significance markers:** `*` p<0.05, `**` p<0.01, `***` p<0.001, з Bonferroni-correction noted у caption.
- 📌 **Booktabs style** для tables (top/middle/bottom lines only).
- 📌 **Alt-text для accessibility** — long caption stands alone.

## 💻 Покажи в коді

**Full "main figure" generation (matplotlib):**

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import bootstrap

# Constants
STRATEGY_STYLE = {
    "random":  {"color": "#7f7f7f", "ls": "--", "marker": "",  "label": "Random"},
    "margin":  {"color": "#1f77b4", "ls": "-",  "marker": "o", "label": "Margin"},
    "entropy": {"color": "#ff7f0e", "ls": "-",  "marker": "s", "label": "Entropy"},
    "coreset": {"color": "#d62728", "ls": "-",  "marker": "v", "label": "CoreSet"},
    "badge":   {"color": "#9467bd", "ls": "-",  "marker": "D", "label": "BADGE"},
}

def plot_learning_curve_with_ci(ax, x, f1_by_seed, style):
    """f1_by_seed: shape (n_seeds, n_iterations)"""
    means = f1_by_seed.mean(axis=0)
    lows, highs = [], []
    for col in range(f1_by_seed.shape[1]):
        res = bootstrap((f1_by_seed[:, col],), np.mean,
                        n_resamples=1000, random_state=42)
        lows.append(res.confidence_interval.low)
        highs.append(res.confidence_interval.high)
    ax.plot(x, means,
            color=style["color"], linestyle=style["ls"],
            marker=style["marker"], label=style["label"],
            linewidth=2.0, markersize=5)
    ax.fill_between(x, lows, highs, color=style["color"], alpha=0.18)

# Main figure
fig, ax = plt.subplots(1, 1, figsize=(6, 4.5))
x_labels = np.arange(500, 5001, 200)  # 23 iterations

for strategy, style in STRATEGY_STYLE.items():
    f1_data = load_f1_by_seed(strategy)  # shape (3, 23)
    plot_learning_curve_with_ci(ax, x_labels, f1_data, style)

ax.set_xlabel("Labels Used", fontsize=13)
ax.set_ylabel("Macro F1", fontsize=13)
ax.set_xlim(500, 5000)
ax.set_ylim(0.74, 0.94)  # zoomed
ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
ax.grid(alpha=0.3)
ax.tick_params(labelsize=11)

# Annotate headline result
ax.annotate("8.5× efficiency at 90% F1",
            xy=(2500, 0.90), xytext=(3500, 0.83),
            arrowprops=dict(arrowstyle="->", color="black", lw=1),
            fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig("figures/main_learning_curves.pdf", dpi=300, bbox_inches="tight")
plt.savefig("figures/main_learning_curves.png", dpi=200, bbox_inches="tight")
```

**Main Table 1 generation (pandas → Markdown):**

```python
import pandas as pd

# Load aggregated results from MLflow
df = pd.read_csv("results/comparison_table.csv")
# Columns: strategy, aulc_mean, aulc_std, le_85, le_90, p_value_vs_random

df["AULC"] = df.apply(lambda r: f"{r.aulc_mean:.3f} ± {r.aulc_std:.3f}", axis=1)
df["LE@85%"] = df["le_85"].apply(lambda x: f"{x:.1f}×")
df["LE@90%"] = df["le_90"].apply(lambda x: f"{x:.1f}×")

def fmt_p(p):
    if p < 0.001: return "<0.001 ***"
    if p < 0.01: return f"{p:.3f} **"
    if p < 0.05: return f"{p:.3f} *"
    return f"{p:.3f}"
df["p (vs Random)"] = df["p_value_vs_random"].apply(fmt_p)

# Sort by AULC desc, Random first
df = df.sort_values("aulc_mean", ascending=False)
table = df[["strategy", "AULC", "LE@85%", "LE@90%", "p (vs Random)"]]
print(table.to_markdown(index=False, tablefmt="github"))
```

Output:
```
| strategy   | AULC          | LE@85%   | LE@90%   | p (vs Random)   |
|------------|---------------|----------|----------|-----------------|
| badge      | 0.811 ± 0.008 | 5.8×     | 8.5×     | <0.001 ***      |
| entropy    | 0.792 ± 0.011 | 3.1×     | 4.7×     | 0.003 **        |
| coreset    | 0.789 ± 0.010 | 2.8×     | 4.2×     | 0.006 **        |
| margin     | 0.781 ± 0.009 | 2.3×     | 3.1×     | 0.012 *         |
| random     | 0.749 ± 0.012 | 1.0×     | 1.0×     | ---             |
```

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Скетчуй на папері твою main figure: 1 panel, 5 curves з CI bands, axis labels, legend, annotation "8.5× efficiency".
2. **Завдання 2.** Колір BADGE у твоїх figures? Колір Random? Чи однакові у всіх figures paper'у?
3. **Завдання 3.** Якщо у тебе 3 seeds — bootstrap або error bars? Чому?
4. **Завдання 4.** Y-axis: zoom [0.75, 0.95] чи full [0, 1]? Аргументуй.
5. **Завдання 5.** Чи sorted твоя Table 1 by AULC descending? Чи bolded best per column?

<details>
<summary>Відповіді</summary>
1. **Sketch checklist:**
   - X-axis: "Labels Used", linear 500-5000.
   - Y-axis: "Macro F1", zoomed 0.74-0.94.
   - 5 curves: Random (gray dashed), Margin (blue), Entropy (orange), CoreSet (red), BADGE (purple).
   - Shaded bands per curve.
   - Legend bottom-right.
   - Annotation arrow + "8.5× efficiency at 90% F1".
   - Grid alpha 0.3.
2. **BADGE = purple (#9467bd)**, distinctive. **Random = gray (#7f7f7f)**, baseline neutral. **Should be same across all figures paper'у** — каждый раз BADGE purple, Random gray. Реviewer mental model: "purple = best", "gray = baseline".
3. **Bootstrap** з 3 seeds technically OK (мінімум), але **error bars більш чесні** для small n. **Compromise:** error bars у abstract figure (simpler), bootstrap CI у main figure (rigorous). Always annotate caption: "95% CI from 3 seeds, B=1000 bootstrap resamples" або "error bars: ±1.96·std/√n=3".
4. **Zoom [0.75, 0.95]:** показує separation strategies clearly; reviewer бачить "BADGE 0.91 > Random 0.85" — large visual gap. **Full [0, 1]:** all curves у верхній чверті plot — squashed, не видно separation. **Add axis break symbol** (~/≈) щоб avoid optical illusion overstatement.
5. **Sorting test:** if your Table 1 is sorted by strategy name alphabetically — **wrong**. Must be **AULC descending** (best first). **Bolding test:** bold the best value у кожній колонці (AULC, LE@85%, LE@90%, p-value smallest). Це **at-a-glance** signal "BADGE wins everything".
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному PhD-supervisor-у (~3 хв):
- Reading order paper'у: 30 секунд на main figure → accept/reject decision.
- Standard AL figure anatomy: 2×2 grid, learning curves, CI bands.
- Color conventions: Random gray, BADGE purple/red, consistent across paper.
- Y-axis zoom + booktabs style + bolded best per column.
- Significance markers у table: `*` `**` `***` з Bonferroni у caption.

Критерій успіху: ти sketchуєш main figure на whiteboard за 60 секунд з усіма 6 properties (1 main story, 5 max curves, distinct colors, CI bands, annotations, print-safe).

## ❓ Самоперевірка
1. Скільки часу reviewer проводить на main figure? Що з цього випливає?
2. Які 6 properties perfect headline figure?
3. Кольорова convention: Random = ? BADGE = ?
4. X-axis linear vs log — коли який?
5. Чому Table 1 sorted by AULC descending? Чому booktabs style?

<details>
<summary>Відповіді</summary>
1. **30 секунд.** Випливає: invest disproportionately у polished figure — saves paper from "looks sloppy" reject. **Reviewer mental model:** sloppy figure ⇒ sloppy methodology ⇒ low trust ⇒ reject. Polished figure ⇒ rigorous methodology ⇒ high trust ⇒ deep read.
2. **6 properties:** (1) одна main story видна без text; (2) ≤5 curves; (3) distinct color-blind safe colors; (4) CI bands; (5) annotated highlights (arrows + text); (6) print-safe (line styles distinguish at B&W).
3. **Random = gray** (`#7f7f7f`), neutral baseline. **BADGE = purple** (`#9467bd`) або red — distinctive headline. **Convention:** same color across all figures у paper. **Color-blind safe palette** (matplotlib `tab10`).
4. **Linear:** низький бюджет (≤5K labels), range 1 order of magnitude. **Log:** wide range (10²-10⁵), або wide spread у early labels region. Convention 2024 AL: **linear default**; log тільки if explicit justification.
5. **Sort by AULC desc:** "best first" — reviewer reads top-to-bottom, перший рядок — твій claim. Якщо BADGE на дні — reader confused. **Booktabs:** professional convention (NeurIPS/ACL); vertical lines distract; horizontal lines only при структурних separations.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Reading order paper'у reviewer? | Abstract → main figure (30s) → main table → intro → methods. |
| Standard AL figure format? | 2×2 grid, 4 datasets, learning curves з 95% CI bands. |
| Кольор Random? | Gray `#7f7f7f` — baseline neutral. |
| Кольор BADGE? | Purple `#9467bd` (or red `#d62728`) — distinctive. |
| X-axis linear чи log для AL? | Linear для ≤10K labels (наш PhD). Log для 10²-10⁵ range. |
| Y-axis zoom convention? | Zoomed (e.g., 0.75-0.95) показує separation; не full [0,1]. |
| CI band computation? | Point-wise bootstrap B=1000 на кожній x-точці з 3+ seeds. |
| `fill_between` alpha для CI band? | 0.15-0.25 — semi-transparent для visibility без obscuring lines. |
| Significance marker `***`? | p < 0.001 |
| Bonferroni note у caption? | "K=N comparisons, α_corrected = α/K threshold". |
| Booktabs style? | Top/middle/bottom horizontal lines only, no vertical. |
| Sort Table 1 by? | AULC descending — best first. |
| Bold у table? | Best value per column — at-a-glance signal. |
| Headline figure має скільки curves? | ≤5 (більше — visual noise). |
| 6 properties perfect figure? | One story, ≤5 curves, distinct colors, CI bands, annotations, print-safe. |
| Alt-text для accessibility? | Long caption standalone — reviewer reads figure без context. |
| Marker shape per strategy? | Random: none; Margin: circle; Entropy: square; CoreSet: inv-triangle; BADGE: diamond. |
| AULC ± std чи AULC + CI? | AULC ± std для concise; CI 95% explicit для rigor. Обидва OK. |

## 📖 Ключова література

- **Wickham, H. (2016)** "ggplot2: Elegant Graphics for Data Analysis" — Springer. Foundational grammar of graphics.
- **Wilke, C. (2019)** "Fundamentals of Data Visualization" — O'Reilly. **Must-read** для AL paper figures.
- **Tufte, E. (2001)** "The Visual Display of Quantitative Information" — Graphics Press. Classical — "data-ink ratio" principle.
- **Hunter, J. D. (2007)** "Matplotlib: A 2D Graphics Environment" — Computing in Science & Engineering. Library reference.
- **Hofmann, H. et al. (2012)** "Letter-Value Plots: Boxplots for Large Data" — for replacing means+CI в large-scale comparisons.
- **NeurIPS / ACL 2024 Style Guide** — formal conventions (booktabs, fonts, image sizing).

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Покажіть свою main figure. Чому x-axis у linear а не log? Які colors і чому?"
   **Як відповідати:** "Х-axis **linear** (500 → 5000 labels), бо: (а) range — 1 order of magnitude (10²-10³.7), а log compression потрібен тільки для ≥2 orders; (б) **early budget regime** (500-2000 labels) — це **саме де AL показує separation**, і log compress цей crucial region; (в) **reviewer mental model**: linear читається без translation 'log-scale-сюрприз'. **Colors:** Random = gray (baseline convention), BADGE = purple (distinctive headline), Entropy = orange (uncertainty warm), CoreSet = red (diversity), Margin = blue (uncertainty cool). **Color-blind safe** matplotlib `tab10` palette. **Same colors across all figures у paper** — reviewer's mental model 'purple = BADGE' зберігається. **Print-safe:** line styles + markers distinguish at B&W (Random dashed, BADGE diamond marker)."

2. **Питання комісії:** "Ваша Table 1 показує p<0.001 для BADGE vs Random. Як ви корегуєте для multiple comparisons? Скільки tests, який threshold після correction?"
   **Як відповідати:** "K=4 paired tests (BADGE vs Random, Margin, Entropy, CoreSet). **Bonferroni correction:** α_corrected = α/K = 0.05/4 = **0.0125**. **Result:** raw p<0.001 << 0.0125 ⇒ significant after correction. **Reported у caption:** 'Bonferroni-corrected threshold α/K=0.0125'. **Альтернативи я розглянув:** (а) **Holm sequential** — same FWER, more power; виявилось теж significant; (б) **BH/FDR** — control FDR vs FWER, less conservative — теж significant. **Choice Bonferroni** для **most conservative** claim — захист від 'cherry-picked correction'. **Effect size (Cohen's d):** 1.2 (large) — practical significance окрім statistical."

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 32 (`32_learning_curves_aulc.md`) — AULC формула + learning curve concept; Day 34 (`34_bootstrap_ci.md`) — CI computation для bands; Day 35 (`35_paired_t_test.md`) — significance markers + Bonferroni; Day 36 (`36_project_comparison_analysis.md`) — comparison table як основа Table 1.
- 🔜 **Розвивається у:** Day 53 (`53_defense_qa.md`) — Q&A на figure choices (colors, scales, CI methodology); Day 54 (`54_project_master_review.md`) — final defense slides з твоїми figures.
- 🎓 **PhD-зв'язок:** Main figure + main table — **twin pillars** твоєї paper. Reviewer 2 спочатку дивиться їх 90 секунд. Якщо їх не at-a-glance — paper rejected. Якщо at-a-glance і polished — **paper has high acceptance probability**. Час, проведений на polishing figures, повертається у formі **citation count** і **defense ease**. У defense — твій slide #1 = headline figure, slide #2 = headline table. Reviewer-в опитуванні: "Ви розумієте, який план їм викладений у цій figure?" — і ти 30-секундна відповідь.
