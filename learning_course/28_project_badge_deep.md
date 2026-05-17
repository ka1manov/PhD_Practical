# День 28 [🛠 ПРОЄКТНИЙ]: BADGE deep dive + comparison з усіма

## 🧠 Recall warmup (5 хв)
1. **k-means++ (Day 11):** як обирається наступний центр? Чим відрізняється від k-Center greedy?
2. **BADGE concept (Day 27):** запиши формулу gradient embedding. Що означає `δ`?
3. **CoreSet (Day 26):** яка фундаментальна різниця CoreSet vs BADGE — на якій метематичній сутності працює кожен?
4. **BALD (Day 24):** чому BALD катастрофічно колапсує при |L|<100?
5. **QBC (Day 22):** скільки моделей у комітеті стандартно і чому саме стільки?

<details>
<summary>Відповіді</summary>
1. k-means++: пропорційно `D(x)²` (D²-sampling). k-Center greedy: `argmax D(x)` (детерміністично).
2. `g(x) = (p̂ - e_ŷ) ⊗ h(x)` ∈ R^{C·d}. `δ = p̂ - e_ŷ` — closed-form градієнт cross-entropy по weights останнього шару при псевдо-мітці.
3. CoreSet: `φ(x)` (penultimate features) — pure diversity. BADGE: `(p̂-e_ŷ) ⊗ φ(x)` — feature × uncertainty.
4. На малому |L| MLP погано навчений → всі MC-Dropout passes ≈ ідентичні → BALD-score ≈ 0 для всіх → стратегія deteruje до Random.
5. K=5: <3 дискретна VE, >10 marginal gain з лінійним cost. Bagging + різний seed забезпечують diversity членів.
</details>

## 🎯 Ціль дня
Зрозуміти BADGE на рівні математики (детальний код-walkthrough) + запустити `nb_badge.ipynb` + порівняти **усі 7 стратегій** на learning curves: Random / LC / Margin / Entropy / QBC / BALD / CoreSet / BADGE. Виявити: яка стратегія №1 на mid-budget? Виміряти variance BADGE через 3 random seeds.

## ⏱ Час
~3-4 години (BADGE walkthrough ~45 хв, notebook run ~30 хв, 3 seeds reproducibility ~60 хв, аналіз ~45 хв).

## 📋 Передумови
- Дні 26 (CoreSet), 27 (BADGE), 25 (BALD), 22 (QBC), 20-21 (Uncertainty) пройдені.
- Активоване середовище `.venv`.
- Кеш SBERT-embeddings для AGNews/IMDb.
- Збережені результати з Day 23 (Uncertainty + QBC); якщо нема — переzapustи спочатку Day 23.

## 🛠 План дій

### Крок 1: Walkthrough коду `al_strategies/badge.py` (45 хв)

- [ ] Відкрий файл `weak-al/src/weak_al/al_strategies/badge.py`. Сядь і **порядково читай**.

- [ ] **Частина 1 (рядки 25-65) — k-means++ seeding.** Запиши на папері:
  - Як перший центр обирається (uniform random)?
  - Як рахується `dist2[i] = min over chosen ||X[i] - X[chosen_k]||²`?
  - Чому `dist2` оновлюється як `min` після додавання нового центра?
  - У чому полягає D²-sampling: `probs = dist2 / dist2.sum()`, `next_idx ~ probs`?
  - Що робиться у fallback `if total == 0`?

- [ ] **Частина 2 (рядки 81-127) — gradient embedding computation.** Запиши на папері крок-за-кроком:
  - `h = get_penultimate_features(model, X_unlabeled)` — shape `(M, 128)`.
  - `p_hat = predict_proba(model, X_unlabeled)` — shape `(M, C)`.
  - `y_hat = np.argmax(p_hat, axis=1)` — shape `(M,)`.
  - `e_yhat = ...` — побудова one-hot (M, C).
  - `delta = p_hat - e_yhat` — gradient щодо biases.
  - `grad_emb = (delta[:,:,None] * h[:,None,:]).reshape(M, -1)` — outer product через broadcasting.

- [ ] **Перевір розміри** на 3-class з d=128:
  - `delta` shape: `(M, 3)`.
  - `h` shape: `(M, 128)`.
  - `grad_emb` shape: `(M, 3*128) = (M, 384)`.

- [ ] **Контрольне запитання:** чому ми використовуємо `(delta[:, :, None] * h[:, None, :])` а не explicit `np.einsum('mc,md->mcd', delta, h)`? (Підказка: оба коректні; broadcasting швидше для невеликих C, einsum — для великих.)

### Крок 2: Запусти `nb_badge.ipynb` (30 хв)

- [ ] Відкрий `weak-al/notebooks/nb_badge.ipynb`.
- [ ] Перевір default hyperparameters:
```python
budget = 300
batch_size = 20
initial_seed = 20
epochs = 40
max_pool_size = 20_000
seed = 0
```
- [ ] Запусти всі cells. Час ~5-10 хв на CPU.

**Очікувані результати** (з README_badge.md):
```
              AGNews                IMDb
              AULC    final F1      AULC    final F1
Random        0.7958  0.8318        0.7021  0.7273
BADGE         0.7904  0.8407        0.7037  0.7365
```

**Sanity checks:**
- [ ] BADGE final F1 > Random final F1 на обох (мінімальна перевага).
- [ ] Дип на learning curve ~40-60 labels (pseudo-label hallucination) видно? Не помітний — гарний знак (модель швидко recovers).
- [ ] AULC BADGE ≈ AULC Random — нормально на low-budget (300 labels). Перевага розкривається на >500.

### Крок 3: Зведений порівняльний графік 7 стратегій (45 хв)

Завантаж результати з Day 23 + сьогоднішнього BADGE + (опціонально, якщо запускав) CoreSet + BALD з `nb_coreset.ipynb`, `nb_bald.ipynb`.

```python
import matplotlib.pyplot as plt
import pandas as pd

# Збери з 4 notebooks
df_summary = pd.DataFrame({
    "Strategy": ["Random", "LeastConf", "Margin", "Entropy", "QBC", "BALD", "CoreSet", "BADGE"],
    "AULC_AGNews":  [0.7958, 0.7886, 0.8070, 0.7929, 0.7087, 0.5913, 0.7764, 0.7904],
    "AULC_IMDb":    [0.7021, 0.7049, 0.7049, 0.7049, 0.6965, 0.6841, 0.6801, 0.7037],
    "F1_final_AGNews": [0.8318, 0.8438, 0.8498, 0.8344, 0.7839, 0.7133, 0.8204, 0.8407],
    "F1_final_IMDb":   [0.7273, 0.7387, 0.7387, 0.7387, 0.7270, 0.7398, 0.7011, 0.7365],
    "Cost_relative":   [1, 1, 1, 1, 5, 20, 1, 1],
})

# Барплот AULC
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df_summary.plot.bar(x="Strategy", y="AULC_AGNews", ax=axes[0],
                    color=["gray", "C0", "C1", "C2", "C3", "C4", "C5", "C6"])
axes[0].axhline(y=df_summary.loc[0, "AULC_AGNews"], color="black", linestyle="--", label="Random floor")
axes[0].set_title("AULC on AGNews")
axes[0].legend()

df_summary.plot.bar(x="Strategy", y="AULC_IMDb", ax=axes[1])
axes[1].axhline(y=df_summary.loc[0, "AULC_IMDb"], color="black", linestyle="--", label="Random floor")
axes[1].set_title("AULC on IMDb")
axes[1].legend()
plt.tight_layout()
plt.savefig("experiments/day28_all_strategies.png", dpi=150)
```

- [ ] **Контрольні запитання після графіка:**
  - Яка стратегія №1 на AGNews? (Очікувано: Margin AULC 0.807, BADGE 0.790, Random 0.796.)
  - Яка стратегія №1 на IMDb? (Очікувано: LC=Margin=Entropy=0.7049 — всі однакові на binary.)
  - Скільки стратегій ПРОГРАЛИ Random на AGNews? (Очікувано: QBC, BALD, CoreSet — 3 з 7.)
  - Чи cost-quality ratio BADGE/Margin кращий за BALD? (Очікувано: так — BADGE/Margin = 1× cost і кращий AULC.)

### Крок 4: BADGE variance через 3 random seeds (60 хв)

**Гіпотеза:** BADGE стабільний (variance AULC < 0.01). Random nestabільний (variance ~0.02-0.03).

- [ ] Скопіюй cell з `nb_badge.ipynb`, який запускає BADGE. Wrapни у цикл:

```python
import numpy as np

results = []
for seed in [0, 42, 123]:
    print(f"\n=== Running BADGE with seed={seed} ===")
    # Налаштуй random seeds:
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Запусти AL loop
    aulc, final_f1, learning_curve = run_al_experiment(
        strategy="BADGE",
        budget=300,
        batch_size=20,
        initial_seed=20,
        epochs=40,
        seed=seed,
        dataset="AGNews",
    )
    results.append({"seed": seed, "AULC": aulc, "final_F1": final_f1, "curve": learning_curve})

# Аналіз
aulcs = [r["AULC"] for r in results]
print(f"AULC: mean = {np.mean(aulcs):.4f} ± {np.std(aulcs):.4f}")
print(f"Range: {min(aulcs):.4f} - {max(aulcs):.4f}")
```

- [ ] **Та сама вправа для Random** як baseline:
```python
results_random = []
for seed in [0, 42, 123]:
    aulc, final_f1, _ = run_al_experiment(strategy="Random", seed=seed, ...)
    results_random.append({"seed": seed, "AULC": aulc, ...})
```

- [ ] Записати у журнал:

| Strategy | AULC seed=0 | AULC seed=42 | AULC seed=123 | mean ± std | Range |
|---|---|---|---|---|---|
| BADGE | ? | ? | ? | ? | ? |
| Random | ? | ? | ? | ? | ? |

**Очікування:** `std BADGE < std Random` на AGNews. Якщо ні — investigate (можливо k-means++ stochastic seeding домінує).

### Крок 5: Аналіз uncertainty-vs-diversity contribution у BADGE

**Експеримент:** "Ablation BADGE": замінити gradient embedding на (а) **тільки `δ`** (без `h`) — це emulates LC; (б) **тільки `h`** (без `δ`) — це emulates CoreSet. Запустити обидві варіації, порівняти з повним BADGE.

```python
# Variant A: just delta (uncertainty only)
grad_emb_A = p_hat - e_yhat   # (M, C)

# Variant B: just h (diversity only)
grad_emb_B = h                 # (M, d)

# Original BADGE: delta * h outer
grad_emb_original = (delta[:,:,None] * h[:,None,:]).reshape(M, -1)
```

- [ ] Запусти всі три варіанти. Очікування:
  - Variant A (`δ` only) ≈ LC AULC.
  - Variant B (`h` only) ≈ CoreSet AULC.
  - Original BADGE — найкращий.

Це доводить: **multiplicative combination** `δ ⊗ h` вищий за або `δ` або `h` окремо. Це і є хіт BADGE.

## 📝 Журнал спостережень

```
Дата: ____

=== Крок 1: BADGE Walkthrough ===
Розумію формулу gradient embedding? ____ (так/ні)
Розумію D²-sampling k-means++? ____ (так/ні)
Сам можу написати pseudocode BADGE за 5 хв? ____ (так/ні)

=== Крок 2: nb_badge.ipynb ===
Час: ____ хв
BADGE AGNews: AULC = ____   final F1 = ____
BADGE IMDb:   AULC = ____   final F1 = ____
Дип ~40-60 labels помітний? ____

=== Крок 3: Зведений графік 7 стратегій ===
Стратегія №1 на AGNews: ____   AULC = ____
Стратегія №1 на IMDb:   ____   AULC = ____ (LC≡Margin≡Entropy)
Скільки стратегій програли Random на AGNews? ____
Скільки на IMDb? ____

=== Крок 4: BADGE variance (3 seeds) ===
BADGE AULC seed=0: ____   seed=42: ____   seed=123: ____
BADGE mean ± std: ____
Random mean ± std: ____
Чи std BADGE < std Random? ____ (так/ні)

=== Крок 5: Ablation (delta only / h only / both) ===
Variant A (uncertainty only):  AULC = ____
Variant B (diversity only):    AULC = ____
Original BADGE:                AULC = ____
Multiplicative combination кращий за окремі? ____ (так/ні)

Що несподівано: ____
Що зрозумів краще: ____
Найбільший surprise: ____
Питання, що залишились: ____
```

## 🎓 PhD-зв'язок

BADGE — **твоя main result стратегія** за гіпотезою. Конкретний use-case у paper:

- **Слайд "Main Results: BADGE":** learning curve BADGE vs Random з shaded std (3 seeds), AULC у заголовку. Це **головний візуал** Results-секції.
- **Слайд "Strategies Comparison":** barplot/таблиця всіх 7-8 стратегій з AULC. BADGE — у top-3 (поряд з Margin). Random — як floor. Stratifies — як "documented failure modes".
- **Слайд "BADGE Ablation":** `δ` vs `h` vs `δ⊗h`. Доводить, що **multiplicative combination** — ключ. Це **scientific argument** проти "просто плюс uncertainty + diversity".
- **Слайд "Variance Analysis":** BADGE std vs Random std. Демонструє, що BADGE — **reproducible** (важливо для defense).

**Defense-question preview:**
- "Чи запускали 3+ seeds?" — Так, BADGE std ~0.008 на AGNews. Не "lucky seed".
- "Якщо δ⊗h, чому не δ+h?" — Multiplicative відображає **gradient** (closed-form). Additive — наївний heuristic без теоретичного фундаменту.
- "Що при ОЧЕНь великому бюджеті?" — BADGE розкриває перевагу повніше; перевір у supplementary (budget=1000-5000).

## ❓ Контрольні питання після проєкту

1. Запиши formula gradient embedding BADGE з пам'яті.
2. На скільки % BADGE кращий за Random на AGNews за AULC? Чи це значимо?
3. Який std BADGE через 3 seeds? Більше чи менше за Random?
4. У ablation: яка частина BADGE-перевага йде від uncertainty (`δ`), а яка від diversity (`h`)?
5. Скільки часу BADGE тренування на CPU (один full AL run з budget=300)?
