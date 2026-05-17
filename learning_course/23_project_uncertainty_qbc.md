# День 23 [🛠 ПРОЄКТНИЙ]: Запуск Uncertainty + QBC notebooks, learning curves

## 🧠 Recall warmup (5 хв)
1. **Формули LC, Margin, Entropy (Day 20-21):** запиши усі три в один рядок.
2. **Vote Entropy у QBC (Day 22):** як рахується? Що означає `VE=0`? Що означає `VE=log C`?
3. **AL loop (Day 13):** скільки ітерацій буде при `budget=300, seed=20, batch=20`?
4. **Стратегія "вмикається" на якому з 5 кроків AL loop (Day 13)?**
5. **Стратифікований seed (Day 17):** чому для `batch_size=200` Margin може концентрувати минорний клас?

<details>
<summary>Відповіді</summary>
1. `LC = 1 - max p`; `Margin = 1 - (p_top1 - p_top2)`; `Entropy = -Σ p log p`.
2. `VE(x) = -Σ_c (V_c/K) · log(V_c/K + eps)`. `VE=0` — всі K моделей голосують однаково (повна згода). `VE=log C` — голоси рівномірно розподілені між класами (максимальна незгода).
3. `(300 - 20) / 20 = 14` ітерацій.
4. Крок 2 (Score Pool) — `indices = strategy.query(X_pool, labeled_mask, model)`.
5. Margin/LC/Entropy ігнорують class distribution. Minority-клас зазвичай має нижчу впевненість моделі → стратегія "переватажує" його у запитах. Без `class_weight="balanced"` або `min_per_class` у select це призведе до over-sampling minority.
</details>

## 🎯 Ціль дня
Запустити **повний AL-pipeline** двох notebooks: `nb_uncertainty.ipynb` (LC + Margin + Entropy + Random) і `nb_qbc.ipynb` (QBC + Random). Побудувати **learning curves F1-macro vs num_labels**, порахувати AULC, виявити: яка стратегія досягає 90% **target F1** першою. Виконати один міні-експеримент: змінити `batch_size` з 20 на 50 і подивитися, як зміняться криві.

## ⏱ Час
~2-3 години (Uncertainty notebook ~30 хв, QBC ~20 хв, batch_size experiment ~30 хв, аналіз + журнал ~40 хв).

## 📋 Передумови
- Дні 20, 21, 22 пройдені (теорія LC/Margin/Entropy/QBC).
- Активоване середовище `.venv` з `weak-al/` залежностями (`numpy`, `torch`, `sentence-transformers`, `matplotlib`, `pandas`, `scikit-learn`).
- Кеш SBERT-embeddings для AGNews/IMDb уже згенеровано (Day 05 артефакт).
- GPU **не** обов'язковий — MLP-classifier на frozen embeddings тренується ~3-15 с/ітерацію на CPU.
- Знайома структура `weak-al/notebooks/` та `weak-al/src/weak_al/al_strategies/`.

## 🛠 План дій

### Крок 1: Запустити `nb_uncertainty.ipynb` end-to-end (~30 хв)

- [ ] Відкрий `weak-al/notebooks/nb_uncertainty.ipynb` у Jupyter / VSCode.
- [ ] Перевір default hyperparameters в першому cell-і:
```python
budget = 300
batch_size = 20
initial_seed = 20
epochs = 40
seed = 0
n_runs = 1            # для швидкості; для PhD — 3-5 з різним seed
```

- [ ] Запусти всі cells по черзі. Очікувані стратегії: `Random`, `LeastConfidence`, `MarginSampling`, `EntropySampling`.
- [ ] Запиши у `📝 Журнал`: час виконання, фінальний F1-macro для кожної стратегії на AGNews **і** IMDb.
- [ ] Збережи `learning_curves.png` зі всіх 4 стратегій × 2 датасети.

**Очікувані результати** (з README_uncertainty.md):
```
                AGNews (4 classes)        IMDb (2 classes)
                AULC    final F1          AULC    final F1
Random          0.7958  0.8318            0.7021  0.7273
LeastConf       0.7886  0.8438            0.7049  0.7387
Margin          0.8070  0.8498  ★         0.7049  0.7387
Entropy         0.7929  0.8344            0.7049  0.7387
```

**Sanity-checks:**
- [ ] На IMDb (binary) **LC ≡ Margin ≡ Entropy** — однакові AULC. Це інваріант (Day 20-21).
- [ ] На AGNews (4 classes) **Margin > Entropy > LC** як ранжування за AULC.
- [ ] **Random** має ~0.796 AULC на AGNews — це твоя cенева межа.

### Крок 2: Запустити `nb_qbc.ipynb` end-to-end (~20 хв)

- [ ] Відкрий `weak-al/notebooks/nb_qbc.ipynb`.
- [ ] Перевір QBC hyperparameters:
```python
n_committee = 5
epochs = 15            # per-member, lower than uncertainty epochs=40 (5× cost!)
```

- [ ] Запусти всі cells. Час виконання приблизно **5× за uncertainty** через K=5 моделей.
- [ ] Запиши у журнал: час, AULC, final F1.

**Очікувані результати** (з README_qbc.md):
```
              AGNews                IMDb
              AULC    final F1      AULC    final F1
Random        0.7958  0.8318        0.7021  0.7273
QBC           0.7087  0.7839  ↓     0.6965  0.7270  ≈
```

**Sanity-checks:**
- [ ] **QBC програє Random** на AGNews — це **очікуваний** артефакт echo chamber у low-budget режимі.
- [ ] На IMDb QBC ≈ Random — нічого не виграли ціною 5× cost.
- [ ] **Дип на learning curve** ~40-60 labels — характерний QBC-патерн.

### Крок 3: Зведена порівняльна крива (~30 хв)

- [ ] Створи скрипт `experiments/day23_compare_strategies.py` (або notebook), що завантажує AULC з обох notebooks і будує **єдиний графік** "F1-macro vs num_labels" для 5 стратегій на AGNews:

```python
import matplotlib.pyplot as plt
import pandas as pd

# Завантаж збережені результати з обох notebooks
df = pd.DataFrame({
    "n_labels":  [...],         # x-axis: 20, 40, 60, ..., 300
    "Random":    [...],
    "LC":        [...],
    "Margin":    [...],
    "Entropy":   [...],
    "QBC":       [...],
})

fig, ax = plt.subplots(figsize=(10, 6))
for col in ["Random", "LC", "Margin", "Entropy", "QBC"]:
    ax.plot(df["n_labels"], df[col], label=col, marker="o")

ax.axhline(y=0.9, color="gray", linestyle="--", label="target F1=0.9")
ax.set_xlabel("Num labeled examples")
ax.set_ylabel("F1-macro on test")
ax.set_title("AL Strategies Comparison — AGNews")
ax.legend()
ax.grid(alpha=0.3)
plt.savefig("experiments/day23_agnews_comparison.png", dpi=150)
```

- [ ] **Контрольне запитання:** яка стратегія **першою** перетинає `F1=0.85`? `F1=0.9` (якщо досягає)? Запиши `n_labels_at_85` у журнал.
- [ ] **Контрольне запитання:** чи десь Random **обігнала** uncertainty-стратегії? У який інтервал `n_labels`?

### Крок 4: Експеримент з `batch_size` (~30 хв)

**Гіпотеза:** менший `batch_size` (50 → 20) → краща якість селекції на ітерацію → вищий AULC. Але також → більше ітерацій → довший wall-time + більше retraining noise.

- [ ] Скопіюй cell-блок з `nb_uncertainty.ipynb`, що запускає `MarginSampling`. Зміни:
```python
batch_size = 50    # було 20
n_iters = (budget - initial_seed) // batch_size  # 5 ітерацій замість 14
```

- [ ] Запусти Margin + Random з `batch_size=50` на AGNews.
- [ ] Порівняй з результатами з Кроку 1 (`batch_size=20`):

| `batch_size` | Margin AULC | Margin final F1 | Random AULC |
|---|---|---|---|
| 20 (default) | 0.807 | 0.850 | 0.796 |
| 50 (експеримент) | ? | ? | ? |

**Очікування:**
- AULC Margin на `batch=50` буде дещо нижчим (0.78-0.79) через грубішу гранулярність селекції.
- AULC Random на `batch=50` ≈ Random на `batch=20` — Random не залежить від batch_size (статистично).
- **Розрив Margin vs Random зменшиться** на `batch=50` — стратегія втрачає перевагу при крупному відборі.

- [ ] Запиши результати у журнал. Поясни в 2-3 реченнях, чому батч-розмір впливає на AL.

## 📝 Журнал спостережень

```
Дата: ____

=== Крок 1: Uncertainty (AGNews) ===
Час виконання: ____ хв
Random:         AULC = ____   final F1 = ____
LeastConfidence:AULC = ____   final F1 = ____
Margin:         AULC = ____   final F1 = ____  ← очікуваний переможець
Entropy:        AULC = ____   final F1 = ____

=== Крок 1: Uncertainty (IMDb binary) ===
Random:         AULC = ____   final F1 = ____
LC = Margin = Entropy: AULC = ____ final F1 = ____  ← має бути ідентично
Перевірив інваріант LC≡Margin≡Entropy на binary? ____ (так/ні)

=== Крок 2: QBC ===
Час виконання: ____ хв (очікувано ~5× uncertainty)
QBC AGNews:     AULC = ____   final F1 = ____
QBC IMDb:       AULC = ____   final F1 = ____
Чи QBC програла Random на AGNews? ____ (так/ні)
Дип ~40-60 labels помітний? ____ (так/ні)

=== Крок 3: Порівняння ===
Першою стратегією, що перетнула F1=0.85: ____ при n_labels = ____
Першою, що перетнула F1=0.90: ____ при n_labels = ____ (або "не досягла")
Чи десь Random обігнала uncertainty? ____ (інтервал n_labels)

=== Крок 4: batch_size = 50 vs 20 ===
Margin (batch=50):  AULC = ____   final F1 = ____
Random (batch=50):  AULC = ____   final F1 = ____
Розрив Margin - Random на batch=20: ____
Розрив Margin - Random на batch=50: ____ (очікувано менший)

Що несподівано: ____
Що зрозумів краще: ____
Найбільший surprise: ____
Питання, що залишились: ____
```

## 🎓 PhD-зв'язок
Ці криві — **фундамент твоїх "Results" слайдів**. Конкретний use-case:

- **Слайд "AL Strategies Comparison":** саме та крива `F1 vs n_labels` з 5 лініями і horizontal `F1=0.9` target. Це **головна візуалізація** Results-секції paper'у.
- **Слайд "AULC Table":** таблиця з 5 стратегій × 2 датасети × 5 seeds (mean ± std). Margin зазвичай очолює на AGNews; всі однакові на IMDb (binary). Перевір що **репродукуєш літературний паттерн**.
- **Discussion: чому QBC програла Random?** Це не баг — це **documented failure mode**, що відповідає літературі (echo chamber, Settles 2010 §3.2). Перетвори "negative result" у наукове знання.
- **Discussion: чому LC=Margin=Entropy на binary?** Це **mathematical invariant** (Day 21). У paper'і — короткий derivative як footnote/appendix.
- **Ablation: batch_size.** Тренд "менший batch → кращий AULC але дорожче" — це окремий слайд або supplementary figure. Demonstrate trade-off.

**Defense-question preview:**
- "Чи запускали ви з n_runs ≥ 3?" — для PhD так, у нас тут `n_runs=1` для швидкості тренування; **обов'язково** додати mean±std до фінального paper'у.
- "Чому Margin виграла на AGNews але не на IMDb?" — на binary LC≡Margin≡Entropy математично еквівалентні; на 4-class Margin прицільно ловить локальну pairwise boundary.

## ❓ Контрольні питання після проєкту

1. Яка стратегія №1 за AULC на AGNews? На IMDb? Поясни різницю на binary vs multi-class.
2. На скільки відсоткових пунктів `batch_size=50` погіршив AULC Margin порівняно з `batch=20`? Як це масштабується у DistilBERT-сценарії?
3. Чи десь у learning curve Random **обігнала** Margin? У якому діапазоні `n_labels`?
4. Який реальний speedup QBC дав у `weak-al/`? (Підказка: жодного — програла.) Як це інтерпретувати у paper'і?
5. У який момент `nb_uncertainty.ipynb` тебе найбільше здивував? Що це додає до твого розуміння AL?
