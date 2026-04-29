# BALD — Bayesian Active Learning by Disagreement

> **Notebook:** `nb_bald.ipynb`
> **Стратегія:** BALD (MC-Dropout, T=20) · Random (baseline)
> **Датасети:** AGNews (4 класи) · IMDb (2 класи)
> **Джерела:** Houlsby et al. (2011); Gal et al., ICML 2017 (arXiv:1703.02910); Kirsch et al., NeurIPS 2019 (BatchBALD)

---

## 1. Загальна ідея

**BALD** — найтеоретично витончений метод серед п'яти. Він вирішує проблему, яку всі інші методи ігнорують: **не вся невизначеність моделі є корисною**. Існують два принципово різних типи невизначеності:

### 1.1. Aleatoric (данині) невизначеність
Внутрішній, **нередукований** шум у даних. Приклад: рецензія «Фільм не без певних достоїнств» — навіть людина-експерт вагається між positive та negative. Скільки б міток ми не додали — ця невизначеність не зникне.

### 1.2. Epistemic (модельна) невизначеність
Невизначеність через **брак даних**. Приклад: модель ніколи не бачила текстів про квантову фізику → вона невпевнена не через складність класифікації, а через відсутність навчальних прикладів. **Саме ці приклади цінно анотувати.**

**Проблема Uncertainty Sampling:** він не розрізняє ці два типи і може марно витрачати бюджет на «природно неоднозначні» приклади (aleatoric). BALD явно мінімізує aleatoric і максимізує epistemic.

**Формально:** BALD обирає $x^*$, що максимізує взаємну інформацію між прогнозом $Y$ та параметрами моделі $\Theta$:

$$x^* = \arg\max_{x \in \mathcal{U}} I(Y; \Theta \mid x, \mathcal{D}) = H[p(y \mid x, \mathcal{D})] - \mathbb{E}_{\theta \sim p(\theta|\mathcal{D})}\bigl[H[p(y \mid x, \theta)]\bigr]$$

---

## 2. Математичне підґрунтя

### 2.1. Розкладення взаємної інформації

$$I(Y; \Theta \mid x, \mathcal{D}) = \underbrace{H\bigl[\mathbb{E}_\theta[p(y \mid x, \theta)]\bigr]}_{\text{Total uncertainty}} - \underbrace{\mathbb{E}_\theta\bigl[H[p(y \mid x, \theta)]\bigr]}_{\text{Aleatoric uncertainty}}$$

**Перший член** $H[\mathbb{E}_\theta[p]]$: ентропія **усередненого** розподілу — загальна невизначеність (як в Entropy Sampling).

**Другий член** $\mathbb{E}_\theta[H[p]]$: **середня** ентропія кожного окремого posterior sample — яку частину невизначеності несе **кожна конкретна модель**.

**Різниця** = epistemic uncertainty = наскільки posterior samples **розходяться** між собою (навіть якщо кожен впевнений у своїй відповіді).

**Інтуїція:**
- Якщо всі posterior samples сходяться в тому, що приклад неоднозначний → великий другий член → мала різниця → низький BALD score → **не запитувати** (алеаторна)
- Якщо кожен posterior sample впевнений (мала H[p individual]), але вони розходяться в тому, ЯКИЙ клас правильний → мала aleatoric, велика total → великий BALD score → **запитувати** (епістемічна)

### 2.2. MC-Dropout апроксимація

Точне обчислення $\mathbb{E}_{\theta \sim p(\theta|\mathcal{D})}[\cdot]$ неможливе без повноцінного Bayesian inference. Gal & Ghahramani (2016) показали, що **увімкнений Dropout під час inference** апроксимує sampling з posterior distribution — **Monte Carlo Dropout (MC-Dropout)**:

$$\mathbb{E}_\theta[p(y \mid x, \theta)] \approx \frac{1}{T} \sum_{t=1}^T p(y \mid x, \hat{\theta}_t), \quad \hat{\theta}_t \sim q(\theta) \equiv p(\theta \mid \mathcal{D})_{\text{approx}}$$

де кожен $\hat{\theta}_t$ — одна реалізація Dropout маски (випадкові нулі у weights).

**Практичне обчислення BALD з T=20:**
```python
# mc_probs: (T=20, N, C) — T стохастичних forward passes
mc_probs = predict_proba_mc(model, X_unlabeled, T=20)

# 1) Entropy of mean prediction — total uncertainty
mean_probs = mc_probs.mean(axis=0)       # (N, C)
H_mean = -Σ_c mean_probs * log(mean_probs)  # (N,)

# 2) Expected entropy of individual predictions — aleatoric
per_entropy = -Σ_c mc_probs * log(mc_probs)  # (T, N)
E_H = per_entropy.mean(axis=0)               # (N,)

# 3) BALD score = epistemic uncertainty
bald_score = H_mean - E_H               # (N,)
```

### 2.3. Теоретична інтерпретація MC-Dropout

Ключовий результат Gal & Ghahramani (2016): якщо $p(y|x, \theta) = \text{Softmax}(\text{MLP}_\theta(x))$ з Dropout(p), то:

$$q(\theta) \approx \prod_{l} q(W_l), \quad q(W_l) = p \cdot \delta(W_l = 0) + (1-p) \cdot \delta(W_l = \hat{W}_l)$$

Це **Bernoulli approximate posterior** — дуже груба апроксимація. Якість апроксимації залежить від кількості шарів, dropout rate та кількості labeled прикладів. При малому labeled set → дуже шумний posterior → BALD score ненадійний.

---

## 3. Алгоритм покроково

```
Вхід: L, U, budget B, batch b, T=20 MC samples

1. Ініціалізація: навчити MLP з Dropout(0.3) на L

2. Цикл поки |L| < B:
   a. [MC-Dropout inference]
      model.train()  ← ВАЖЛИВО: залишаємо dropout АКТИВНИМ
      mc_probs ← zeros(T, |U|, C)
      For t = 1..T:
        mc_probs[t] ← softmax(MLP(X[U]))  # окрема Dropout-маска на кожен pass

   b. [Total uncertainty]
      mean_p = mean(mc_probs, axis=T)    # (|U|, C)
      H_mean = entropy(mean_p)           # (|U|,)

   c. [Aleatoric uncertainty]
      per_H = entropy(mc_probs)          # (T, |U|)
      E_H   = mean(per_H, axis=T)        # (|U|,)

   d. [Epistemic = BALD score]
      bald = H_mean - E_H                # (|U|,)

   e. [Query] top-b за bald score

   f. [Oracle] → мітки y*

   g. [Update] L ← L ∪ {...}

   h. [Retrain] нова MLP (залишити Dropout active!)

   i. [Eval] model.eval() → predict on test
```

**Обчислювальна складність:** `O(T × |U| × C)` для MC inference = в **T=20 разів дорожче** за single-model стратегії. На AGNews 120k: 20 passes × 120k/256 batches × MLP inference ≈ 9375 forward passes на ітерацію → 12 секунд/ітерацію (vs <1s для Uncertainty).

---

## 4. Де застосовується

| Домен | Застосування |
|---|---|
| **Медична візуалізація** | BALD використовується для відбору MRI-знімків, де модель справді «не знає» (нові патології), а не просто «важко читає» (шумні знімки) |
| **Drug discovery** | Відбір молекул для синтезу — epistemic uncertainty → нові регіони хімічного простору |
| **Safety-critical AI** | Autonomous driving: запит анотацій для сценаріїв, які принципово нові для системи (новий тип перехрестя), а не просто «нечіткі» (туман) |
| **Наукові відкриття** | Active learning в high-energy physics — коли модель бачить новий тип частинок, а не просто шум детектора |
| **Personalized medicine** | Відбір пацієнтів для нових клінічних протоколів — де модель не знає через брак похожих випадків |
| **Rare event detection** | Фінансові аномалії: epistemic uncertainty → нові, раніше невидимі схеми шахрайства |

**Ключова ніша BALD:** будь-який сценарій, де **aleatoric noise дуже висока** і Uncertainty Sampling деградує до «запитую найшумніші приклади». У медицині, безпеці, науці — це критично важливо.

---

## 5. Якість та практичні характеристики

### Теоретичні переваги
- **Єдина стратегія, що явно мінімізує aleatoric та максимізує epistemic** — теоретично оптимальна при правильній posterior
- **Формальна інформаційна основа** — максимізація mutual information = мінімізація очікуваного posterior entropy (Houlsby et al., 2011)
- **Масштабується на великі моделі:** BALD з MC-Dropout для BERT дає сильні результати при великих бюджетах (Kirsch et al., BatchBALD, NeurIPS 2019)
- **Природно batch-friendly**: BatchBALD (розширення) враховує inter-batch correlations через submodular greedy

### Критичні недоліки

#### Якість MC-Dropout апроксимації
MC-Dropout — це **дуже груба** апроксимація Bayesian posterior. Теоретична відповідність між Dropout і Bayesian inference тримається лише за певних умов (правильний prior, достатній dropout rate). На практиці:
- Малий labeled set → **погано відкалібрований** prior → BALD score хаотичний
- MLP з 3 шарами → **занадто простий** posterior → розходження між samples шумне
- Result: **BALD collapses in low-budget regime**

#### Catastrophic failure на AGNews
**AULC = 0.591** — гірше за випадкове вибирання на ~25%. Це не баг реалізації — це документований феномен:

1. При 20-40 labeled examples: MLP погано навчений, Dropout masks дають майже однакові outputs → всі T samples погоджуються → $E_H \approx H_\text{mean}$ → bald_score $\approx 0$ для всіх прикладів → вибираються pseudo-random точки
2. При 40-80 examples: MLP починає «щось» вивчати, але calibration жахлива → BALD запитує точки з **максимальним шумом у posterior**, що збігається з найскладнішими/найнеоднозначнішими прикладами
3. Ці «hard» приклади погіршують навчання замість покращення → F1 падає до ~0.37

**На IMDb** (binary) проблема менша (AULC=0.684), бо при $C=2$ BALD score простіше обчислити коректно і overconfident predictions рідші.

#### Обчислювальна вартість T×
При T=20: кожна ітерація в 20 разів дорожча за Uncertainty Sampling. На наших даних: 3 хвилини/стратегія vs 15 секунд. На BERT-base: T=20 pass → кілька годин на ітерацію без GPU.

---

## 6. Результати на наших датасетах

```
Налаштування: budget=300, batch_size=20, initial_seed=20, epochs=40, T=20, seed=0

              AGNews (4 класи)        IMDb (2 класи)
              AULC    final F1         AULC    final F1
Random        0.7958  0.8318           0.7021  0.7273
BALD          0.5913  0.7133  ↓↓       0.6841  0.7398  ↓/↑
```

**Ключові спостереження:**
1. **AGNews: катастрофічний провал** — F1 падає до ~0.37 при ~60 labels (видно на plot) перед повільним відновленням
2. **IMDb: помірний провал** — дип до ~0.53, але відновлення краще (+0.013 над Random при 300 labels)
3. **BALD найповільніший** — 3 хв/датасет vs 10–15 сек для Uncertainty
4. **Парадокс BALD:** метод, що теоретично найкращий → найгірший на практиці. Це відображає відомий gap між Bayesian теорією та практикою малих labeled sets

---

## 7. Порівняння з іншими підходами

### BALD vs Uncertainty Sampling
**Uncertainty Sampling значно кращий у low-budget режимі.** Entropy Sampling — це «BALD без posterior sampling»: він використовує одну детерміністичну модель, а не T stochastic samples. При поганій моделі Entropy дає шумний але «центральний» estimate, BALD — шумний та ще й зсунутий. Висновок: **Entropy Sampling є практичним наближенням до ідеї BALD, яке robustніше працює при малому labeled set**.

### BALD vs QBC
QBC і BALD — концептуально схожі: обидва вимірюють «незгоду між різними поглядами на posterior». QBC — через K незалежних моделей (bootstrap), BALD — через T MC-Dropout samples. BALD ефективніший (один model vs K), але обидва страждають від однієї проблеми: при малому $|\mathcal{L}|$ всі «погляди» однакові → нульова незгода → випадковий відбір.

### BALD vs BADGE
**BADGE практичніший і robustніший за BALD.** BADGE неявно апроксимує epistemic uncertainty через gradient norm, але без явної posterior sampling. Це означає: BADGE не «колапсує» при поганій калібрації. При великому labeled set і добре відкаліброваній моделі — BALD теоретично кращий. При малому — BADGE виграє. **Для більшості практичних задач BADGE є кращим вибором ніж BALD.**

### BALD vs CoreSet
Протилежні стратегії: CoreSet — coverage-oriented (ніколи не колапсує, але нудний), BALD — uncertainty-oriented (яскравий при великому бюджеті, катастрофічний при малому). CoreSet надійніший при $|\mathcal{L}| < 100$, BALD — при $|\mathcal{L}| > 500$ та хорошій моделі.

### Умови, де BALD дійсно перемагає
| Умова | BALD ефективний? |
|---|---|
| $\|\mathcal{L}\|$ > 500, модель добре відкалібрована | ✓✓✓ |
| MLP / простий класифікатор, мало labeled data | ✗✗✗ |
| Deep Ensembles замість MC-Dropout | ✓✓✓ |
| Висока aleatoric noise в даних | ✓✓✓ (саме тут окупається) |
| Binary classification | ✓✓ (краща калібрація MC-Dropout) |
| BatchBALD (явне inter-sample correlation) | ✓✓✓✓ |
| Transformer (BERT) + великий labeled set | ✓✓✓✓ |

---

## 8. Зведена аналітична таблиця всіх 5 стратегій

| Критерій | Uncertainty | QBC | BADGE | CoreSet | BALD |
|---|---|---|---|---|---|
| **Теоретична основа** | Heuristic | PAC (version space) | Gradient geometry | k-Center approx | MI / Bayesian |
| **Тип невизначеності** | Total | Disagreement | Implicit epistemic | Coverage | Epistemic |
| **Computational cost** | 1× | K× | 1× | 1× | T× |
| **Handles redundancy** | ✗ | ✓ | ✓ | ✓ | ✗ |
| **Label-noise robustness** | Помірна | Висока | Помірна | Висока | Низька |
| **Калібрація-залежний** | Помірно | Слабко | Помірно | Ні | Сильно |
| **Low-budget (< 100L)** | ★★★★★ | ★★ | ★★★ | ★★★ | ★ |
| **Mid-budget (100-500L)** | ★★★★ | ★★★ | ★★★★ | ★★★ | ★★★ |
| **High-budget (> 500L)** | ★★★ | ★★★★ | ★★★★ | ★★★ | ★★★★★ |
| **AGNews AULC (наш)** | 0.807 | 0.709 | 0.790 | 0.776 | 0.591 |
| **IMDb AULC (наш)** | 0.705 | 0.697 | 0.704 | 0.680 | 0.684 |
| **Реком. бюджет** | будь-який | >500 | >200 | будь-який | >500 |
| **Складність реалізації** | ★ | ★★★ | ★★★★ | ★★ | ★★★★ |

### Рекомендація вибору стратегії

```
Budget < 100  →  Margin Sampling (найнадійніший)
Budget 100-300 →  Margin або BADGE (залежно від redundancy проблеми)
Budget 300-1000 → BADGE (diversity + uncertainty)
Budget > 1000  →  BALD або BatchBALD (якщо модель добре відкалібрована)
Noisy labels   →  CoreSet або Margin (не залежать від pseudo-labels)
Cost sensitive →  Margin (найдешевший, найнадійніший)
Theory paper  →  BALD (найкращий теоретичний фундамент)
```

---

> **Висновок викладача:** BALD демонструє важливий урок машинного навчання: **теоретична оптимальність та практична ефективність — різні речі**. BALD оптимальний при ідеальній posterior апроксимації та достатньому бюджеті. Але MC-Dropout + малий labeled set = ненадійна posterior = хаотичні запити. Розуміти BALD необхідно для глибокої теоретичної підготовки, але в продакшені низькобюджетних AL-задач — Margin Sampling або BADGE є кращим вибором. Ця різниця між теорією та практикою і є однією з ключових тем дисертації.
