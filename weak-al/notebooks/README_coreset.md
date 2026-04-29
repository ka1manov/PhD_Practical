# CoreSet (k-Center Greedy) — Навчальний посібник

> **Notebook:** `nb_coreset.ipynb`
> **Стратегія:** CoreSet k-Center Greedy · Random (baseline)
> **Датасети:** AGNews (4 класи) · IMDb (2 класи)
> **Джерело:** Sener & Savarese, ICLR 2018 (arXiv:1708.00489)

---

## 1. Загальна ідея

**CoreSet** — це принципово інший підхід до активного навчання: він **повністю ігнорує ймовірності моделі** і натомість думає лише про геометрію даних. Питання формулюється не «які приклади найнезрозуміліші для моделі?», а «які приклади найгірше покривають весь простір ознак?».

Центральна ідея: labeled set $\mathcal{L}$ — це «ядро» (core set) датасету. Ми хочемо, щоб це ядро було **геометрично репрезентативним** для всього пулу $\mathcal{U}$. Прикладів, далеких від будь-якої точки ядра, модель не «бачила» і не може добре класифікувати.

**Критерій якості core set:** мінімізувати максимальну відстань від будь-якого прикладу пулу до найближчого labeled прикладу:

$$\min_{\mathcal{S} \subseteq \mathcal{U}, |\mathcal{S}|=b} \max_{x \in \mathcal{U}} \min_{s \in \mathcal{L} \cup \mathcal{S}} \|\phi(x) - \phi(s)\|_2$$

де $\phi(x)$ — embedding прикладу (penultimate layer або frozen sentence embedding).

**Метафора:** уявіть, що вам потрібно розставити пожежні депо в місті (labeled examples), щоб жоден будинок (unlabeled example) не знаходився далеко від депо. CoreSet greedy — це жадібний алгоритм пожежного покриття: на кожному кроці розміщуємо нове депо там, де будинки найдальші від існуючих.

---

## 2. Математичне підґрунтя

### 2.1. Зв'язок з Generalization Bound

Sener & Savarese (2018) доводять, що помилка end-model на всьому датасеті обмежена **узагальненою помилкою на labeled set** плюс **radius покриття core set**:

$$\mathcal{L}(\theta, \mathcal{U}) \leq \mathcal{L}(\theta, \mathcal{S}) + \delta$$

де $\delta$ — **k-center radius**: $\delta = \max_{x \in \mathcal{U}} \min_{s \in \mathcal{S}} \|\phi(x) - \phi(s)\|_2$

Це означає: якщо ми мінімізуємо $\delta$ (геометричне покриття), то навіть не маючи міток для всього $\mathcal{U}$, обмежуємо помилку моделі на неї. Це **теоретична гарантія CoreSet** — унікальна серед п'яти стратегій.

**Припущення:** loss function є $\beta$-Lipschitz у feature space (виконується для MLP та ReLU activations). При порушенні цього припущення (напр., OOD приклади або дуже нелінійна boundary) гарантія послаблюється.

### 2.2. k-Center Greedy Algorithm

Точне вирішення задачі $k$-center є NP-Hard. Жадібне наближення:

```
Вхід: labeled set L, unlabeled pool U', batch size b

1. Ініціалізація:
   Для кожного u ∈ U':
   dist[u] = min_{l ∈ L} ||φ(u) - φ(l)||₂    # відстань до найближчого labeled

2. Жадібний відбір:
   For i = 1..b:
     pick = argmax_{u ∈ U' \ selected} dist[u]   # найдальший від покриття
     selected.add(pick)
     For u ∈ U':
       dist[u] = min(dist[u], ||φ(u) - φ(pick)||₂)  # оновити відстані

3. Повернути unlabeled_idx[selected]
```

**Апроксимаційна гарантія:** greedy дає 2-approximation. Тобто жадібно обрана solution має radius не більш ніж в 2 рази більше оптимального.

### 2.3. Ефективне обчислення відстаней

Наівне `||u - l||₂` для всіх пар є `O(|U'| × |L| × D)` і матеріалізує тензор `(|U'|, |L|, D)` — неприйнятно для великих датасетів.

Ми використовуємо тотожність:
$$\|u - l\|^2 = \|u\|^2 + \|l\|^2 - 2\langle u, l \rangle$$

Матрична форма: `dist² = sq_U + sq_L.T - 2 * U @ L.T` — `O(|U'| × |L|)` операцій з matmul, без матеріалізації (|U'|, |L|, D) тензора.

---

## 3. Реалізація з Pool Subsampling

### Проблема масштабування
CoreSet на повному пулі AGNews (120k) при D=384: матриця відстаней `(120k, 20)` — прийнятно, але жадібний цикл оновлення `(120k,)` × b=20 ітерацій = 2.4M операцій × D=384 = ~922M ops → дуже повільно.

### Рішення: Random Pool Subsampling
```python
if len(unlabeled_idx) > self.max_pool_size:  # 10_000
    sub = rng.choice(len(unlabeled_idx), size=self.max_pool_size, replace=False)
    sub_idx = unlabeled_idx[sub]
```

На кожній ітерації розглядаємо лише 10k випадково обраних unlabeled прикладів. При 120k пулі це 8.3% — достатньо для хорошого покриття, але вводить випадковість у children subsampling.

**Обчислювальна складність після fix:** `O(P × L × D)` для початкових відстаней + `O(b × P)` для greedy loop. При P=10k, L≤300, D=384: ~1.15B → ~3 секунди.

---

## 4. Де застосовується

| Домен | Застосування |
|---|---|
| **Computer Vision** | Первинний метод, запропонований для CNN — відбір репрезентативних зображень для fine-tuning |
| **Autonomous driving** | Вибір найрізноманітніших сцен зі sensor logs — забезпечення рівномірного покриття умов дороги |
| **3D Point Clouds** | Active learning для LiDAR annotation — покриття в 3D feature space |
| **Scientific datasets** | Відбір репрезентативних зразків для дорогих лабораторних аналізів (хімія, біологія) |
| **Federated Learning** | Client selection — вибір клієнтів, чиї дані максимально різноманітні |
| **Data augmentation planning** | Виявлення «дір» у feature space, де потрібна додаткова аугментація |
| **Continual Learning** | Відбір exemplar set для memory replay — CoreSet = оптимальна пам'ять |

**Ключова особливість:** CoreSet особливо корисний у сценаріях, де **розподіл feature space рівномірний** і немає вираженої boundary — наприклад, regression tasks або коли мета — максимальна generalization, а не мінімальне margin-error.

---

## 5. Якість та практичні характеристики

### Переваги
- **Єдина стратегія з теоретичними гарантіями на generalization error** — математично обґрунтована через k-center approximation
- **Повністю незалежна від ймовірностей моделі** — не чутлива до калібрації, overconfidence або noisy soft labels
- **Стійка до noisy labels** (WS-сценарій): якщо label model дає неправильні pseudo-labels — CoreSet ніяк не страждає, бо дивиться лише на feature space
- **Не потребує gradient computation** — дешевша за BADGE в inference
- **Детермінована** (за фіксованого seed) — легко відтворити

### Недоліки та обмеження

#### Ігнорує невизначеність моделі
CoreSet може обирати приклади з регіонів, де модель вже впевнена — лише тому що вони далеко від labeled set. Наприклад: якщо модель ідеально навчилася на складному регіоні, але слабо покрила «легкий» регіон — CoreSet витрачає бюджет на легкі приклади.

#### Feature space ≠ Label space
Два приклади можуть бути близькими в embedding space але мати різні класи (adversarial examples, ambiguous boundary cases). CoreSet не враховує структуру label space — обирає геометрично далекі точки, незалежно від їхньої предиктивної цінності.

#### Pool Subsampling degradation
При subsampling до 10k (8.3% AGNews) втрачається 91.7% інформації про структуру пулу. Core set може бути «локально оптимальним» у підвибірці, але «субоптимальним» глобально. Це пояснює нестабільні learning curves (видно на plot).

#### Нечутливість до label efficiency
CoreSet не «прискорює» навчання — він забезпечує coverage, але не гарантує, що обрані приклади найефективніші для навчання classifier. При нерівномірному class distribution (AGNews відносно balanced, але все ж) CoreSet може надмірно представляти minority classes.

---

## 6. Результати на наших датасетах

```
Налаштування: budget=300, batch_size=20, initial_seed=20, epochs=40, max_pool=10000, seed=0

              AGNews (4 класи)        IMDb (2 класи)
              AULC    final F1         AULC    final F1
Random        0.7958  0.8318           0.7021  0.7273
CoreSet       0.7764  0.8204  ↓        0.6801  0.7011  ↓
```

**Ключові спостереження:**
1. **CoreSet програє Random на обох датасетах** — AULC нижчий на 0.02 (AGNews) та 0.022 (IMDb)
2. **Нестабільна крива на IMDb** — субоптимальний subsampling + чутливість до seed
3. **Відсутність «дипу» на ранній фазі** (на відміну від BADGE/QBC/BALD) — CoreSet не залежить від якості моделі
4. **Монотонно зростаючий AGNews** — але повільніше за Random, що свідчить про неефективний label acquisition

**Чому CoreSet програє Random тут?**
- MLP + sentence embeddings: feature space вже добре структурований, і Random достатньо ефективно покриває його при бюджеті 300
- Subsampling 10k/120k: втрачається глобальна картина пулу
- IMDb binary: boundary дуже чітка в embedding space, і ближні до boundary точки (які Random може обрати) є інформативнішими ніж далекі геометрично

---

## 7. Порівняння з іншими підходами

### CoreSet vs Uncertainty Sampling
**Фундаментальна відмінність:** Uncertainty дивиться на модель, CoreSet — на дані. У low-budget режимі Uncertainty виграє — модель ще погано знає feature space, і підказки «де невпевнена» ціннішої за «де не покрито». CoreSet виграє, якщо **feature space рівномірний і модель вже добре відкалібрована**.

### CoreSet vs BADGE
BADGE = CoreSet у gradient space + uncertainty weighting. Теоретично BADGE домінує над «чистим» CoreSet, бо gradient space = feature space × uncertainty. Емпірично: BADGE (0.790) > CoreSet (0.776) на AGNews. Однак CoreSet **дешевший** (без gradient computation) і **простіший** у реалізації. При великих batch sizes ($b \geq 50$) різниця між ними зменшується.

### CoreSet vs QBC
QBC обирає приклади, де версійний простір ще не визначений. CoreSet обирає, де feature space ще не покритий. Обидва методи мають проблеми в low-budget режимі, але з різних причин. На наших даних CoreSet стабільніший, ніж QBC (відсутній глибокий дип).

### CoreSet vs BALD
BALD = epistemic uncertainty-focused, CoreSet = coverage-focused. При великому labeled set і хорошій моделі BALD краще ідентифікує найінформативніші точки. CoreSet ніколи не «колапсує» як BALD — він просто «нудно» покриває простір. Для задач, де **recall важливіший за precision** (не пропустити жоден клас) — CoreSet надійніший.

### Резюме: коли CoreSet домінує
| Умова | Результат |
|---|---|
| Feature space рівномірний і добре розподілений | CoreSet ★★★★ |
| Задача regression (а не classification) | CoreSet ★★★★ |
| Континуальне навчання (exemplar selection) | CoreSet ★★★★ |
| High-dimensional structured data (3D, sensor) | CoreSet ★★★★ |
| Нерівномірний клас-дистрибутив, boundary tasks | CoreSet ★★ |
| Low-budget (< 200 labels) | CoreSet ★★ |
| Noisy labels або WS scenario | CoreSet ★★★★ (не залежить від pseudo-labels!) |

### Резюме по всіх 5 методах для нашого сценарію

```
AGNews (4 класи, budget=300):
  Margin ≥ Random ≥ BADGE ≥ CoreSet ≥ QBC >> BALD
  0.807    0.796    0.790    0.776    0.709    0.591

IMDb (2 класи, budget=300):
  Margin≈LeastConf≈Entropy ≥ Random ≈ BADGE ≥ BALD ≥ QBC ≥ CoreSet
  0.705                       0.702    0.704    0.684   0.697   0.680
```

---

> **Висновок викладача:** CoreSet — методологічно найчистіший підхід з точки зору теорії: він вирішує добре сформульовану оптимізаційну задачу (k-center) з доведеними гарантіями. Але «правильна математика» не завжди означає «кращий результат» на практиці. В нашому low-budget сценарії CoreSet поступається простим базелайнам, бо не враховує, що **не всі регіони feature space однаково цінні** для навчання classifier. CoreSet виблискує там, де це припущення виконується: continual learning, 3D data, regression, noisy label scenarios.
