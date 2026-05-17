# День 12: Active Learning — вступ + warm-start vs cold-start

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (День 11, k-means / k-Center):** Чим k-means++ відрізняється від k-Center greedy і яка з цих процедур стоїть за BADGE, а яка — за CoreSet?
2. **З тижня тому (День 06, метрики):** Чому при дисбалансі ~65/25/10 на 3-class IMDb accuracy оманлива, і яка primary-метрика у `weak-al/` замість неї?
3. **З 3 тижнів тому (День -9):** _Курс ще не охопив 3 тижні тому — порожньо._

<details>
<summary>Відповіді</summary>
1. k-means++ — стохастичний smart-seeding: ймовірність обрати точку як новий центр пропорційна квадрату відстані до найближчого вже-обраного центру. k-Center greedy — детерміністичний жадібний: на кожному кроці беремо точку, **максимально віддалену** від уже обраних. BADGE → k-means++ на градієнтних ембедінгах; CoreSet → k-Center greedy на feature-ембедінгах.
2. Random-bias predictor "завжди positive" дає accuracy ≈ 65% не вчившись жодного дня — це baseline, який обходить класифікатор з реальним розумінням minority-класу. Тому primary-метрика — **`f1_macro`**: un-weighted середнє F1 по класах, де minority neutral важить так само, як majority positive.
3. —
</details>

> 🎯 **TL;DR:** Active Learning — парадигма ML, де модель **сама обирає**, які приклади з нерозміченого пулу розмітити наступними, щоб максимізувати приріст якості на одиницю лейблу. Базовий "інтерфейс" — pool-based loop з 5 кроків (train → score → select → query → augment); поза цим існують stream-based, query synthesis, membership query. Окремий технічний вибір — warm-start vs cold-start retraining.

## ✨ Aha-moment
У стандартному supervised learning крива "якість vs кількість даних" — монотонна: більше даних → краща модель. **У Active Learning ця крива зсувається вліво**: ту саму якість можна отримати за **5-10× менше лейблів**, якщо обирати їх "правильно" (uncertainty + diversity). Це не магія — це усвідомлене зміщення вибірки в бік прикладів, де модель ще не знає правильної відповіді. Економія йде не з алгоритмів, а з **selection bias на користь корисних прикладів**.

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти готуєшся до іспиту з історії. У тебе є 1000-сторінковий підручник, але часу — лише на 100 сторінок. Дві стратегії:

- **Пасивне навчання (як стандартний ML):** просто гортаєш книгу від початку до кінця, читаєш перші 100 сторінок. Можливо, там — лише вступ і про доісторичну добу, а в іспиті — XX століття.
- **Active learning:** береш стару контрольну, бачиш, **на яких темах ти помилявся**, відкриваєш підручник саме на цих сторінках. 100 сторінок дадуть у 5 разів кращий результат.

Так само модель: замість того, щоб давати їй випадкові 5000 рецензій, ми **запитуємо в неї**, на яких 5000 вона найбільш не впевнена → саме на цих рецензіях вона і вчиться найкорисніше. Решта 95 000 рецензій залишаються нерозміченими — і вони не потрібні моделі, щоб бути хорошою.

> 💡 **Аналогія:** Активне навчання = персональний репетитор, який стежить за помилками і дає вправи саме на слабкі місця. Пасивне = підручник, який не знає, хто ти.

## 📚 Розгортаємо тему

### Чому це важливо
**Розмітка — найдорожча частина ML-пайплайну.** Один лейбл для медичних рентгенів = $5-20 (radiologist), для юридичних документів = $10-50 (lawyer), для emotional sentiment у LLM-RLHF = $1-3 (crowd). На корпусі у 100K прикладів це $100K-$5M; AL може скоротити це до $10K-500K при тій же якості.

Для PhD-роботи на IMDb це звучить штучно (rating уже є → "симульований оракул"), але **методологія повністю переноситься** на реальні домени, де лейблу нема. Defense-наратив: "ми валідуємо AL на IMDb як на канонічному бенчмарку, де є ground truth, щоб метод був готовий до доменів, де ground truth дорогий".

### Як це працює (intuition)
AL — це **цикл** з 4-5 кроків (детально — у Day 13). На високому рівні:

1. Маємо великий **unlabeled pool** (наприклад, 95K рецензій без лейблів) і малий **labeled pool** (500 розмічених).
2. Тренуємо модель на labeled pool.
3. Модель **скорує** всі приклади з unlabeled pool — рахує "наскільки мені корисно мітити цей приклад?" (uncertainty / diversity / hybrid).
4. Топ-K прикладів (наприклад, K=200) йдуть до **оракула** — людини або симульованої функції (Day 14).
5. Розмічені K прикладів переходять з unlabeled в labeled pool; модель тренується заново. Повтор.

Зупинка — коли (а) витратили `budget` лейблів, (б) accuracy на test set вийшла на плато, або (в) досягли цільового рівня (Day 13 детально).

### Як це працює (формально)

**Типологія AL** (Settles, 2010 survey):

1. **Pool-Based AL** — є великий статичний пул нерозмічених прикладів, з нього вибираємо batch. **Наш випадок** у `weak-al/` і `databricks-final/`.
2. **Stream-Based AL** — приклади приходять по одному (data stream); для кожного відразу рішення "мітити чи пропустити". Підходить для real-time систем (фрод-детекція, модерація соцмереж).
3. **Query Synthesis** — модель сама **генерує** новий приклад (точку у feature-просторі), для якого вона не впевнена. Проблема: згенерований приклад може бути нереалістичним (для NLP — нечитабельний "латинський салат"). Майже не використовується для тексту.
4. **Membership Query** — теж активне запитування, але вибірку розглядаємо як підмножину фіксованого універсуму. Зараз згадується історично; з 1992 (Angluin) переріс у pool-based.

**Формальна постановка pool-based:**

```
Дано:
  L = {(x_1, y_1), ..., (x_n, y_n)}     # початковий labeled pool (seed)
  U = {x_{n+1}, ..., x_{n+m}}            # unlabeled pool
  B = label_budget                        # бюджет (наприклад, 5000)
  K = batch_size                          # розмір батча (наприклад, 200)
  φ = strategy                            # AL-стратегія (Entropy / BADGE / ...)
  oracle: x → y                           # доступ до правильного лейблу

Loop поки |L| - |L_init| < B:
  1. f ← train_model(L)                                  # перетренування
  2. scores ← φ(f, U)                                     # скор для всіх x ∈ U
  3. Q ← top_K(scores)                                    # вибір K прикладів
  4. labels ← oracle(Q)                                   # розмітка
  5. L ← L ∪ {(x, y) for x ∈ Q, y ∈ labels}; U ← U \ Q   # перенос
```

### Warm-start vs cold-start (важливий технічний вибір)

На кроці `f ← train_model(L)` після кожного оновлення `L` стоїть розгалуження:

- **Cold-start (retrain from scratch):** на кожній ітерації ініціалізуємо ваги моделі заново (наприклад, з pretrained-checkpoint DistilBERT) і тренуємо з нуля на `L`. **Дорого**: 22 ітерації × 10-30 хв GPU = 4-11 GPU-год за один експеримент. Але "чисто" — модель не успадковує bias від попередніх ітерацій.
- **Warm-start (fine-tune from previous):** беремо ваги моделі з попередньої ітерації, донавчаємо на оновленому `L` (з малою LR, 1-2 epoch'и). **Швидко**: 1-3 хв замість 10-30. Але **накопичує bias**: модель "пам'ятає" попередній labeled pool і може over-fit на ранніх прикладах, через що uncertainty-сигнал стає менш чутливим до нових прикладів.

**Що використано у `weak-al/`:** cold-start. У `al_loop.py:_train()` на кожній ітерації викликається `train_mlp(...)` зі свіжо ініціалізованим MLP. Перевага — відтворюваність: фіксований `seed` дає бітово однаковий результат при повторному запуску, що критично для статистичного порівняння стратегій (Day 34-35).

**Що використовується у production-AL:** typically warm-start (з періодичним cold-start для "перезавантаження" — наприклад, кожні 5 ітерацій). Для PhD-роботи cold-start — defense-safer вибір: рецензент не зможе сказати "ваші результати залежать від порядку прикладів у warm-start".

**На захисті:** очікуй питання "чому cold-start? чому не warm-start?" — відповідь: "відтворюваність + відсутність накопиченого bias; warm-start був би в 5-7× швидшим, але через accumulated bias порівняння стратегій стало б нечесним, бо BADGE/Entropy/Random акумулюють bias по-різному".

### Типові пастки
- **AL дає 0 виграшу проти Random на малому seed:** так буває, коли seed (500 прикладів) уже досить великий, щоб модель була "пристойна", і будь-яка стратегія (включно з Random) виходить на плато за 1-2 ітерації. Виграш AL виникає в "data-scarce regime" — `|L| ≪ оптимум`.
- **Перетренування з warm-start без cold-start checkpoints** → результат залежить від random seed PyTorch, не лише від AL-strategy. Воду каламутить.
- **"AL завжди працює":** ні. На задачах з низькою noise і ясними class boundaries (наприклад, бінарний XOR) Random ≈ AL. AL виграє там, де є структура, яку модель може explore.
- **Плутати pool-based і stream-based:** на захисті очікуй уточнюючого питання. У нас pool-based бо IMDb — статичний датасет; stream-based — для real-time.
- **Не комітитися до однієї стратегії:** комісія може спитати "ваш main result — це BADGE?" — будь готовий назвати **одну** strategy як "main" і обґрунтувати, чому решта — comparison baselines (Day 27 BADGE).

## 🔑 Ключові факти
- 📌 **Active Learning = модель сама обирає приклади для розмітки** з нерозміченого пулу. Це зменшує потребу в лейблах у 5-10×.
- 📌 **Settles (2010) "Active Learning Literature Survey"** — канонічна оглядова стаття. Якщо рецензент питає "де читати про AL?" — це перша назва.
- 📌 **4 типи AL:** Pool-Based (наш), Stream-Based, Query Synthesis, Membership Query.
- 📌 **Pool-Based AL** — стандарт для NLP/CV, бо є статичні корпуси (IMDb, ImageNet).
- 📌 **5 кроків AL loop:** train → score → select → query → augment (детально Day 13).
- 📌 **Cold-start retraining** у `weak-al/` — кожна ітерація заново. Дорого, але відтворювано і без bias.
- 📌 **Warm-start retraining** — у production AL, ~5-7× швидше; ризик accumulated bias.

## 💻 Покажи в коді
**Файл:** `weak-al/src/weak_al/al_loop.py:1-176` — клас `ALRunner` оркеструє весь AL-цикл.

Ключова сигнатура (рядки 47-73):

```python
class ALRunner:
    def __init__(
        self,
        strategy: BaseStrategy,
        oracle: AutoOracle,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        num_classes: int,
        budget: int = 500,
        batch_size: int = 20,
        initial_seed: int = 20,
        epochs: int = 50,
        seed: int = 0,
    ):
```

Зверни увагу:
- `strategy: BaseStrategy` — pluggable, можна підставити Random, Entropy, BADGE, CoreSet.
- `oracle: AutoOracle` — симульований оракул (Day 14).
- `budget`, `batch_size`, `initial_seed` — три ключові гіперпараметри AL-експерименту.

**Cold-start у `_train()` (рядки 159-167):**
```python
def _train(self, labeled_mask: np.ndarray):
    idx = np.where(labeled_mask)[0]
    return train_mlp(
        self.X_train[idx],
        self.y_train[idx],
        num_classes=self.num_classes,
        epochs=self.epochs,
        seed=self.seed,
    )
```

`train_mlp(...)` створює свіжий MLP, тренує `epochs=50` повних епох. Не повертає старий model — це гарантовано cold-start. У `run()` (рядки 112, 144) `model = self._train(labeled_mask)` викликається на кожній ітерації заново.

## 🧠 Мікро-завдання (10-15 хв)
1. **Завдання 1:** Сформулюй у двох реченнях, чому AL без unlabeled pool — це не AL (а просто supervised learning з selection bias). Запиши, як це формальне обмеження проявляється у `weak-al/`: який атрибут класу `ALRunner` його кодує?
2. **Завдання 2:** Оціни в GPU-годинах, скільки коштує один AL-експеримент на 3 стратегіях × 5 random seeds × 22 ітерації × 15 хв cold-start retraining. Чи влізає це в один день на одній g4dn.xlarge ($0.526/год)?
3. **Завдання 3:** Запропонуй експеримент-аблейшн "cold vs warm" на DistilBERT: якщо warm-start економить 80% часу, але дає -2% F1 на ітерації 10 — який варіант обираєш для PhD-paper'а і чому?

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному senior ML-engineer'у** (~3 хв):
- Що таке Active Learning і чим він відрізняється від звичайного supervised learning.
- Які 4 типи AL існують і чому ми використовуємо саме pool-based.
- У чому компроміс між warm-start і cold-start retraining; який вибраний у твоєму проєкті і чому.

Критерій успіху: пояснення з аналогією іспиту/репетитора, чітке "ось чому AL економить лейбли", і конкретна назва стратегії з `weak-al/al_loop.py`.

## ❓ Самоперевірка
1. Чому AL не вигідний на дуже маленькому unlabeled pool (`|U| ≈ |L|`)?
2. Який тип AL використовується у `weak-al/` і чому саме він?
3. **Намалюй по пам'яті** "коробочки" AL loop (5 блоків) і стрілки між ними. Де у цьому циклі стратегія "вмикається"?
4. У чому ризик warm-start retraining з точки зору defense-наративу?
5. Якщо рецензент питає "де першоджерело AL як парадигми?" — що відповіси?

<details>
<summary>Відповіді</summary>
1. AL вигідний у data-scarce regime: коли `|L|` далеко від плато learning curve. Якщо `|U|` малий — модель швидко "виїдає" весь пул, і AL не встигає продемонструвати виграш над Random.
2. **Pool-Based AL.** IMDb — статичний корпус (50K Stanford або 100K Kaggle), є фіксований unlabeled pool. Stream-based не підходить, бо немає real-time потоку; query synthesis — тому що для тексту згенеровані приклади нечитабельні.
3. Train → Score Pool → Select top-K → Query Oracle → Augment Labeled → (back to Train). **Стратегія вмикається на кроці "Score Pool"**: саме там Entropy / BADGE / CoreSet рахують свій scoring-вектор.
4. Warm-start накопичує bias від ранніх ітерацій; результати залежать не лише від AL-strategy, а й від порядку перетренувань → рецензент може сказати "ваше порівняння BADGE vs Entropy може бути просто артефактом warm-start path-dependency".
5. **Settles, B. (2010) "Active Learning Literature Survey"** — Computer Sciences Technical Report 1648, University of Wisconsin-Madison. Стандартний reference для будь-якого AL-paper'а.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке Active Learning? | Парадигма ML, де модель сама обирає, які приклади з нерозміченого пулу розмітити наступними, щоб максимізувати приріст якості на 1 лейбл. |
| Які 4 типи AL існують? | Pool-Based, Stream-Based, Query Synthesis, Membership Query. |
| Який тип AL у нашому проєкті? | Pool-Based — IMDb статичний корпус з фіксованим unlabeled pool. |
| Канонічна оглядова стаття по AL? | Settles, B. (2010) "Active Learning Literature Survey", CS-TR-1648, Univ. of Wisconsin-Madison. |
| Що таке cold-start retraining? | Кожна ітерація тренується від pretrained-checkpoint з нуля; повільно, але без accumulated bias. |
| Що таке warm-start retraining? | Кожна ітерація — fine-tune з ваг попередньої ітерації; швидко, але накопичує bias. |
| Що з cold/warm обрано в `weak-al/` і чому? | Cold-start — для відтворюваності та чесного порівняння стратегій. |
| 5 кроків Pool-Based AL loop? | Train → Score → Select top-K → Query Oracle → Augment Labeled. |
| Чому AL не магія? | Економія йде з selection bias на користь корисних прикладів — не з нових алгоритмів. |
| Чому query synthesis майже не для NLP? | Згенеровані тексти нечитабельні ("латинський салат") — оракул не зможе мітити. |

## 📖 Ключова література
- **Settles, B. (2010)** "Active Learning Literature Survey" — Computer Sciences Technical Report 1648, University of Wisconsin-Madison. https://burrsettles.com/pub/settles.activelearning.pdf — **обов'язково прочитати розділи 2-3** (типи AL, pool-based formalism).
- **Cohn, D., Atlas, L., & Ladner, R. (1994)** "Improving generalization with active learning" — Machine Learning, 15(2), 201-221. (Один з фундаторних paper'ів; формальна теорія, чому AL працює.)
- **Lewis, D. & Gale, W. (1994)** "A Sequential Algorithm for Training Text Classifiers" — SIGIR. (Перший застосунок uncertainty sampling до NLP; історична цитата.)

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Чому Pool-Based AL, а не Stream-Based? Що зміниться, якщо ви розгорнете цю систему в production з real-time-стрімом?"
   **Як відповідати:** (а) IMDb — статичний канонічний бенчмарк, pool-based — стандарт для NLP-benchmarking; (б) для production-стріму потрібен stream-based AL з threshold-функцією `accept_if_uncertainty > θ`, а не batch top-K; (в) тоді треба буде оцінювати latency per-decision, а не throughput per-batch — інші метрики, інша інженерія; (г) методологія порівняння стратегій залишається тою самою — `f1_macro vs labels_used`.
2. **Питання комісії:** "Cold-start чи warm-start у вашому коді? Як ви обґрунтовуєте вибір?"
   **Як відповідати:** Cold-start (`weak-al/src/weak_al/al_loop.py:_train` створює свіжий MLP щоразу). Обґрунтування — (а) відтворюваність: фіксований `seed` дає бітово однаковий результат; (б) чесне порівняння AL-стратегій: warm-start накопичує bias по-різному для BADGE vs Entropy vs Random, що змішує "strategy-effect" з "path-dependency effect"; (в) GPU-вартість прийнятна для академічного експерименту (~5-10 GPU-год на повний прогон).

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 09 (`09_calibration_uncertainty_quality.md`) — без калібровки uncertainty-стратегії AL не працюють; День 06 (`06_metrics_basics.md`) — `f1_macro` як основна метрика AL-curve; День 01 (`01_intro_sentiment_imdb.md`) — IMDb як домен, у якому розгортаємо AL.
- 🔜 **Розвивається у:** День 13 (`13_pool_based_al_loop.md`) — детальний loop з pseudocode і Mermaid-діаграмою; День 14 (`14_oracle_real_vs_simulated.md`) — оракул як компонент; День 27 (`27_badge_concept.md`) — BADGE як головна стратегія проєкту; Дні 20-26 — конкретні AL-алгоритми, що "вмикаються" на кроці Score.
- 🎓 **PhD-зв'язок:** Day 12 — це "Introduction" розділ paper'а: визначення AL, типологія, перший reference (Settles 2010). Cold-vs-warm — це "Methodology" розділ: обґрунтування технічного вибору, який рецензент відразу заціпиться питанням.
