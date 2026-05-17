# 🎓 Курс активного навчання: 54-денна програма

> Структурований 54-денний курс підготовки до PhD-захисту з теми **Active Learning для класифікації тональності IMDb-рецензій на Databricks**. Кожний день — один файл, побудований за принципами нейропластичності (spaced repetition, active recall, dual coding, generation effect). Курс веде від базової теорії NLP та метрик через ядро AL-стратегій (Uncertainty, QBC, BALD, CoreSet, BADGE), статистичний аналіз та Databricks-інфраструктуру до фінального синтезу PhD-внеску й захисту.

---

## Як цим користуватись

**1 день = 1 файл = 60–90 хв читання + 30 хв активних вправ.** Кожний день має фіксовану структуру: warm-up (recall з попередніх днів), нова теорія, приклади на нашому IMDb-проєкті, активні вправи (self-test, generation), 5–10 flashcards для Anki, посилання на джерела. Це **не пасивний підручник** — без активної частини матеріал не закріпиться у довгостроковій пам'яті.

**Принципи нейропластичності, на яких побудовано курс:**

- **Spaced repetition** — повторюй кожний день через 1, 3, 7, 14, 30 днів після першого читання. Колонки таблиці прогресу нижче саме для цього.
- **Active recall** — після кожного блоку закривай файл і відтворюй ключові ідеї з пам'яті, а не перечитуй.
- **Dual coding** — поєднуй текст з діаграмами/формулами; роби власні скетчі на папері.
- **Generation effect** — формулюй визначення своїми словами, перш ніж дивитися еталонне; пиши код перш ніж читати рішення.
- **Interleaving** — review-дні навмисно змішують теми, щоб мозок будував зв'язки між концепціями.

**Не перестрибуй дні.** Warm-up-блоки кожного дня залежать від попередніх — пропуск зламає ланцюжок recall. Якщо вибили з ритму на 2–3 дні, повернись до останнього прочитаного дня й зроби йому 1d-повтор перед тим, як рухатись далі.

**5 review-днів обов'язкові.** Це дні **8, 19, 31, 42, 52** — вони консолідують попередню фазу через mixed-практику. Пропустити review = втратити 30–40% довгострокового запам'ятовування. Не пропускати, навіть якщо здається, що "і так усе пам'ятаю".

**8 проєктних днів — з кодом.** Це дні **5, 18, 23, 28, 36, 41, 47, 54**. У них ти не просто читаєш, а пишеш/запускаєш код на справжньому датасеті IMDb. Перед проєктним днем переконайся, що середовище (`weak-al/`) працює: `make setup && make test` має проходити.

**Структура щоденного файлу.** Кожний day-файл побудований за єдиним шаблоном — це не випадковість, а спосіб мінімізувати когнітивне навантаження "де щось шукати":

1. **Warm-up (5 хв)** — 2–3 quick-recall питання з попередніх 1–3 днів. Якщо хоч на одне не відповідаєш — повертайся назад, **не йди далі**.
2. **Концепт (20–30 хв)** — ядро дня: визначення, формули, інтуїція, чому це важливо для AL.
3. **Приклад на нашому IMDb-проєкті (15–20 хв)** — як це конкретно проявляється у `weak-al/` або у Databricks-документації проєкту. Це **dual coding**: одна й та сама ідея у двох контекстах.
4. **Активні вправи (30 хв)** — 3–5 завдань: переформулюй визначення, виведи формулу з пам'яті, передбач результат коду, знайди помилку.
5. **Flashcards (5 хв)** — 5–10 нових карток для Anki, відразу клади у `flashcards/all_flashcards.csv`.
6. **Self-test (10 хв)** — 3–5 контрольних питань з ключами в кінці файлу. Якщо <60% — день не зарахований, повертайся до концепту.
7. **Reading + tags (опційно)** — посилання на 1–3 оригінальних джерела для глибини.

### Що знадобиться

**Знання (увійти на курс):**
- Python: впевнено пишеш функції, працюєш з NumPy/pandas, розумієш list/dict comprehensions.
- ML-базис: знаєш різницю між train/val/test, що таке overfitting, як працює gradient descent.
- Лінійна алгебра: вектори, скалярний добуток, базове розуміння матричних операцій.
- Базовий теорвір: випадкова величина, розподіл, очікування. Інтуїтивне розуміння probability достатньо.

**Середовище (для проєктних днів):**
- Python 3.11+, віртуальне оточення `weak-al/` (см. `weak-al/README.md`).
- GPU не обов'язковий, але прискорить дні 04, 25 і всі 🛠 проєктні дні у 3–5 разів.
- Anki desktop (для flashcards) або AnkiMobile/AnkiDroid.
- Текстовий редактор з підтримкою Markdown (VSCode, Obsidian, Typora).

**Не потрібно для входу:**
- Знання Databricks (вивчаємо у фазі 5).
- Знання AL-стратегій (це і є курс).
- Глибока статистика — лише базис, далі курс дає все, що потрібно.

### Як вимірювати прогрес курсу

Раз на тиждень (рекомендую у неділю ввечері) перевір 3 метрики:
1. **% завершених днів** з колонки Статус. Здорова норма: 6–7 ✅ на тиждень. Менше 4 — сигнал, що темп нереалістичний, треба переглянути планування.
2. **% виконаних повторів +1д.** Це найважливіша метрика — без +1д довгострокова пам'ять не формується. Ціль: 95%+.
3. **% self-test ≥60%.** Якщо нижче — повертайся до проблемних днів, **не йди вперед**.

Записуй ці три числа у власний журнал (звичайний текстовий файл або табличка в Notion). Через 4 тижні матимеш об'єктивну картинку — а не суб'єктивне "ну ніби рухаюсь".

---

## Чек-лист прогресу

Перед стартом постав ⬜ → 🟦 (в процесі) → ✅ (завершено) у колонці **Статус**. Дати заповнюй у форматі `YYYY-MM-DD`. Колонки повтору позначай датою, коли реально зробив review-сесію цього дня.

| День | Тема | Тип | Файл | Статус | Дата читання | Повтор +1д | Повтор +3д | Повтор +7д | Повтор +14д | Повтор +30д |
|------|------|-----|------|--------|--------------|------------|------------|------------|-------------|-------------|
| 01 | Sentiment classification + IMDb датасет | Теорія | [`01_intro_sentiment_imdb.md`](01_intro_sentiment_imdb.md) | ⬜ |  |  |  |  |  |  |
| 02 | Tokens, word embeddings | Теорія | [`02_tokens_word_embeddings.md`](02_tokens_word_embeddings.md) | ⬜ |  |  |  |  |  |  |
| 03 | SBERT sentence embeddings | Теорія | [`03_sbert_sentence_embeddings.md`](03_sbert_sentence_embeddings.md) | ⬜ |  |  |  |  |  |  |
| 04 | DistilBERT fine-tuning | Теорія | [`04_distilbert_finetuning.md`](04_distilbert_finetuning.md) | ⬜ |  |  |  |  |  |  |
| 05 | 🛠 ПРОЄКТ: embeddings cache | 🛠 Проєкт | [`05_project_embeddings_cache.md`](05_project_embeddings_cache.md) | ⬜ |  |  |  |  |  |  |
| 06 | Метрики класифікації | Теорія | [`06_metrics_basics.md`](06_metrics_basics.md) | ⬜ |  |  |  |  |  |  |
| 07 | F1-macro, class imbalance | Теорія | [`07_f1_macro_class_imbalance.md`](07_f1_macro_class_imbalance.md) | ⬜ |  |  |  |  |  |  |
| 08 | 🔁 REVIEW-1: Foundations | 🔁 Review | [`08_review_foundations.md`](08_review_foundations.md) | ⬜ |  |  |  |  |  |  |
| 09 | Calibration & uncertainty quality | Теорія | [`09_calibration_uncertainty_quality.md`](09_calibration_uncertainty_quality.md) | ⬜ |  |  |  |  |  |  |
| 10 | Math: entropy, information theory | Теорія | [`10_math_entropy_information.md`](10_math_entropy_information.md) | ⬜ |  |  |  |  |  |  |
| 11 | Math: k-means, k-means++, k-Center | Теорія | [`11_math_kmeans_kcenter.md`](11_math_kmeans_kcenter.md) | ⬜ |  |  |  |  |  |  |
| 12 | Active Learning intro + warm-start | Теорія | [`12_active_learning_intro.md`](12_active_learning_intro.md) | ⬜ |  |  |  |  |  |  |
| 13 | Pool-Based AL loop | Теорія | [`13_pool_based_al_loop.md`](13_pool_based_al_loop.md) | ⬜ |  |  |  |  |  |  |
| 14 | Oracle: real vs simulated | Теорія | [`14_oracle_real_vs_simulated.md`](14_oracle_real_vs_simulated.md) | ⬜ |  |  |  |  |  |  |
| 15 | Strong baselines beyond Random | Теорія | [`15_strong_baselines.md`](15_strong_baselines.md) | ⬜ |  |  |  |  |  |  |
| 16 | Seed selection | Теорія | [`16_seed_selection.md`](16_seed_selection.md) | ⬜ |  |  |  |  |  |  |
| 17 | Seed stratification + imbalance | Теорія | [`17_seed_stratification.md`](17_seed_stratification.md) | ⬜ |  |  |  |  |  |  |
| 18 | 🛠 ПРОЄКТ: Calibrate + baselines | 🛠 Проєкт | [`18_project_calibration_baselines.md`](18_project_calibration_baselines.md) | ⬜ |  |  |  |  |  |  |
| 19 | 🔁 REVIEW-2: AL Intro | 🔁 Review | [`19_review_al_intro.md`](19_review_al_intro.md) | ⬜ |  |  |  |  |  |  |
| 20 | Uncertainty: LC + Margin | Теорія | [`20_uncertainty_lc_margin.md`](20_uncertainty_lc_margin.md) | ⬜ |  |  |  |  |  |  |
| 21 | Uncertainty: Entropy | Теорія | [`21_uncertainty_entropy.md`](21_uncertainty_entropy.md) | ⬜ |  |  |  |  |  |  |
| 22 | Query By Committee | Теорія | [`22_qbc_query_by_committee.md`](22_qbc_query_by_committee.md) | ⬜ |  |  |  |  |  |  |
| 23 | 🛠 ПРОЄКТ: Uncertainty + QBC | 🛠 Проєкт | [`23_project_uncertainty_qbc.md`](23_project_uncertainty_qbc.md) | ⬜ |  |  |  |  |  |  |
| 24 | BALD concept | Теорія | [`24_bald_concept.md`](24_bald_concept.md) | ⬜ |  |  |  |  |  |  |
| 25 | BALD math: MC-Dropout | Теорія | [`25_bald_math_mc_dropout.md`](25_bald_math_mc_dropout.md) | ⬜ |  |  |  |  |  |  |
| 26 | CoreSet: k-Center greedy | Теорія | [`26_coreset_kcenter.md`](26_coreset_kcenter.md) | ⬜ |  |  |  |  |  |  |
| 27 | BADGE concept | Теорія | [`27_badge_concept.md`](27_badge_concept.md) | ⬜ |  |  |  |  |  |  |
| 28 | 🛠 ПРОЄКТ: BADGE deep dive | 🛠 Проєкт | [`28_project_badge_deep.md`](28_project_badge_deep.md) | ⬜ |  |  |  |  |  |  |
| 29 | AL Pitfalls & Failure Modes | Теорія | [`29_al_pitfalls_failure_modes.md`](29_al_pitfalls_failure_modes.md) | ⬜ |  |  |  |  |  |  |
| 30 | AL vs Semi-Supervised Learning | Теорія | [`30_al_vs_ssl.md`](30_al_vs_ssl.md) | ⬜ |  |  |  |  |  |  |
| 31 | 🔁 REVIEW-3: AL Strategies | 🔁 Review | [`31_review_al_strategies.md`](31_review_al_strategies.md) | ⬜ |  |  |  |  |  |  |
| 32 | Learning curves + AULC | Теорія | [`32_learning_curves_aulc.md`](32_learning_curves_aulc.md) | ⬜ |  |  |  |  |  |  |
| 33 | Label efficiency | Теорія | [`33_label_efficiency.md`](33_label_efficiency.md) | ⬜ |  |  |  |  |  |  |
| 34 | Bootstrap confidence intervals | Теорія | [`34_bootstrap_ci.md`](34_bootstrap_ci.md) | ⬜ |  |  |  |  |  |  |
| 35 | Paired t-test + multiple comparisons | Теорія | [`35_paired_t_test.md`](35_paired_t_test.md) | ⬜ |  |  |  |  |  |  |
| 36 | 🛠 ПРОЄКТ: comparison analysis | 🛠 Проєкт | [`36_project_comparison_analysis.md`](36_project_comparison_analysis.md) | ⬜ |  |  |  |  |  |  |
| 37 | Medallion architecture | Теорія | [`37_medallion_architecture.md`](37_medallion_architecture.md) | ⬜ |  |  |  |  |  |  |
| 38 | Delta Lake: ACID + Time Travel | Теорія | [`38_delta_lake.md`](38_delta_lake.md) | ⬜ |  |  |  |  |  |  |
| 39 | Unity Catalog | Теорія | [`39_unity_catalog.md`](39_unity_catalog.md) | ⬜ |  |  |  |  |  |  |
| 40 | Auto Loader: incremental ingestion | Теорія | [`40_auto_loader.md`](40_auto_loader.md) | ⬜ |  |  |  |  |  |  |
| 41 | 🛠 ПРОЄКТ: UC schema deep dive | 🛠 Проєкт | [`41_project_uc_schema.md`](41_project_uc_schema.md) | ⬜ |  |  |  |  |  |  |
| 42 | 🔁 REVIEW-4: Stats + Databricks early | 🔁 Review | [`42_review_stats_databricks.md`](42_review_stats_databricks.md) | ⬜ |  |  |  |  |  |  |
| 43 | Feature Store | Теорія | [`43_feature_store.md`](43_feature_store.md) | ⬜ |  |  |  |  |  |  |
| 44 | MLflow | Теорія | [`44_mlflow.md`](44_mlflow.md) | ⬜ |  |  |  |  |  |  |
| 45 | Databricks Workflows | Теорія | [`45_databricks_workflows.md`](45_databricks_workflows.md) | ⬜ |  |  |  |  |  |  |
| 46 | Cluster configs: GPU vs CPU | Теорія | [`46_cluster_configs.md`](46_cluster_configs.md) | ⬜ |  |  |  |  |  |  |
| 47 | 🛠 ПРОЄКТ: Cost & reproducibility | 🛠 Проєкт | [`47_project_cost_repro.md`](47_project_cost_repro.md) | ⬜ |  |  |  |  |  |  |
| 48 | Modern AL frontiers (LLM oracles) | Теорія | [`48_modern_al_frontiers.md`](48_modern_al_frontiers.md) | ⬜ |  |  |  |  |  |  |
| 49 | PhD contribution | Теорія | [`49_phd_contribution.md`](49_phd_contribution.md) | ⬜ |  |  |  |  |  |  |
| 50 | Paper statistical presentation | Теорія | [`50_paper_stats_presentation.md`](50_paper_stats_presentation.md) | ⬜ |  |  |  |  |  |  |
| 51 | Reproducibility deep PyTorch | Теорія | [`51_reproducibility_pytorch.md`](51_reproducibility_pytorch.md) | ⬜ |  |  |  |  |  |  |
| 52 | 🔁 REVIEW-5: Pre-defense | 🔁 Review | [`52_review_pre_defense.md`](52_review_pre_defense.md) | ⬜ |  |  |  |  |  |  |
| 53 | Defense Q&A | Теорія | [`53_defense_qa.md`](53_defense_qa.md) | ⬜ |  |  |  |  |  |  |
| 54 | 🛠 ФІНАЛ: Master flashcards | 🛠 Проєкт | [`54_project_master_review.md`](54_project_master_review.md) | ⬜ |  |  |  |  |  |  |

---

## 🔁 Spaced Repetition Schedule

Колонки **Повтор +1д / +3д / +7д / +14д / +30д** — ядро довгострокового запам'ятовування. Без них курс перетвориться на одноразове читання: через 2 тижні ти забудеш 70–80% матеріалу (крива Еббінгауза). Із грамотним spaced repetition — пам'ятатимеш 80–90% навіть через місяці.

**Як використовувати таблицю прогресу:**

1. **Після читання дня N** — постав ✅ у колонці Статус і запиши сьогоднішню дату в "Дата читання". Це твоя точка відліку для всіх майбутніх повторів цього дня.
2. **Через 1 день (наступний день курсу).** Перед тим, як читати новий день — швидкий 5-хвилинний прогон 🔴 (важких) flashcards учорашнього дня. Просто прочитати назву карти й спробувати відтворити з пам'яті. Тоді постав дату в колонку "Повтор +1д".
3. **Через 3 дні.** Перегортаєш усі flashcards цього дня (зазвичай 5–10 карт), пишеш короткий summary з пам'яті: "що нового я тут вивчив?" — 3–5 рядків. Постав дату в "+3д".
4. **Через 7 днів.** Active recall з закритим файлом: відкрий лише заголовки секцій і спробуй відтворити основну ідею кожної. Звіряйся з оригіналом — позначай помилки. Постав дату в "+7д".
5. **Через 14 днів.** Mixed practice: візьми день N і ще 1–2 випадкові попередні дні, перемішай їхні картки в одному prep-sets і пройди разом. Це interleaving — мозок будує крос-теми зв'язки. Постав дату в "+14д".
6. **Через 30 днів.** Фінальна consolidation: спробуй пояснити тему вголос за 2 хвилини, ніби читаєш лекцію молодшому колезі (Feynman technique). Якщо застряг — це сигнал повернутися до day-файлу. Постав дату в "+30д".

**5 review-днів — окремі consolidation сесії.** Дні **8, 19, 31, 42, 52** не вкладаються в звичайний spaced-pattern: це повноцінні 90-хвилинні mixed-practice сесії, які перетягують матеріал попередньої фази в довгострокову пам'ять через тести, концепт-мапи й порівняльні таблиці. Їх не можна замінити "просто переглянути flashcards" — вони обов'язкові.

**Якщо пропустив повтор на 1–2 дні** — зроби його пізніше тим самим днем, нічого не зміщуючи далі. **Якщо пропустив >3 дні** — повтор стартує з кроку +3д знову (вважай, що timer перезапустився).

### Приклад тижневого планування

Якщо стартуєш день 01 у понеділок, ось як виглядає перший тиждень. Зверни увагу: кожна щоденна сесія = новий день + кілька коротких повторів попередніх. Це і є spaced repetition у щоденному вигляді.

| Календарна дата | Новий день | Повтор +1д | Повтор +3д | Повтор +7д | Загальний час |
|-----------------|-----------|------------|------------|------------|---------------|
| Пн (день 1)     | 01        | —          | —          | —          | 90 хв         |
| Вт (день 2)     | 02        | 01         | —          | —          | 95 хв         |
| Ср (день 3)     | 03        | 02         | —          | —          | 95 хв         |
| Чт (день 4)     | 04        | 03         | 01         | —          | 110 хв        |
| Пт (день 5) 🛠  | 05        | 04         | 02         | —          | 180 хв        |
| Сб (день 6)     | 06        | 05         | 03         | —          | 110 хв        |
| Нд (день 7)     | 07        | 06         | 04         | 01         | 120 хв        |
| Пн (день 8) 🔁  | 08 review | 07         | 05         | 02         | 120 хв        |

**Правило великого пальця:** ніколи не накопичуй більше ніж 2 нерозіграні повтори. Якщо бачиш у таблиці прогресу день з порожньою колонкою "+1д" через 3+ дні після читання — зроби спершу його, а тільки потім читай новий матеріал.

### Що робити з 🔴 / 🟡 / 🟢 картками

У flashcards-файлах ти зустрінеш позначки складності:
- 🟢 — easy, повторюй на +1д і +7д, далі можна пропускати
- 🟡 — medium, стандартний цикл +1д / +3д / +7д / +14д / +30д
- 🔴 — hard, додай ще +2д та +5д проміжні повтори

Цей розподіл здобувається не за змістом картки, а за **твоєю реакцією**: якщо при першому повторі відтворив за <5с — це 🟢; якщо застряг більше ніж на 15с або помилився — 🔴. Перепозначай картки після кожного повтору: ціль — щоб через 30 днів 80%+ карт стали 🟢.

---

## Карта курсу

Курс ділиться на **6 фаз**. Кожна фаза має свій фокус, накопичує специфічну "м'язову пам'ять" і завершується review-днем.

### Фаза 1: Foundations (дні 01–08)

**Фокус:** NLP-базис, sentiment-задача, ембеддінги, метрики. Звідки беремо ground truth, як рахуємо accuracy/F1.

- Дні 01–04: домен + ембеддінги ([`01`](01_intro_sentiment_imdb.md), [`02`](02_tokens_word_embeddings.md), [`03`](03_sbert_sentence_embeddings.md), [`04`](04_distilbert_finetuning.md))
- День 05: 🛠 практика з embeddings cache ([`05`](05_project_embeddings_cache.md))
- Дні 06–07: метрики + class imbalance ([`06`](06_metrics_basics.md), [`07`](07_f1_macro_class_imbalance.md))
- День 08: 🔁 REVIEW-1 ([`08`](08_review_foundations.md))

### Фаза 2: Math + Calibration (дні 09–11)

**Фокус:** Математична основа AL — теорія інформації, ентропія, кластеризація. Calibration — чому "probability 0.9" моделі ≠ ймовірність 0.9.

- День 09: calibration ([`09`](09_calibration_uncertainty_quality.md))
- Дні 10–11: математика — ентропія, k-Center ([`10`](10_math_entropy_information.md), [`11`](11_math_kmeans_kcenter.md))

### Фаза 3: AL Intro (дні 12–19)

**Фокус:** Що таке Active Learning, як виглядає pool-based loop, oracle, baselines, як обирати seed.

- Дні 12–14: концепти AL ([`12`](12_active_learning_intro.md), [`13`](13_pool_based_al_loop.md), [`14`](14_oracle_real_vs_simulated.md))
- Дні 15–17: baselines + seed selection ([`15`](15_strong_baselines.md), [`16`](16_seed_selection.md), [`17`](17_seed_stratification.md))
- День 18: 🛠 calibration + baselines на коді ([`18`](18_project_calibration_baselines.md))
- День 19: 🔁 REVIEW-2 ([`19`](19_review_al_intro.md))

### Фаза 4: AL Strategies (дні 20–31)

**Фокус:** Ядро курсу — конкретні AL-алгоритми (Uncertainty, QBC, BALD, CoreSet, BADGE). Що, коли і чому ламається.

- Дні 20–22: uncertainty + QBC ([`20`](20_uncertainty_lc_margin.md), [`21`](21_uncertainty_entropy.md), [`22`](22_qbc_query_by_committee.md))
- День 23: 🛠 uncertainty + QBC ([`23`](23_project_uncertainty_qbc.md))
- Дні 24–27: BALD, CoreSet, BADGE ([`24`](24_bald_concept.md), [`25`](25_bald_math_mc_dropout.md), [`26`](26_coreset_kcenter.md), [`27`](27_badge_concept.md))
- День 28: 🛠 BADGE deep dive ([`28`](28_project_badge_deep.md))
- Дні 29–30: pitfalls + AL vs SSL ([`29`](29_al_pitfalls_failure_modes.md), [`30`](30_al_vs_ssl.md))
- День 31: 🔁 REVIEW-3 ([`31`](31_review_al_strategies.md))

### Фаза 5: Stats + Databricks (дні 32–42)

**Фокус:** Як рахувати, чи реально BADGE кращий за Random (а не випадковість). Databricks-стек: medallion, Delta, Unity Catalog, Auto Loader.

- Дні 32–35: статистика — learning curves, AULC, bootstrap, t-test ([`32`](32_learning_curves_aulc.md), [`33`](33_label_efficiency.md), [`34`](34_bootstrap_ci.md), [`35`](35_paired_t_test.md))
- День 36: 🛠 comparison analysis ([`36`](36_project_comparison_analysis.md))
- Дні 37–40: Databricks ([`37`](37_medallion_architecture.md), [`38`](38_delta_lake.md), [`39`](39_unity_catalog.md), [`40`](40_auto_loader.md))
- День 41: 🛠 UC schema ([`41`](41_project_uc_schema.md))
- День 42: 🔁 REVIEW-4 ([`42`](42_review_stats_databricks.md))

### Фаза 6: Databricks ML + PhD synthesis (дні 43–54)

**Фокус:** Feature Store, MLflow, Workflows, кластерні конфіги, вартість і відтворюваність. Фронтири AL (LLM-оракули). Підготовка до захисту.

- Дні 43–46: Databricks ML ([`43`](43_feature_store.md), [`44`](44_mlflow.md), [`45`](45_databricks_workflows.md), [`46`](46_cluster_configs.md))
- День 47: 🛠 cost & repro ([`47`](47_project_cost_repro.md))
- Дні 48–51: PhD-фронтири, contribution, презентація, repro ([`48`](48_modern_al_frontiers.md), [`49`](49_phd_contribution.md), [`50`](50_paper_stats_presentation.md), [`51`](51_reproducibility_pytorch.md))
- День 52: 🔁 REVIEW-5 ([`52`](52_review_pre_defense.md))
- День 53: Defense Q&A ([`53`](53_defense_qa.md))
- День 54: 🛠 ФІНАЛ — master flashcards ([`54`](54_project_master_review.md))

---

## Зв'язок з матеріалами проєкту

Курс не існує в вакуумі — він прямо посилається на конкретні проєктні артефакти. Тримай ці посилання під рукою; вони активно використовуються у warm-up та exercises:

| Артефакт | Шлях | Де вживається |
|----------|------|---------------|
| Databricks архітектура | `databricks-final/02_architecture.md` | Дні 37–47 (Phase 5–6) |
| AL стратегії проєкту | `databricks-final/04_active-learning-strategy.md` | Дні 12–31 (Phase 3–4) |
| Unity Catalog схема | `databricks-final/03_unity-catalog-design.md` | Дні 39, 41 |
| Модель + гіперпараметри | `databricks-final/05_model-config.md` | Дні 04, 18 |
| Статистика для paper | `databricks-final/09_statistical-analysis.md` | Дні 32–36, 50 |
| Cost + repro | `databricks-final/10_cost-and-reproducibility.md` | Дні 47, 51 |
| AL implementation код | `weak-al/src/weak_al/al_strategies/` | Дні 20–28 (🛠 дні) |
| Oracle implementation | `weak-al/src/weak_al/oracle/` | День 14, 18 |
| README по стратегіях | `weak-al/notebooks/README_*.md` | Phase 4 (Dive deeper) |

Не намагайся прочитати ці файли заздалегідь — курс водить тебе ними у правильному порядку.

---

## 🃏 Flashcards

Усі картки курсу збираються у єдиний CSV-файл, готовий до імпорту в Anki: [`flashcards/all_flashcards.csv`](flashcards/all_flashcards.csv) (буде створено в процесі проходження курсу).

**Як імпортувати в Anki:**

1. Створи у Anki новий deck з назвою `PhD :: Active Learning`.
2. File → Import → обери `all_flashcards.csv`. Тип нотатки: **Basic (and reversed card)**.
3. **Fields mapping:** `Field 1 → Front`, `Field 2 → Back`, `Field 3 → Tags`. Розділювач: кома, поле для лапок — `"`.
4. Постав галочку "Allow HTML in fields" (для формул і списків).
5. Тегування: автоматично використовуй теги виду `day-NN`, `phase-foundations`, `difficulty-easy/medium/hard`. Це дозволить фільтрувати повтор по фазах.

Рекомендований режим Anki: **20 нових карток на день, 200 повторів максимум** — більше призведе до burnout.

---

## 📖 Зведений reading-list

Автоматично агрегований з секцій `📖 Ключова література` усіх денних файлів. **121 унікальна позиція**, відсортована **хронологічно за спаданням** (новіше — спершу). Колонка `Згадується у Днях` дозволяє швидко перейти до контексту, в якому стаття використовується.

> **Як цим користуватись:** під час підготовки до захисту читай у двох прохідках. Перша — **canon** (Settles 2010, Houlsby 2011, Sener & Savarese 2018, Ash 2020, Gal & Ghahramani 2016, Armbrust 2020, Reimers 2019, Sanh 2019) — це must-cite базис. Друга — frontier 2021–2024 (Margatina, Munjal, Bansal & Sharma) для позиціонування твоєї novelty. Решта — лише за потреби defense-question lookup.

- **[2024]** Databricks "Auto Loader Documentation". Згадується у Днях: 40
- **[2024]** Yuan, M. et al. "BADGE-Plus: Combining Gradient Diversity with Contrastive Uncertainty for Text Active Learning" — NeurIPS Workshop 2024. State-of-the-art text AL. Згадується у Днях: 48
- **[2024]** Databricks "Cluster Configuration Best Practices". Згадується у Днях: 46
- **[2024]** Apache Airflow "Concepts: DAGs" — порівняти підходи. Згадується у Днях: 45
- **[2024]** Databricks "Delta Lake documentation". Згадується у Днях: 38
- **[2024]** AWS "EC2 Instance Types: G family vs M family" — comparison docs. Згадується у Днях: 46
- **[2024]** Databricks "Feature Engineering on Databricks" — офіційна документація. Згадується у Днях: 43
- **[2024]** Bansal & Sharma "Large Language Models as Annotators: Enhancing Generalization of NLP Models at Minimum Cost" — NAACL 2024. Central paper — LLM-as-oracle. Згадується у Днях: 48, 53
- **[2024]** Databricks "MLflow Documentation". Згадується у Днях: 44
- **[2024]** Databricks "Unity Catalog Documentation". Згадується у Днях: 39
- **[2024]** Databricks "Workflows Documentation". Згадується у Днях: 45
- **[2023]** Margatina, K. et al. "Active Learning Principles for In-Context Learning with Large Language Models" — EMNLP Findings 2023. Prompt-AL methodology. Згадується у Днях: 48, 53
- **[2023]** Kirsch "Black-Box Batch Active Learning" — arXiv:2306.06351. Розширення BADGE на model-agnostic setting. Згадується у Днях: 27
- **[2023]** Armbrust, M. et al. "Building the Lakehouse Architecture with Databricks" — Databricks whitepaper. Контекст UC у lakehouse. Згадується у Днях: 39
- **[2023]** Google Cloud "Composer vs Workflow Patterns" — orchestration tradeoffs comparison. Згадується у Днях: 45
- **[2023]** Databricks "Delta Live Tables Documentation". Згадується у Днях: 40
- **[2022]** Data Mesh principles (Dehghani) "Data Mesh: Delivering Data-Driven Value at Scale" — O'Reilly. Concept domain-oriented decentralisation; UC дозволяє реалізувати через окремі catalog-и на domain. Згадується у Днях: 39
- **[2022]** Hopsworks Team "Feature Stores for ML" — Hopsworks book, comprehensive feature store design patterns. Згадується у Днях: 43
- **[2022]** Armbrust, M. et al. "Photon: A Fast Query Engine for Lakehouse Systems" — SIGMOD. Як Photon engine оптимізує Delta queries. Згадується у Днях: 38
- **[2022]** Schröder & Niekler "small-text: Active Learning for Text Classification in Python" — EACL System Demonstrations. Найближчий precedent System contribution. Згадується у Днях: 49, 53
- **[2022]** Reis, F. et al. "The MLOps Feature Store Reference Architecture" — Apply Conf'22. Згадується у Днях: 43
- **[2022]** Munjal et al. "Towards Robust and Reproducible Active Learning Using Neural Networks" — CVPR. Argues для bootstrap CI як **необхідного** practice у AL. Згадується у Днях: 32, 34
- **[2022]** Databricks "What is the Medallion Architecture?" — офіційний whitepaper. Згадується у Днях: 37
- **[2021]** Ren, P., Xiao, Y., Chang, X., et al. "A Survey of Deep Active Learning" — ACM Computing Surveys, vol. 54. Згадується у Днях: 13
- **[2021]** Prabhu, V., et al. "Active Domain Adaptation via Clustering Uncertainty-weighted Embeddings" — ICCV. CLUE. Згадується у Днях: 30
- **[2021]** Margatina, K. et al. "Active Learning by Acquiring Contrastive Examples" — EMNLP 2021. Contrastive AL (CAL). Згадується у Днях: 48, 53
- **[2021]** Munro, M. R., Ramesh, A., et al. "An Empirical Comparison of Active Learning Strategies in Modern NLP" — arXiv. Cold-start failure analysis. Згадується у Днях: 29
- **[2021]** Inmon & Levins "Building the Data Lakehouse" — Technics Publications. Першоджерело "lakehouse" концепції; Medallion — її практична реалізація. Згадується у Днях: 37
- **[2021]** Pham et al. "Consistency-based Semi-supervised Active Learning" — IEEE TNNLS. CSAL. Згадується у Днях: 30
- **[2021]** Beck et al. "Effective Evaluation of Deep Active Learning on Image Classification Tasks" — arXiv:2106.15324. Critiques LE при unrealistic τ; рекомендує mehrere targets. Згадується у Днях: 33, 34
- **[2021]** Pineau, J. et al. "Improving Reproducibility in Machine Learning Research" — JMLR. Reviewer-side viewpoint. Згадується у Днях: 51
- **[2021]** Zaharia, M. et al. "Lakehouse: A New Generation of Open Platforms that Unify Data Warehousing and Advanced Analytics" — CIDR. Концептуальне обґрунтування. Згадується у Днях: 37, 38
- **[2020]** Aggarwal, U., et al. "Active Learning for Imbalanced Datasets" — WACV. Огляд інструментів, схожих на наш batch-balancing. Згадується у Днях: 17
- **[2020]** Yuan et al. "Cold-Start Active Learning Through Self-Supervised Language Modeling" — EMNLP. Згадується у Днях: 16
- **[2020]** Ash et al. "Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds" — ICLR. BADGE original. **Cite explicit для differentiation**. Згадується у Днях: 11, 27, 33, 49, 53
- **[2020]** Armbrust, M. et al. "Delta Lake: High-Performance ACID Table Storage Over Cloud Object Stores" — VLDB. Технічна основа Delta + Medallion. Згадується у Днях: 37, 38
- **[2020]** Beam "Designing Data-Intensive Workflows" — workflow patterns book. Згадується у Днях: 45
- **[2020]** Chen, A. et al. "Developments in MLflow: A System to Accelerate the Machine Learning Lifecycle" — DEEM'20 workshop, ACM. Згадується у Днях: 44
- **[2020]** Sohn et al. "FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence" — NeurIPS. **SOTA SSL** для image classification. Згадується у Днях: 30
- **[2020]** Brown, T., et al. "Language Models are Few-Shot Learners" — для zero-shot LLM baseline як концепту. Згадується у Днях: 15, 48
- **[2020]** Damji, J. et al. "Learning Spark, 2nd Edition" — O'Reilly. Глава 8 (Structured Streaming), фундамент Auto Loader. Згадується у Днях: 40
- **[2020]** Wang, W. et al. "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression" — NeurIPS. Згадується у Днях: 3
- **[2020]** Wolf, T. et al. "Transformers: State-of-the-Art Natural Language Processing" — original DistilBERT paper, compute requirements. Згадується у Днях: 46
- **[2020]** Barbieri, F., et al. "TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification" — EMNLP Findings. Згадується у Днях: 15
- **[2019]** Kirsch et al. "BatchBALD: Efficient and Diverse Batch Acquisition for Deep Bayesian Active Learning" — NeurIPS. Batch-extension BALD з submodular greedy. Згадується у Днях: 24, 25
- **[2019]** Sun, Y. et al. "BERT Inference Acceleration" — empirical CPU vs GPU benchmarks. Згадується у Днях: 46
- **[2019]** Devlin et al. "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" — NAACL (секції про WordPiece). Згадується у Днях: 2, 4
- **[2019]** Sanh et al. "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter" — NeurIPS Workshop 2019. Наш fine-tune baseline. Згадується у Днях: 4, 15, 48
- **[2019]** Wilke "Fundamentals of Data Visualization" — O'Reilly. **Must-read** для AL paper figures. Згадується у Днях: 50
- **[2019]** Berthelot et al. "MixMatch: A Holistic Approach to Semi-Supervised Learning" — NeurIPS. Попередник FixMatch. Згадується у Днях: 30
- **[2019]** Lowell et al. "Practical Obstacles to Deploying Active Learning" — EMNLP. AL reproducibility crisis, на яку відповідає твоя Contribution 4. Згадується у Днях: 29, 49, 51, 53
- **[2019]** Paszke, A. et al. "PyTorch: An Imperative Style, High-Performance Deep Learning Library" — NeurIPS. Original PyTorch paper. Згадується у Днях: 51, 53
- **[2019]** Charoenphakdee, N., et al. "Robust Active Learning under Label Noise" — для noisy oracle ablation. Згадується у Днях: 14
- **[2019]** Reimers et al. "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks" — EMNLP. Згадується у Днях: 3, 15
- **[2019]** Forde & Paganini "The Scientific Method in the Science of Machine Learning" — ICLR Debugging ML Workshop. Reproducibility crisis у ML. Згадується у Днях: 29
- **[2018]** Schema Registry pattern (Confluent). Згадується у Днях: 40
- **[2018]** Buda et al. "A systematic study of the class imbalance problem in convolutional neural networks" — Neural Networks. Згадується у Днях: 17
- **[2018]** Zaharia, M. et al. "Accelerating the Machine Learning Lifecycle with MLflow" — IEEE Data Engineering Bulletin. Першоджерело. Згадується у Днях: 44
- **[2018]** Sener & Savarese "Active Learning for Convolutional Neural Networks: A Core-Set Approach" — ICLR. **Першоджерело** CoreSet AL. Згадується у Днях: 11, 13, 16, 26, 27, 53
- **[2018]** Hutson "Artificial intelligence faces reproducibility crisis" — Science. Generally на reproducibility crisis у ML. Згадується у Днях: 51
- **[2018]** Yang & Loog "Benchmark and Survey of Automated Machine Learning Frameworks" — JAIR. Defends AULC vs single-point comparisons. Згадується у Днях: 32
- **[2018]** Oliver et al. "Realistic Evaluation of Deep Semi-Supervised Learning Algorithms" — NeurIPS. **Reproducibility audit** SSL. Згадується у Днях: 30
- **[2017]** Geifman & El-Yaniv "Deep Active Learning over the Long Tail" — arXiv:1711.00941. Аналіз CoreSet на long-tail datasets. Згадується у Днях: 26
- **[2017]** Gal et al. "Deep Bayesian Active Learning with Image Data" — ICML. Конкретні гіперпараметри (T=20, p=0.3) для CNN. Згадується у Днях: 24, 25
- **[2017]** Uber Engineering "Michelangelo: Uber's Machine Learning Platform" — перший industrial feature store; концепція. Згадується у Днях: 43
- **[2017]** Guo et al. "On Calibration of Modern Neural Networks" — ICML. Calibration (Q11). Згадується у Днях: 9, 53
- **[2016]** Gal & Ghahramani "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning" — ICML. Обґрунтування MC-Dropout. Згадується у Днях: 24, 25
- **[2016]** Wickham "ggplot2: Elegant Graphics for Data Analysis" — Springer. Foundational grammar of graphics. Згадується у Днях: 50
- **[2016]** Sennrich et al. "Neural Machine Translation of Rare Words with Subword Units" — ACL. (BPE). Згадується у Днях: 2
- **[2015]** Hinton et al. "Distilling the Knowledge in a Neural Network" — NeurIPS Workshop. Згадується у Днях: 4
- **[2015]** Sculley, D. et al. "Hidden Technical Debt in Machine Learning Systems" — NeurIPS. Чому без MLflow ML pipeline скочується у chaos. Згадується у Днях: 44
- **[2014]** Krempl, G., et al. "Active Learning in Cost-sensitive Environments" — Statistical Analysis and Data Mining. Cost-sensitive AL як спосіб боротьби з імбалансом. Згадується у Днях: 17
- **[2014]** Kremer et al. "Active Learning with Support Vector Machines" — WIREs Data Mining. Reviews LE for SVM-based AL. Згадується у Днях: 33
- **[2013]** Mikolov et al. "Efficient Estimation of Word Representations in Vector Space" — ICLR. (Word2Vec). Згадується у Днях: 2
- **[2012]** Hofmann, H. et al. "Letter-Value Plots: Boxplots for Large Data" — for replacing means+CI в large-scale comparisons. Згадується у Днях: 50
- **[2011]** Houlsby et al. "Bayesian Active Learning for Classification and Preference Learning" — arXiv:1112.5745. Першоджерело BALD. Згадується у Днях: 24, 25
- **[2011]** Powers "Evaluation: From Precision, Recall and F-Measure to ROC, Informedness, Markedness & Correlation" — Journal of Machine Learning Technologies. Згадується у Днях: 6
- **[2011]** Maas et al. "Learning Word Vectors for Sentiment Analysis" — ACL. Першоджерело IMDb-бенчмарку. Згадується у Днях: 1, 14, 15
- **[2010]** Settles "Active Learning Literature Survey" — Tech. Report CS-TR-1648, University of Wisconsin-Madison. **Каноничний survey AL** — обов'язковий must-cite. Згадується у Днях: 7, 12, 13, 14, 20, 21, 32, 33, 49, 53
- **[2010]** Cawley & Talbot "On Over-fitting in Model Selection and Subsequent Selection Bias" — JMLR. Publication bias у ML benchmarks. Згадується у Днях: 29
- **[2009]** Beygelzimer et al. "Importance Weighted Active Learning" — ICML. Згадується у Днях: 14
- **[2009]** He et al. "Learning from Imbalanced Data" — IEEE Transactions on Knowledge and Data Engineering. Згадується у Днях: 7, 17
- **[2009]** Joshi et al. "Multi-Class Active Learning for Image Classification" — CVPR. Порівняння Entropy, Margin, LC на multi-class. Згадується у Днях: 21
- **[2008]** García & Herrera "An Extension on Statistical Comparisons of Classifiers over Multiple Data Sets for All Pairwise Comparisons" — JMLR. Practical guidance для AL/ML. Згадується у Днях: 35
- **[2008]** Sheng et al. "Get Another Label? Improving Data Quality and Data Mining Using Multiple, Noisy Labelers" — KDD. Noisy oracle effect. Згадується у Днях: 29
- **[2008]** Pang et al. "Opinion mining and sentiment analysis" — Foundations and Trends in Information Retrieval. Згадується у Днях: 1
- **[2007]** Arthur & Vassilvitskii "k-means++: The Advantages of Careful Seeding" — SODA. Approximation guarantee. Згадується у Днях: 11, 16, 27
- **[2007]** Hunter "Matplotlib: A 2D Graphics Environment" — Computing in Science & Engineering. Library reference. Згадується у Днях: 50
- **[2006]** Balcan et al. "Agnostic Active Learning" — ICML. Convergence guarantees для uncertainty sampling на лінійних моделях. Згадується у Днях: 20
- **[2006]** Cover & Thomas "Elements of Information Theory" — Wiley. Розділи 2 і 8 — ентропія, mutual information. Згадується у Днях: 10
- **[2006]** Demšar "Statistical Comparisons of Classifiers over Multiple Data Sets" — JMLR. Stand-de-facto reference для multiple ML comparisons. Згадується у Днях: 35
- **[2005]** Niculescu-Mizil & Caruana "Predicting Good Probabilities With Supervised Learning" — ICML. Порівняння Platt, isotonic regression. Згадується у Днях: 9
- **[2003]** MacKay "Information Theory, Inference, and Learning Algorithms" — Cambridge University Press. Згадується у Днях: 10
- **[2003]** Booth, W. C. et al. "The Craft of Research" — University of Chicago Press. Каркас contribution framing для thesis writing. Згадується у Днях: 49
- **[2002]** Chawla, N. V. et al. "SMOTE: Synthetic Minority Over-sampling Technique" — JAIR. Згадується у Днях: 7
- **[2001]** Scheffer et al. "Active Hidden Markov Models for Information Extraction" — IDA. Перша формалізація Margin Sampling. Згадується у Днях: 20
- **[2001]** Tufte "The Visual Display of Quantitative Information" — Graphics Press. Classical — "data-ink ratio" principle. Згадується у Днях: 50
- **[1999]** Platt "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods" — Advances in Large Margin Classifiers. Першоджерело Platt scaling. Згадується у Днях: 9
- **[1998]** McCallum & Nigam "Employing EM and Pool-Based Active Learning for Text Classification" — ICML. QBC + EM для text classification. Згадується у Днях: 22
- **[1997]** Freund et al. "Selective Sampling Using the Query by Committee Algorithm" — Machine Learning 28(2). Доведення exponential speedup в PAC-learning framework. Згадується у Днях: 22
- **[1996]** DiCiccio & Efron "Bootstrap Confidence Intervals" — Statistical Science. BCa derivation. Згадується у Днях: 34
- **[1996]** Cremmins "The Art of Abstracting" — Information Resources Press. Класична робота про abstract structure (наш Headline Result). Згадується у Днях: 49
- **[1995]** Benjamini & Hochberg "Controlling the False Discovery Rate" — JRSS Series B. BH/FDR. Згадується у Днях: 35
- **[1994]** Lewis & Gale "A Sequential Algorithm for Training Text Classifiers" — SIGIR. Перша робота, що формалізувала Least Confidence для text classification. Згадується у Днях: 12, 20
- **[1994]** Cohn et al. "Improving generalization with active learning" — Machine Learning, 15(2). Один з фундаторних paper'ів; формальна теорія, чому AL працює. Згадується у Днях: 12, 21
- **[1994]** Krogh & Vedelsby "Neural Network Ensembles, Cross Validation, and Active Learning" — NIPS. Перше застосування ансамблів MLP для AL. Згадується у Днях: 22
- **[1993]** Efron & Tibshirani "An Introduction to the Bootstrap" — Chapman & Hall. Стандартний reference. Згадується у Днях: 34, 53
- **[1992]** Inmon "Building the Data Warehouse" — Wiley. Класична таксономія governance принципів (audit, lineage, ACL). Згадується у Днях: 39
- **[1992]** Seung et al. "Query by Committee" — Proceedings of the Fifth Annual Workshop on Computational Learning Theory (COLT). Першоджерело QBC. Згадується у Днях: 22
- **[1985]** Gonzalez "Clustering to Minimize the Maximum Intercluster Distance" — Theoretical Computer Science. Доведення 2-approximation для greedy k-center. Згадується у Днях: 11, 26
- **[1982]** Lloyd "Least Squares Quantization in PCM" — IEEE Trans. Info. Theory. Історичний оригінал Lloyd's algorithm. Згадується у Днях: 11
- **[1979]** Holm "A Simple Sequentially Rejective Multiple Test Procedure" — Scandinavian Journal of Statistics. Holm correction. Згадується у Днях: 35
- **[1979]** Efron "Bootstrap Methods: Another Look at the Jackknife" — Annals of Statistics. **Першоджерело** bootstrap. Згадується у Днях: 34
- **[1948]** Shannon "A Mathematical Theory of Communication" — Bell System Technical Journal. Першоджерело теорії інформації. Згадується у Днях: 10, 21
- **[1936]** Bonferroni "Teoria statistica delle classi e calcolo delle probabilità" — Italian. Origin of Bonferroni correction. Згадується у Днях: 35
- **[1908]** Gosset (Student) "The Probable Error of a Mean" — Biometrika. Originates t-test. Згадується у Днях: 35
- **[n.d.]** Scikit-learn documentation — `sklearn.metrics`: precision, recall, f1_score, classification_report. Згадується у Днях: 6
- **[n.d.]** NeurIPS / ACL 2024 Style Guide — formal conventions (booktabs, fonts, image sizing). Згадується у Днях: 50
- **[n.d.]** PyTorch Documentation "Reproducibility" — `https://pytorch.org/docs/stable/notes/randomness.html`. **Must-read** офіційна сторінка. Згадується у Днях: 51
- **[n.d.]** NVIDIA Developer Docs "Reproducibility with Deep Learning" — best practices для CUDA determinism. Згадується у Днях: 51

---

## ❓ FAQ

### Втратив запал — як повернутися?

Не починай з нового дня — це найшвидший шлях знову зламатися. Замість цього зроби 30-хвилинну review-сесію останнього прочитаного дня (просто його flashcards). Якщо після неї відчуваєш, що ще не готовий — повтори ще один день назад. Психологічний трюк: запал повертається через **дію**, а не через мотивацію. 1 легка сесія сьогодні > 0 ідеальних сесій тиждень.

### Як пропустити день і не зламати spaced schedule?

Якщо пропустив 1–2 дні — просто зміщуй усі майбутні повтори на стільки ж днів. Колонки "+1д", "+3д" тощо рахуються від реальної дати читання, а не від календаря. Якщо пропустив >5 днів — зроби review останнього прочитаного дня й тоді рухайся далі (не намагайся "наздогнати" по 2 дні поспіль — це не працює).

### Скільки часу реально потрібно?

Сумарно ~80–100 годин на 54 дні (≈1.5–2 год/день). З них 60–90 хв читання + 30 хв активних вправ + 5–15 хв повтори попередніх днів. Проєктні дні (5, 18, 23, 28, 36, 41, 47, 54) — 2–3 години через код. Review-дні (8, 19, 31, 42, 52) — 90 хв стабільно. Це **робочий темп**, не "вільний час за кавою".

### Що робити, якщо тема надто складна?

Розбий день на 2 сесії з годинною перервою: перша сесія — лише чітко зрозуміти концепт без формул, друга — формули і код. Якщо все одно не йде — пропусти exercises, але прочитай файл повністю і зроби flashcards. На review-дні цієї фази тема "затиснеться" через mixed-practice, навіть якщо здавалась незрозумілою. Не намагайся "вибити" складний день за один захід — це призведе до false-mastery (здається, що знаєш, але через тиждень — нуль).

### Чи можна паралелити дні (робити по 2 на день)?

**Категорично ні.** Spaced repetition не працює без щонайменше 12-годинної перерви між першим читанням і першим повтором (потрібен sleep consolidation — гіпокамп переносить пам'ять у неокортекс уночі). 2 дні підряд за одну сесію = 1 день за ефективністю. Якщо хочеш швидше — краще скоротити перерви між днями (з 1 на день до 1 на 6 годин), але кожний день має жити в окремій сесії з повноцінним сном між першим читанням і +1д повтором.

### Що робити, коли провалив самоперевірку?

Це найкращий сигнал, який тобі може дати курс. Не панікуй і не йди вперед: повернись до файлу дня, перечитай **тільки той розділ, де провалився** (не весь файл), і додай ще одну flashcard з цим конкретним gap-ом. Постав сьогоднішню дату як "Дата читання" заново — це перезапустить таймер для цього дня. Це **не регрес**, а правильна робота з пам'яттю.

### Чи можна змінити порядок днів?

В межах однієї фази — обережно так (наприклад, день 26 CoreSet і день 27 BADGE можна поміняти місцями). Між фазами — **ні**: warmup-блоки прямо посилаються на попередні теми. Якщо здається, що день надто важкий і його варто перенести — це сигнал, що треба не міняти порядок, а просто витратити на нього 2 сесії замість 1.

---

> **Готовий?** Відкрий [`01_intro_sentiment_imdb.md`](01_intro_sentiment_imdb.md) — і вперед. Не забудь поставити сьогоднішню дату в колонці "Дата читання" дня 01 після завершення.
