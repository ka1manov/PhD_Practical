# День 42 [🔁 REVIEW]: Консолідація Phase 4 + Phase 5a — Statistics + Databricks (Days 32-41)

## 🎯 Ціль дня
Активне згадування Днів 32-41; **дві окремі гілки**: (1) **Statistics для PhD-paper** (AULC → label efficiency → bootstrap CI → paired t-test → comparison analysis) і (2) **Databricks foundation** (Medallion → Delta Lake → Unity Catalog → Auto Loader → UC schema). Між ними **лінія зв'язку — reproducibility**: статистика дає **methodological** rigor, Databricks дає **infrastructural** rigor.

## ⏱ Час
~120-150 хв (можна розбити на 2 сесії: 60 ранок Statistics + 60-90 вечір Databricks).

## 🧠 Блок 1: Free Recall (30 хв)
**Без підглядання** на чистому аркуші напиши все, що пам'ятаєш з Днів 32-41. Структуруй у 2 гілки × 5 розділів:

**Гілка A — Statistics:**
1. AULC (Day 32) — формула, нормалізація, чому залежить від `n_max`.
2. Label efficiency (Day 33) — формула, чому LE — money number для PhD.
3. Bootstrap CI (Day 34) — як працює, скільки seeds, percentile vs BCa.
4. Paired t-test (Day 35) — формула, multiple comparisons, корекції.
5. Comparison Analysis (Day 36) — фінальна таблиця, stopping criteria.

**Гілка B — Databricks:**
6. Medallion (Day 37) — 4 шари, де живе AL.
7. Delta Lake (Day 38) — ACID, Time Travel, MERGE INTO.
8. Unity Catalog (Day 39) — 3-level namespace, ACL, lineage.
9. Auto Loader (Day 40) — incremental ingestion, checkpoint, schema evolution.
10. UC schema (Day 41) — 16 таблиць, scale, mutability.

Дай собі 25 хв на recall, 5 хв на порівняння з підсумком нижче.

<details>
<summary>Підсумок 20 ключових концептів</summary>

**Гілка A — Statistics:**

1. **AULC формула:** `AULC = ∫_{n_0}^{n_T} f1(n) dn / (n_T - n_0)` — trapezoidal rule, normalised ∈ [0,1]. Залежить від `n_max` — порівнюй тільки при однаковому бюджеті.
2. **Label efficiency:** `LE(strategy, τ) = labels_to_τ(Random) / labels_to_τ(strategy)`. Money number для PhD-abstract. BADGE@90% IMDb гіпотеза = 10× over Random.
3. **Bootstrap CI:** `B=1000` resamples з поверненням з seed-AULC → percentile або BCa quantiles. Парна різниця > окремі CI. Мінімум 3 seeds.
4. **Paired t-test:** `t = mean(d)/(std(d)/√n)`, де `d_i = AULC_A_seed_i - AULC_B_seed_i`. H0: `E[d]=0`. Same seeds → eliminates seed-effect.
5. **Multiple comparisons:** K tests → FWER inflates. Bonferroni `α/K` (robust, low power); Holm sequential (same FWER, more power); BH/FDR (most power, weaker guarantee).
6. **Comparison analysis (Day 36):** AULC + LE + p-adj у фінальній таблиці. Stopping criteria через plateau detection (`θ=0.003, k=3`).
7. **На `weak-al/` AGNews:** Margin AULC=0.807 №1, BADGE LE@90%=1.33 №1, BALD AULC=0.591 катастрофа.
8. **CI bands у learning curve:** point-wise bootstrap для shaded regions. Slide 6 results.

**Гілка B — Databricks:**

9. **Medallion = 4 шари:** Bronze (raw immutable) → Silver (cleaned + features + AL) → ML (MLflow + Feature Store) → Gold (агрегати + PhD-таблиці).
10. **AL живе у Silver-ML interface:** мутує 4 silver-таблиці (`labeled_pool`, `unlabeled_pool`, `al_query_batch`, `al_iteration_log`); 3 immutable (`cleaned_reviews`, `review_embeddings`, `test_set`).
11. **Delta Lake = ACID + Time Travel:** transaction log `_delta_log/`; `VERSION AS OF n` для reproducibility; MERGE INTO для атомарних upsert.
12. **VACUUM — defense-killer:** default retention 7 днів видалить старі версії; для PhD — `delta.deletedFileRetentionDuration = 365 days`.
13. **Unity Catalog:** 3-level namespace `catalog.schema.table` (`phd_imdb.silver.labeled_pool`). Privileges: USAGE/SELECT/MODIFY. Auto-lineage column-level через `system.access.column_lineage`.
14. **Auto Loader:** `spark.readStream.format("cloudFiles")` — incremental file ingestion з checkpoint + schema evolution. 4 modes: `addNewColumns` (default), `failOnNewColumns`, `rescue`, `none`.
15. **Idempotency Auto Loader:** checkpoint у `cloudFiles.schemaLocation` пропускає вже-оброблені файли при restart.
16. **16 SQL-таблиць у нашому UC:** 4 bronze + 7 silver + 5 gold + ML schema (MLflow-managed).
17. **Найбільша таблиця:** `bronze.raw_reviews` (50K → 500K → 8.7M scale). Партиційно по `review_date` (monthly).
18. **AL writes:** OVERWRITE на `al_query_batch`, MERGE INTO `labeled_pool`, DELETE `unlabeled_pool`, APPEND `al_iteration_log`.
19. **PhD money tables (Gold):** `al_learning_curve` (strategy×iteration→accuracy для plots) і `al_efficiency_summary` (labels_to_85/90/92pct, efficiency_vs_random — Table 1).
20. **Reproducibility infrastructure:** Bronze immutable + Delta `VERSION AS OF` + UC lineage + Auto Loader checkpoint = "reviewer не може спростувати "не відтворюється"".

</details>

## 🃏 Блок 2: Flashcard rapid-fire (40 хв)
Прогон **усіх** flashcards з Днів 32-41 (~60-65 карт). Маркування:
- 🟢 згадав за <5с → пропусти
- 🟡 загаявся → повтори завтра вранці
- 🔴 не згадав → повтори завтра + перечитай файл цього дня

### Statistics: AULC (Day 32) — 11 карт

| # | Q | A |
|---|---|---|
| 1 | Що таке learning curve? | Послідовність `(n_labeled, f1_macro)` після кожної AL-ітерації. |
| 2 | AULC формула? | `∫ f1(n) dn / (n_max - n_min)`, чисельно trapezoidal sum. |
| 3 | AULC діапазон? | `[0, 1]` для normalised. |
| 4 | Trapezoidal rule? | `Σ (f1_i + f1_{i+1})/2 · Δn_i`. |
| 5 | AULC залежить від n_max? | Так. Порівнюй ТІЛЬКИ при однаковому бюджеті. |
| 6 | AULC vs final F1 — коли різниця максимальна? | Швидкий ранній зріст + плато: AULC високий, final F1 — фінальна точка. |
| 7 | Що потрібно поряд з AULC у paper? | Std через 3+ seeds + bootstrap CI + label efficiency. |
| 8 | Файл реалізації? | `weak-al/src/weak_al/evaluation/metrics.py::compute_aulc()`. |
| 9 | NumPy функція? | `np.trapezoid` (NumPy 2.0+; раніше `np.trapz`). |
| 10 | AULC BADGE на AGNews n=300? | 0.7904 — ≈ Random (0.7958). |
| 11 | AULC BALD на AGNews? | 0.5913 — катастрофічно low через дип ~40-80 labels. |

### Statistics: Label Efficiency (Day 33) — 10 карт

| # | Q | A |
|---|---|---|
| 12 | LE формула? | `LE(strategy, τ) = labels_to_τ(Random) / labels_to_τ(strategy)`. |
| 13 | Чому LE — money number? | Пряма відповідь на practical claim: "у N разів менше лейблів для target". |
| 14 | Як вибрати τ? | Звітуй кілька (80%, 90%, 95%); cherry-pick одного — слабка позиція. |
| 15 | LE@85% vs LE@95%? | Зазвичай LE@85% > LE@95% — виграш зменшується ближче до Full Supervised. |
| 16 | "10× label efficiency" — що це? | Strategy досягає τ at 10× менше лейблів. Strong PhD claim. |
| 17 | LE без CI — ризик? | Single seed → reviewer "lucky seed?" → defense fail. |
| 18 | Якщо strategy НЕ досягає τ? | `LE = 0` або "DNR" (Did Not Reach). |
| 19 | LE > 1 при final F1 < Random? | Можливо при plateau behaviour. Звітуй обидва. |
| 20 | LE vs AULC — interchangeable? | Ні, корельовані але різні. LE — пряма "save labels"; AULC — інтегральна якість. |
| 21 | На `databricks-final` гіпотеза LE BADGE@90% IMDb? | ≈ 10× over Random. |

### Statistics: Bootstrap CI (Day 34) — 9 карт

| # | Q | A |
|---|---|---|
| 22 | Bootstrap principle? | Resample with replacement → statistic на кожному resample → distribution. |
| 23 | Percentile method CI? | `[quantile(α/2), quantile(1-α/2)]` of bootstrap statistics. |
| 24 | `B` для AL paper? | `B = 1000` standard. |
| 25 | Коли BCa correction? | Skewed distributions; `scipy.stats.bootstrap(method='BCa')`. |
| 26 | Парна різниця або окремі CI? | Парна — eliminates seed effect, tighter. |
| 27 | CI shrinks rate? | `O(1/√n)` — half-width ~ `1.96·std/√n`. |
| 28 | Мінімум seeds для bootstrap? | 3 — technically; 5-10 — practical. |
| 29 | CI не містить 0 — означає? | Різниця статистично значуща при α=0.05. |
| 30 | SciPy функція? | `scipy.stats.bootstrap`. |

### Statistics: Paired t-test (Day 35) — 9 карт

| # | Q | A |
|---|---|---|
| 31 | Paired t-test formula? | `t = mean(d) / (std(d)/√n)`, `df = n-1`. |
| 32 | Чому paired в AL? | Same seeds для усіх strategies → eliminates seed-effect → tighter test. |
| 33 | H0 paired t-test? | `E[d] = 0`. H1: `E[d] ≠ 0`. |
| 34 | Multiple comparisons problem? | K tests at α → FWER inflates до `1-(1-α)^K`. |
| 35 | FWER при K=10, α=0.05? | `≈ 40%` — без correction. |
| 36 | Bonferroni? | `α_corrected = α/K`. Conservative, robust, low power. |
| 37 | Holm? | Sequential `p_(i) < α/(K-i+1)`. Same FWER, more power. |
| 38 | BH/FDR? | Controls false discovery rate. Most power, weaker guarantee. |
| 39 | SciPy функція? | `scipy.stats.ttest_rel(a, b)`. |

### Statistics: Comparison Analysis (Day 36) — 6 карт

| # | Q | A |
|---|---|---|
| 40 | Фінальна таблиця Days 32-35 — які колонки? | Strategy, AULC, LE@90%, p-value vs Random (raw), p-adj (Bonferroni), Significant. |
| 41 | Які 3 слайди results section? | (1) Main Comparison Table, (2) Learning Curves з CI bands, (3) Stopping Criteria Analysis. |
| 42 | Plateau detection algorithm? | F1 не зростає на ≥ θ за k послідовних ітерацій (e.g., θ=0.003, k=3). |
| 43 | BADGE plateau на AGNews? | ~180 labels (vs Random 200 — 20 labels saved). |
| 44 | Що значить "значущий при p<0.00625"? | Bonferroni at K=8 strategies: `α/8 = 0.00625`. Reject H0 only якщо raw p < 0.00625. |
| 45 | Critical caveat `nb_comparison_executed.ipynb`? | Тільки 1 seed → significance untested. Re-run з 3 seeds для proper claims. |

### Databricks: Medallion (Day 37) — 7 карт

| # | Q | A |
|---|---|---|
| 46 | 4 шари Medallion? | Bronze (raw) → Silver (cleaned + AL) → ML (MLflow) → Gold (agg + PhD). |
| 47 | Принцип Bronze? | Raw, immutable, append-only. Жодних трансформацій. |
| 48 | 4 mutable Silver-таблиці? | `labeled_pool`, `unlabeled_pool`, `al_query_batch`, `al_iteration_log`. |
| 49 | 3 immutable Silver-таблиці? | `cleaned_reviews`, `review_embeddings`, `test_set`. |
| 50 | Де живе AL? | У Silver-ML interface (мутує 4 silver-таблиці). |
| 51 | Замінити BADGE на BALD — що перебудовувати? | Жодну Bronze/Silver-immutable; тільки нові MLflow runs. |
| 52 | PhD-таблиці у Gold? | `al_learning_curve`, `al_efficiency_summary`. |

### Databricks: Delta Lake (Day 38) — 8 карт

| # | Q | A |
|---|---|---|
| 53 | Delta Lake = ? | ACID-транзакції поверх parquet через transaction log у `_delta_log/`. |
| 54 | 4 властивості ACID? | Atomicity, Consistency, Isolation, Durability. |
| 55 | Time Travel — синтаксис? | `VERSION AS OF n` або `TIMESTAMP AS OF ts`. |
| 56 | Default VACUUM retention? | 7 днів (168 годин). |
| 57 | Безпечний retention для PhD? | 365 днів (8760 годин). |
| 58 | MERGE INTO у AL? | Атомарне додавання лейблів через `ON review_id WHEN NOT MATCHED INSERT`. |
| 59 | Change Data Feed? | Читати тільки зміни між версіями через `table_changes(table, v1, v2)`. |
| 60 | Що відбудеться, якщо видалити `_delta_log/`? | Таблиця **мертва** — лог = єдине джерело істини. |

### Databricks: Unity Catalog (Day 39) — 7 карт

| # | Q | A |
|---|---|---|
| 61 | 3-level namespace? | `catalog.schema.table`, e.g. `phd_imdb.silver.labeled_pool`. |
| 62 | 3 privilege levels? | `USAGE`, `SELECT`, `MODIFY`. |
| 63 | Managed vs External? | Managed: UC керує всім (metadata + storage). External: тільки metadata, файли у `LOCATION`. |
| 64 | Auto-lineage query? | `SELECT * FROM system.access.column_lineage WHERE target_table_full_name='...'`. |
| 65 | Secret scope create? | `databricks secrets create-scope --scope phd_secrets`. |
| 66 | Чи має Community Edition UC? | НІ — потрібен Trial або Premium. |
| 67 | Delta Sharing — навіщо? | Share таблицю з зовнішнім recipient без копіювання. |

### Databricks: Auto Loader (Day 40) — 7 карт

| # | Q | A |
|---|---|---|
| 68 | Auto Loader = ? | Streaming source `cloudFiles` для incremental file ingestion з checkpoint. |
| 69 | 2 механізми detection? | Directory listing (default) + file notification (cloud events). |
| 70 | 4 schema evolution modes? | `addNewColumns` (default), `failOnNewColumns`, `rescue`, `none`. |
| 71 | Idempotency? | Checkpoint пропускає вже-оброблені файли при restart. |
| 72 | `_rescued_data` — навіщо? | Колонка JSON для значень з unexpected полями (audit без втрати). |
| 73 | Тригер для batch? | `trigger(availableNow=True)`. |
| 74 | Quarantine pattern? | Інvalid рядки → `bronze.quarantine`; не блокують pipeline. |

### Databricks: UC schema (Day 41) — 6 карт

| # | Q | A |
|---|---|---|
| 75 | Скільки SQL tables у `phd_imdb`? | 16 (4 bronze + 7 silver + 5 gold) + ML schema. |
| 76 | Найбільша таблиця? | `bronze.raw_reviews` (~50K → 500K → 8.7M scale). |
| 77 | Partitioning `bronze.raw_reviews`? | `review_date` (monthly). |
| 78 | Куди AL пише? | `labeled_pool` (MERGE), `unlabeled_pool` (DELETE), `al_query_batch` (OVERWRITE), `al_iteration_log` (APPEND). |
| 79 | Money tables PhD? | `gold.al_learning_curve` (curves) + `gold.al_efficiency_summary` (Table 1). |
| 80 | Чому test_set immutable critical? | Тестова метрика fair (інакше "shifted test" defense-killer). |

## 🎨 Блок 3: Mind-map (15 хв)

Намалюй **на папері** концептуальну карту з **двома гілками**:

```
                       ┌─────────────────────────┐
                       │  REPRODUCIBILITY PhD    │
                       └─────────┬───────────────┘
                                 │
              ┌──────────────────┴──────────────────┐
              │                                     │
              ▼                                     ▼
   ╔═══════════════════════╗            ╔═══════════════════════╗
   ║  STATISTICS for paper  ║            ║  DATABRICKS foundation ║
   ╚════════════╦═══════════╝            ╚════════════╦═══════════╝
                │                                     │
       ┌────────┼──────────┐               ┌──────────┼──────────┐
       ▼        ▼          ▼               ▼          ▼          ▼
    AULC    label-eff.   bootstrap     Medallion   Delta      Unity
   (Day32)  (Day33)      CI (Day34)    (Day37)    Lake       Catalog
                            │                     (Day38)    (Day39)
                            ▼                       │           │
                       paired-t-test          ┌─────┘           ▼
                       (Day35)                ▼            Auto Loader
                            │            ACID + Time       (Day40)
                            ▼            Travel +              │
                       comparison        MERGE INTO            ▼
                       analysis                            UC schema
                       (Day36)                             (Day41)
```

**Лінії зв'язку з підписами:**
- **Statistics ↔ Databricks:** "Statistics дає methodological rigor (значущість); Databricks дає infrastructural rigor (reproducibility infra). Без обох — paper не пройде."
- **AULC ↔ gold.al_learning_curve:** "AULC обчислюється з materialised Gold-таблиці."
- **Label efficiency ↔ gold.al_efficiency_summary:** "money table Gold = labels_to_85/90/92pct."
- **Bootstrap CI ↔ Time Travel:** "Bootstrap потребує 3+ seeds; Time Travel дозволяє повторити seed-AL run точно."
- **paired t-test ↔ Unity Catalog ACL:** "Audit-trail хто торкався даних (UC) + audit-trail значущості (paired test)."
- **Medallion ↔ AL Strategies:** "AL не змінює архітектуру — живе у Silver-ML interface."
- **Delta Lake ↔ AL invariants:** "test_set immutable через Delta append + UC ACL; labeled_pool versioned через `VERSION AS OF`."

Сфотографуй карту і додай у "пам'ять-теку" для defense-revision.

## 🎤 Блок 4: Teach-it-back (15 хв)
Запиши (голосом або письмово) **10-хвилинне пояснення Phase 4 + Phase 5a** для уявного **PhD-supervisor-а**:

Орієнтовний скелет:

1. **(2 хв) Statistics — головні метрики:**
   - **AULC** (інтегральна якість learning curve, normalised ∈ [0,1]).
   - **Label efficiency** (LE = `labels_to_τ(Random)/labels_to_τ(strategy)` — money number).
   - **Bootstrap CI** (B=1000 resamples; парна різниця > окремі CI).
   - **Paired t-test** + **Bonferroni/Holm/FDR** correction для K-comparisons.

2. **(2 хв) Comparison Analysis (Day 36):**
   - Фінальна таблиця: strategy × AULC × LE × p-adj.
   - Learning curves з CI bands (slide #6 PhD-presentation).
   - Stopping criteria через plateau detection — BADGE plateaus при 180 labels (20 less than Random).

3. **(2 хв) Medallion + Delta Lake:**
   - 4 шари: Bronze (raw) → Silver (cleaned + AL) → ML (MLflow) → Gold (PhD-tables).
   - Delta Lake — ACID + Time Travel — `VERSION AS OF n` для reproducibility.
   - MERGE INTO для атомарних AL-writes у `labeled_pool`.

4. **(2 хв) Unity Catalog + Auto Loader:**
   - UC — 3-level namespace, auto-lineage, ACL, secrets.
   - Auto Loader — incremental ingestion з checkpoint + schema evolution.
   - 16 SQL-таблиць у `phd_imdb`; AL пише у 4 mutable Silver-таблиці.

5. **(2 хв) Зв'язок statistics ↔ Databricks через reproducibility:**
   - Statistics дає **methodological rigor** (значущість, CI, корекції).
   - Databricks дає **infrastructural rigor** (immutable Bronze, Time Travel, lineage, checkpoint).
   - Reviewer 2: "не відтворюється" → ти відкриваєш `VERSION AS OF 14` + `system.access.column_lineage` + bootstrap CI код → дискусія закрита.

Критерій успіху: пояснення без жаргону, з аналогіями (футбольна команда, бібліотека, листоноша), з чіткою наративою "коли яка фіча працює".

## 🔥 Слабкі місця → план
- [ ] 🔴 картки → завтра вранці повторити (перші 15 хв дня).
- [ ] Найслабша тема (наприклад, `Bonferroni vs Holm vs FDR` або `MERGE INTO syntax`) → перечитати конкретний файл сьогодні ввечері 20 хв.
- [ ] Якщо плутаєш `VERSION AS OF` vs `TIMESTAMP AS OF` → передивись Day 38.
- [ ] Якщо не пам'ятаєш AULC formula → Day 32 sec. "AULC як trapezoidal integration".
- [ ] Якщо не пам'ятаєш різницю Medallion vs Star-schema → Day 37 defense-question 1.
- [ ] Якщо не пам'ятаєш 3-level namespace → Day 39 sec. "3-level namespace".
- [ ] Якщо не пам'ятаєш чому Auto Loader idempotent → Day 40 sec. "Idempotent on retry".
- [ ] Mini-quiz на Anki: усі ~80 карток у режимі "хардкор" — 3 правильні підряд = довгий ритм.

**Червоні прапорці, якщо:**
- Понад 25 🔴 карток → пройти Days 32-41 заново (це 10 днів × 1.5 год — досить швидко перед Phase 5b).
- Не можеш пояснити "як bootstrap CI поєднується з Time Travel" за 30с → перечитай Days 34 + 38.
- Не пам'ятаєш formula AULC → Day 32 (центральна формула Stats).
- Не пам'ятаєш 4 шари Medallion → Day 37 (defense-critical).
- Не пам'ятаєш 3-level UC namespace → Day 39 (architectural critical).
- Не можеш аргументувати "чому Delta Lake а не plain parquet" → Day 38 defense-question 2.

## 🎓 PhD-зв'язок
Phase 4 + Phase 5a — це **інтерсекція "Methods" + "Results" + "Data Engineering"** розділів paper'у. Без консолідації:
- Не зможеш відповісти на "які числа у Table 1 і як вони обчислені?" (statistics).
- Не зможеш пояснити "як ваші числа reproducible через 6 місяців?" (Databricks).
- Не зможеш позиціонувати свій pipeline як **production-grade** (vs ad-hoc Python script).
- Не зможеш аргументувати **rigor**: "наша AULC має bootstrap CI з 3 seeds + paired t-test + Bonferroni correction + версіонована через Delta `VERSION AS OF`".

**Слайди paper'у, що мають coverage у Phase 4 + Phase 5a:**
- **Methods → Data Engineering:** Medallion + Delta + UC + Auto Loader → Days 37-40.
- **Methods → Statistical Analysis:** AULC + LE + Bootstrap + paired t-test → Days 32-35.
- **Results → Main Comparison Table:** AULC × LE × p-adj → Day 36.
- **Results → Learning Curves with CI Bands:** point-wise bootstrap → Day 36 + Day 34.
- **Results → Stopping Criteria:** plateau detection → Day 36.
- **Data Architecture (slide):** ERD з 16 таблицями → Day 41.
- **Reproducibility (slide):** `VERSION AS OF` + UC lineage + Auto Loader checkpoint → Days 38-40.
- **Limitations:** "1 seed nb_comparison_executed → significance untested; re-run з 3+ seeds запланований" → Day 36 caveat.

**Захист:** рецензент може почати з кожного зі цих слайдів. Готуй відповіді тут і зараз. Phase 5b (наступна) додасть DistilBERT fine-tuning + MLflow integration — ментального RAM на повторення Days 32-41 буде менше.

---

> **Готовий до Phase 5b?** Перед тим: завершив усі 🔴 картки сьогоднішнього review? Чи зможеш у 30 секунд пояснити:
> - (а) формулу AULC і чому залежить від `n_max`;
> - (б) чому label efficiency — money number PhD;
> - (в) чому paired t-test потрібен Bonferroni при K=8;
> - (г) як Time Travel + Delta `_delta_log/` рятують reproducibility;
> - (д) 3-level namespace UC і lineage query;
> - (е) чому Auto Loader idempotent через checkpoint;
> - (ж) 4 mutable Silver-таблиці під час AL run.
>
> Якщо так — **погоди на Phase 5b** (DistilBERT fine-tuning + MLflow integration). Якщо ні — спочатку 🔴 картки.

**Phase 4 + 5a complete:**
- ✅ 10 нових концептів освоєно (Days 32-41).
- ✅ Statistics для PhD-paper (AULC, LE, bootstrap CI, paired t-test + corrections) — повний flow.
- ✅ Databricks foundation (Medallion, Delta, UC, Auto Loader, UC schema) — production-grade infrastructure.
- ✅ ~80 flashcards створено + переглянуто.
- ✅ Mind-map "Statistics + Databricks ↔ Reproducibility" побудовано.
- ✅ ERD з 16 SQL-таблиць — slide-ready для PhD-presentation.

**Next:** Phase 5b — DistilBERT fine-tuning + MLflow integration + AL у Databricks (BADGE через small-text library).

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 1-30 (фундамент AL + математика); Day 31 (Review-3 AL Strategies); Days 32-41 (Phase 4 Stats + Phase 5a Databricks).
- 🔜 **Розвивається у:** Days 43-49 (DistilBERT + MLflow integration + AL у Databricks notebook-ах); Day 54 (Final Review + PhD defense preparation).
- 🎓 **PhD-зв'язок:** Phase 4 + Phase 5a — це **частина "Methods + Results + Data Engineering"** розділів paper'у. Statistics + Databricks разом → **production-grade reproducibility**. Без обох — paper не пройде review, defense buchstabch проблем. З обох — твоя робота позиціонована як **rigor-by-design**, не "ad-hoc Python script".
