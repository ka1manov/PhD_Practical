# День 54 [🛠 FINAL PROJECT]: Master Flashcards CSV + повний кінцевий review

## 🧠 Recall warmup (5 хв)
**Big-picture питання з різних фаз курсу:**

1. **З Day 1 (IMDb 3-class):** rating 7 → який sentiment_label? rating 4? Чому такий threshold?
2. **З Day 13 (Pool-based AL loop):** 5 кроків AL loop у правильному порядку?
3. **З Day 27 (BADGE):** як BADGE поєднує uncertainty + diversity у одному score?
4. **З Day 33 (Label Efficiency):** формула LE? Чому "money number" для PhD?
5. **З Day 49 (PhD Contribution):** твої 3 contributions у 1 реченні кожне?

<details>
<summary>Відповіді</summary>
1. Rating 7 → **positive** (7-10 positive); rating 4 → **negative** (1-4 negative). Threshold вибраний так, щоб 5-6 ratings = "neutral" (середня оцінка з ambivalence). Балансує 3 класи (~33% кожна).
2. (1) Train model на labeled; (2) Score unlabeled pool (uncertainty/diversity); (3) Top-K selection; (4) Oracle labels; (5) labeled++ → repeat.
3. **Gradient embeddings:** `g(x) = (p(y|x) - 1_y) ⊗ h(x)`. Magnitude → uncertainty (low conf → large grad); direction → data identity. **k-means++** на gradients → diversity-aware sampling в задача-aware просторі.
4. `LE(τ) = labels_to_τ(Random) / labels_to_τ(strategy)`. Money number: пряма відповідь "у N разів менше лейблів" — мова reviewer і funder.
5. (1) First empirical comparison 5 AL strategies на 3-class IMDb sentiment, BADGE 8.5× LE@90% F1; (2) Databricks reference implementation, 2 weeks → 4 hours, bit-by-bit reproducible; (3) Simulated oracle methodology complementing LLM-oracle (Bansal 2024) і human-oracle approaches.
</details>

## 🎯 Ціль дня
**FINAL PROJECT (capstone):**
1. **Aggregate all flashcards** з 53 попередніх днів у `flashcards/all_flashcards.csv` через Python script.
2. **Full final review** — recite headline result, 3 contributions, `set_deterministic`, головні numbers.
3. **Self-assessment** — пройти 30 questions з Day 53 vocally; identify weak spots.
4. **Final mind-map** на A3 — увесь курс на одному аркуші.
5. **Anki import** — імпорт CSV у Anki для long-term retention.

**Артефакт дня:** `learning_course/flashcards/all_flashcards.csv` — твоя long-term retention машина.

## ⏱ Час
~5-6 годин (capstone day):
- Крок 1 (Run script): 15 хв
- Крок 2 (Mind-map A3): 60 хв
- Крок 3 (Self-assessment 30 Q vocally): 90 хв
- Крок 4 (Anki import): 30 хв
- Крок 5 (Final defense rehearsal): 90 хв
- Journal: 15 хв

## 📋 Передумови
- Days 1-53 пройдені (повний course).
- Python 3.11+ доступний (`python3 --version`).
- `learning_course/flashcards/` directory існує (порожня).
- Anki desktop installed (для імпорту).
- A3 sheet of paper + 4 colored markers (для mind-map).

## 🛠 План дій

### Крок 1: Run aggregation script (~15 хв)

Створи файл `learning_course/aggregate_flashcards.py` зі скриптом нижче. **Запусти його:**

```bash
cd /Users/kostiantyn.minkov/PycharmProjects/PhD_Practical
mkdir -p learning_course/flashcards
python3 learning_course/aggregate_flashcards.py
```

**Скрипт:**

```python
"""Aggregate all flashcards from learning_course/*.md into a single CSV.

Parses '## 🃏 Flashcards' sections of theory/project days and
'## 🃏 Блок 2' Markdown tables of review days. Writes:
  learning_course/flashcards/all_flashcards.csv

Schema: day, topic, question, answer, difficulty
"""
import csv
import glob
import os
import re


COURSE_DIR = os.path.join(os.path.dirname(__file__))
OUT_CSV = os.path.join(COURSE_DIR, "flashcards", "all_flashcards.csv")


def parse_day(filepath: str) -> tuple[int, str]:
    """Extract day number and topic slug from filename."""
    basename = os.path.basename(filepath)
    m = re.match(r"(\d+)_(.+)\.md", basename)
    if not m:
        return None, None
    return int(m.group(1)), m.group(2)


def extract_flashcard_sections(content: str) -> list[str]:
    """Find all sections containing flashcard tables.
    
    Catches:
      - '## 🃏 Flashcards' (theory/project days)
      - '## 🃏 Блок 2: Flashcard ...' (review days)
    """
    sections = []
    # Theory/project: '## 🃏 Flashcards' until next '##'
    for m in re.finditer(
        r"## 🃏 Flashcards\n+(.*?)(?=\n## |\Z)",
        content,
        flags=re.DOTALL,
    ):
        sections.append(m.group(1))
    # Review days: '## 🃏 Блок 2:' until next '## ' (excluding subsections)
    for m in re.finditer(
        r"## 🃏 Блок \d+[^\n]*\n+(.*?)(?=\n## [^🃏]|\Z)",
        content,
        flags=re.DOTALL,
    ):
        sections.append(m.group(1))
    return sections


def parse_table_rows(section: str) -> list[tuple[str, str]]:
    """Parse Markdown table; return [(question, answer), ...]."""
    rows = []
    for line in section.split("\n"):
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.split("|")[1:-1]]
        if len(parts) < 2:
            continue
        # Skip header / separator rows
        first = parts[0]
        if first in ("Q", "#", "---", ":---", "---:") or first.startswith("-"):
            continue
        if first.lower() in ("q", "question", "питання"):
            continue
        # Some review tables have columns: # | Q | A — strip leading number
        if first.isdigit() and len(parts) >= 3:
            question, answer = parts[1], parts[2]
        else:
            question, answer = parts[0], parts[1]
        if not question or not answer:
            continue
        rows.append((question, answer))
    return rows


def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    rows_out = []
    md_files = sorted(glob.glob(os.path.join(COURSE_DIR, "[0-9]*_*.md")))
    for fp in md_files:
        day, topic = parse_day(fp)
        if day is None:
            continue
        with open(fp, "r", encoding="utf-8") as f:
            content = f.read()
        sections = extract_flashcard_sections(content)
        for section in sections:
            for q, a in parse_table_rows(section):
                rows_out.append({
                    "day": day,
                    "topic": topic,
                    "question": q,
                    "answer": a,
                    "difficulty": "medium",
                })

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["day", "topic", "question", "answer", "difficulty"],
        )
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"Wrote {len(rows_out)} flashcards to {OUT_CSV}")


if __name__ == "__main__":
    main()
```

**Очікуваний output:**
```
Wrote ~620+ flashcards to learning_course/flashcards/all_flashcards.csv
```

**Контрольне питання:** Скільки flashcards у CSV? Якщо < 500 — щось не так зі скриптом.

<details>
<summary>Очікуваний count breakdown</summary>
- Days 1-7 (Foundations theory): ~70 cards
- Day 8 (Review-1): ~55-60 cards
- Days 9-18 (AL intro): ~100 cards
- Day 19 (Review-2): ~80 cards
- Days 20-30 (AL strategies): ~110 cards
- Day 31 (Review-3): ~80 cards
- Days 32-36 (Stats): ~55 cards
- Days 37-41 (Databricks): ~75 cards
- Day 42 (Review-4): ~90 cards
- Days 43-51 (Phase 5b+6): ~140 cards
- Day 52 (Review-5): ~110 cards
- Day 53 (Defense Q&A): ~25 cards

**Estimated total:** ~990 cards, але багато duplicate між reviews → unique cards ~600-700.

**Min acceptable:** ≥500 unique flashcards.
</details>

### Крок 2: Final Mind-Map на A3 (~60 хв)

Намалюй на **великому аркуші** ВЕСЬ курс у 6 фаз:

```
                                    ╔════════════════════════════╗
                                    ║   PhD DEFENSE — Day 54     ║
                                    ║   "BADGE 8.5× LE@90% F1,   ║
                                    ║    $60-99 USD, bit-by-bit, ║
                                    ║    3-class IMDb Databricks"║
                                    ╚═════════════╦══════════════╝
                                                  │
                ┌─────────────────────────────────┼─────────────────────────────────┐
                │                                 │                                 │
                ▼                                 ▼                                 ▼
       ╔══════════════╗                  ╔══════════════╗                  ╔══════════════╗
       ║ PHASE 1+2    ║                  ║  PHASE 3+4   ║                  ║  PHASE 5+6   ║
       ║ Foundations  ║                  ║  AL Theory + ║                  ║  Databricks +║
       ║ + Math + AL  ║                  ║  Strategies +║                  ║  PhD synthesis║
       ║   Intro      ║                  ║  Statistics  ║                  ║   + Defense  ║
       ║ (Days 1-19)  ║                  ║ (Days 20-36) ║                  ║ (Days 37-54) ║
       ╚══════════════╝                  ╚══════════════╝                  ╚══════════════╝
              │                                  │                                  │
              ▼                                  ▼                                  ▼
       NLP + DistilBERT          5 AL strategies + 5 stats             Medallion + Delta +
       Calibration                 metrics + comparison                 UC + Feature Store +
       Oracle simulation              analysis                          MLflow + Workflows +
       Pool-based AL loop                                               Modern AL + PhD
                                                                         contributions + 
                                                                         Defense Q&A
```

**На mind-map обов'язково:**
1. **Headline result** у центрі (BADGE 8.5× LE@90% F1, $60-99 USD).
2. **3 contributions** у frame.
3. **6 фаз курсу** з ключовими концептами.
4. **Cross-cutting лінії:** Reproducibility (`set_deterministic` + Delta Time Travel + MLflow + Feature Store) — пронизує всі phases.
5. **Decision points** позначені діамантами: "Simulated oracle ✓ vs LLM ✗", "BADGE ✓ vs BALD ✗", "DistilBERT ✓ vs Foundation ✗".
6. **Number boxes:** 5 strategies, 3 seeds, 22 iterations, 198 MLflow runs, 18 reproducibility items, 33 defense questions.

**Фотографуй цей mind-map і відкривай у Anki/iPad перед defense.**

### Крок 3: Self-Assessment — 30 questions vocally (~90 хв)

Зі Day 53 — 33 defense questions. **Вибери 30** (всі крім Meta-Q31-Q33).

**Процес:**
1. **Phone recording on.** Сам собі задавай питання.
2. **30-60 секундна відповідь** STAR-format вголос.
3. **Replay.** Перевір: чи структура STAR? чи numbers present? чи confidence у голосі?
4. **Markup кожної відповіді:**
   - 🟢 **Confident** — STAR present, numbers correct, fluid.
   - 🟡 **Hesitant** — структура є, але повільно або забув number.
   - 🔴 **Stuck** — backpedaling, missing structure, no numbers.

**Очікувані результати після course:**
- ≥20 / 30 🟢 — defense ready.
- 15-19 🟢 — practice ще 1 тиждень на 🔴 топ-5.
- <15 🟢 — review Days 49, 53 + practice daily.

**Записуй у журнал:**
```
Q1 (Stanford/Kaggle): 🟢
Q2 (stratified split): 🟢
...
Q30 (seed bias): 🟡 — забув Bonferroni K=4
...

Total: __ 🟢, __ 🟡, __ 🔴
Weakest 3: ____, ____, ____
Plan: re-read Day __, practice 3× daily
```

### Крок 4: Anki Import (~30 хв)

**Setup:**
1. **Open Anki desktop** → File → Import.
2. **Select** `learning_course/flashcards/all_flashcards.csv`.
3. **Field mapping:**
   - Field 1 → **Question** (Front).
   - Field 2 → **Answer** (Back).
   - Field 3 → **Tags** (use `day` + `difficulty` columns combined: e.g., `day51 medium`).
4. **Deck name:** `AL_PhD`.
5. **Note type:** Basic (or Basic-and-reverse if хочеш bidirectional).
6. **Click Import** → Anki processes ~620 cards.

**Daily routine:**
- **20 cards per day** new + ~50-100 reviews per day.
- **Streak target:** 90 days continuous → fully memorised.
- **Spaced repetition** intervals: 1d → 3d → 7d → 14d → 30d → 90d.

**Defense day:**
- Anki review 30 хв before defense — top "hard" cards (interval < 7d).
- Last review topic: headline result, 3 contributions, `set_deterministic`.

### Крок 5: Final Defense Rehearsal (~90 хв)

**Симульований повний захист:**

**Setup:**
- Phone recording on.
- Stand at whiteboard / wall з paper.
- Timer 30 min (standard defense slot).

**Симульована послідовність:**

1. **0:00-3:00 (Opening statement):**
   - Recite: "Three contributions. First, BADGE 8.5× LE@90% on 3-class IMDb..."
   - Show mind-map на whiteboard.

2. **3:00-5:00 (Main figure walk-through):**
   - Draw learning curve з 5 strategies + CI bands.
   - Explain x-axis linear, y-axis zoom 0.75-0.95.
   - Annotate "8.5× efficiency at 90% F1".

3. **5:00-7:00 (Main table walk-through):**
   - Sketch Table 1 (AULC, LE@85%, LE@90%, p-value).
   - Sort by AULC desc, bold best.
   - Bonferroni K=4 у caption.

4. **7:00-10:00 (Methods deep — pick один topic):**
   - **Option A:** BADGE math (gradient embedding + k-means++).
   - **Option B:** Databricks Medallion (4 layers, AL у Silver-ML interface).
   - **Option C:** Determinism setup (recite `set_deterministic` функцію).

5. **10:00-25:00 (Q&A session — 33 questions):**
   - **Метronome:** 30-45 секунд per question.
   - **STAR-format** на кожне.
   - **Quantified deltas always.**

6. **25:00-30:00 (Closing + Future Work):**
   - 3 future work directions: GLUE, foundation-model AL, LLM-oracle hybrid.
   - Recite "Impact at 3 levels" speech.

**Replay recording.** Marker:
- ☐ Headline result clearly stated within 30s?
- ☐ 3 contributions recited без вагання?
- ☐ Mind-map drawn fluently?
- ☐ STAR-format consistent?
- ☐ Quantified deltas all present?
- ☐ Honest about limitations?
- ☐ Confident voice (no "um", "uh")?

**Pass criteria:** ≥6 / 7 checks. Якщо <6 — practice ще тиждень.

## 📝 Журнал спостережень

```
Дата: ____

=== Крок 1: Aggregation script ===
Total flashcards in CSV: ____ (target ≥500)
Breakdown по фазах: 
  Foundations: __ 
  AL Intro: __ 
  AL Strategies: __ 
  Stats: __ 
  Databricks: __ 
  PhD synthesis: __ 
  Reviews (8/19/31/42/52): __ / __ / __ / __ / __

=== Крок 2: Mind-map A3 ===
Drawn? ____ (yes/no)
Photographed? ____ (yes/no)
Headline result у центрі? ____ (yes/no)
6 фаз позначено? ____ (yes/no)

=== Крок 3: Self-assessment 30 Q vocally ===
🟢 confident: __
🟡 hesitant: __
🔴 stuck: __
Weakest 3 (Q numbers): __, __, __
Plan to address: ____

=== Крок 4: Anki import ===
Cards imported: __
Deck name: AL_PhD
Daily routine setup? ____ (yes/no)

=== Крок 5: Defense rehearsal (full) ===
Time taken: __ хв (target 30)
7 checks passed: __ / 7
Recording reviewed? ____ (yes/no)

=== Загальний підсумок ===
Defense ready? ____ (yes/no)
Days till actual defense: __
Practice plan на проміжний період: ____

Найбільший surprise під час course: ____
Найслабше місце мого PhD: ____
Найсильніше місце мого PhD: ____
```

## 🎓 PhD-зв'язок

Цей deck — **твоя long-term retention машина**. Якщо повторюватимеш по 20 карток на день — **ніколи не забудеш** матеріал.

**Календар підготовки:**

| Period | Daily routine | Focus |
|---|---|---|
| Day 54 (today) | Generate CSV + Anki import + mind-map | Setup |
| Day 55-65 | 20 cards new + 50-100 reviews | Build retention |
| Day 66-85 | 100% Anki reviews + weekly defense rehearsal | Maintain |
| Day 86-90 | Final 30 defense questions × 3 daily | Crescendo |
| Defense day | 30 min Anki "hard" cards + headline recite | Peak |

**Reproducibility hook:** твій Anki deck — це **part of PhD supplementary materials**. Reviewer може запитати "як ви готувались до захисту з такої складної теми?" — ти відкриваєш Anki, показуєш ~620 cards × 90-day streak. **Trust signal** beyond technical work.

## ❓ Контрольні питання після проєкту

1. Скільки всього flashcards у CSV? (Очікується ≥500.)
2. Які 3 теми ти НЕ можеш пояснити вголос за 2 хв?
3. Чи фактично запустив script? Скільки часу зайняло генерування?
4. Чи фактично намалював mind-map на A3? Чи photographed?
5. Чи фактично записав себе на phone під час self-assessment? Скільки 🔴 cards?
6. Чи фактично імпортував у Anki? Чи setup daily routine?
7. Чи фактично провів 30-хвилинну симульовану defense? Чи passed 7-check?

<details>
<summary>Очікувані відповіді / план дій</summary>

1. **CSV count:** залежить від фактичного запуску, target ≥500. Якщо <500 — re-check skript regex.
2. **Топ-3 weak topics — common patterns:**
   - "BADGE gradient embedding math" (Day 27) — потребує whiteboard practice.
   - "Bonferroni K=4 justification" (Day 35, 53) — recite formula.
   - "Bootstrap CI paired vs unpaired" (Day 34) — practice on phone.
3. **Script time:** ~5-15 секунд для script execution. Generation has linear cost у file count.
4. **Mind-map:** physical A3 на стіні — visible reminder. Photographed на phone — accessibility from anywhere.
5. **Self-assessment:** очікується 5-10 🔴 cards after course — це normal. Plan: 3× daily practice на ці 5-10 protягом тиждня.
6. **Anki setup:** critical — без daily routine retention degrades 50% за 30 днів (forgetting curve).
7. **Defense rehearsal:** target 6+ / 7 checks. Якщо <6 — practice extra week.

**Якщо всі 7 кроків actually performed:** **Defense ready signal**. Day 54 не just reading task, а **actual capstone activity**.
</details>

## 🎤 Closing — congratulations

Якщо ти дочитав до цієї лінії, **пройшов всі 53 попередні дні** і **actually completed all 5 кроків Day 54**, у тебе:

✅ **~620 flashcards** консолідовані у CSV.
✅ **Anki deck** активний, daily routine setup.
✅ **Mind-map A3** на стіні, photographed.
✅ **30 defense questions** rehearsed vocally, recorded.
✅ **Full 30-min defense** simulation, recording reviewed.

**Defense ready signal.** 

Залишилось **2 things only**:
1. **Maintain** через Anki — 20 cards new + 50-100 reviews daily.
2. **Practice** головні три речі **5× daily**:
   - Headline result: *"BADGE 8.5× LE@90% F1, $60-99 USD, bit-by-bit reproducible на Databricks Medallion"*
   - 3 contributions verbatim.
   - `set_deterministic` функція на whiteboard.

**Good luck.** Ти заслужив defense success.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Всі 53 попередні дні (full course). Flashcards aggregation — від Day 1 до Day 53.
- 🔜 **Maintenance:** Daily Anki routine (20 new + 50-100 reviews); weekly defense rehearsal; monthly mind-map re-draw з пам'яті.
- 🎓 **PhD-зв'язок:** Day 54 — **transition point** від learning до **defense readiness**. Курс закінчився; **maintenance phase** починається. Через 90 днів daily Anki + weekly rehearsal → **defense fluency**. **Без maintenance** — knowledge fades 50% за 30 днів (Ebbinghaus forgetting curve). **З maintenance** — knowledge retained 95%+ indefinitely. **Choice yours.**
