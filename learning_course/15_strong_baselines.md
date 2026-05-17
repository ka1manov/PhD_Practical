# День 15: Strong baselines — більше, ніж Random

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (День 14, oracle):** Чому симульований oracle коректний для PhD, і де його limitation має бути згаданий у paper'і?
2. **З тижня тому (День 03, SBERT):** Чому `[CLS]`-токен без fine-tuning не годиться для cosine similarity, а SBERT — годиться?
3. **З 3 тижнів тому (День 04, DistilBERT):** Скільки шарів і параметрів у DistilBERT vs BERT-base, і який стандартний LR для fine-tuning?

<details>
<summary>Відповіді</summary>
1. Коректний через відтворюваність, дешевизну, детерміністичність і consistent train/test oracle. Limitation: кореляція rating ↔ sentiment ~0.85 → ~15% спірних кейсів. У paper — окремий пункт Limitations + пропозиція noisy-oracle ablation як future work.
2. `[CLS]` тренувався на NSP (next sentence prediction), не на semantic similarity → без fine-tuning його вектор не відображає семантичної близькості. SBERT тренувався Siamese-network на NLI/STS-парах з cosine-loss → mean-pooled вектор оптимізований саме під cos-similarity.
3. DistilBERT: 6 шарів, ~66M параметрів. BERT-base: 12 шарів, ~110M. Стандартний LR fine-tuning: `2e-5` (Devlin 2019); 3 epoch'и, batch 16, warmup 0.1, weight_decay 0.01.
</details>

> 🎯 **TL;DR:** Random — найслабший і обов'язковий baseline у AL, але **далеко не достатній** для PhD. Сильні альтернативні baselines: (1) **SBERT-embeddings + LogReg**, (2) **off-the-shelf pre-trained sentiment** (DistilBERT-SST2, RoBERTa-twitter-sentiment), (3) **zero-shot LLM-classifier**. Якщо твій fine-tuned DistilBERT з AL не б'є SBERT+LogReg — у тебе **немає PhD-внеску**. Це найголовніший defense-risk Phase 2.

## ✨ Aha-moment
На бінарному IMDb-sentiment **pre-trained `distilbert-base-uncased-finetuned-sst-2-english` дає ~91% accuracy без fine-tuning** на наших даних. Якщо AL-навчений DistilBERT за 5000 лейблів дає 92% — це лише **+1% за 5000 запитів до оракула**. Це не "AL-внесок", це **підкручений baseline**, який рецензент відразу запитає: "а навіщо мені витрачати 5000 лейблів, якщо HuggingFace вже все зробив?". Strong baselines — це **запобіжник**, що змушує тебе чесно оцінити, чи метод реально працює.

## 🧒 Пояснення «як для 10-річного»

Уяви, що ти змагаєшся з ким завгодно у школі. Якщо твій суперник — однокласник, який нічого не вчив — ти переможеш будь-як. Але це не означає, що ти добре вчишся.

- **Random baseline** = "однокласник, що відповідає навмання". Перемогти нескладно — будь-яка AL-стратегія краще за випадковий вибір.
- **SBERT+LogReg** = "відмінник, що використовує перевірений підручник". Без жодного AL він уже знає основи задачі.
- **Pre-trained DistilBERT-SST2** = "професійний репетитор, який роками готував учнів". Тобі треба бути дуже добрим, щоб його перевершити.
- **Zero-shot LLM** = "експерт, що читав усі підручники планети". Перевершити його — це справді досягнення.

PhD-внесок — це **перемогти найсильнішого суперника, а не найслабшого**. Інакше захист закінчиться питанням: "а чому ви не порівняли з X?", і слово "за бюджетом GPU" комісія не приймає.

> 💡 **Аналогія:** Strong baselines = "перевірені рецепти", з якими треба змагатися перед тим, як заявляти, що твоя нова страва — найкраща в ресторані.

## 📚 Розгортаємо тему

### Чому це важливо
У AL-літературі є **відомий патерн**: автори показують, що "BADGE на 5% краще за Random", але **не порівнюють із сильним baselin'ом без AL** (наприклад, SBERT+LogReg на тих самих 5000 прикладах). Часто виявляється, що SBERT+LogReg уже досягає 88% F1 на тих 5000 прикладах, а BADGE — 89%. Тобто **AL-приріст +1%**, а не +20%. Це — фактичний PhD-внесок.

**Defense-risk:** "ви показали, що BADGE > Random, але чи показали ви, що BADGE > [strong baseline без AL]?" — якщо ні, **захист під сумнівом**.

### Як це працює (intuition)
Strong baselines відповідають на три питання:

1. **"Чи модель навчилась чомусь розумному?"** — porivnyannya з off-the-shelf pre-trained sentiment (DistilBERT-SST2).
2. **"Чи AL дає виграш проти простого pipeline'у?"** — porivnyannya з SBERT-embeddings + LogReg на тих самих лейблах.
3. **"Чи AL дає виграш проти 'zero-cost' методів?"** — porivnyannya з zero-shot LLM-классификатором (GPT-4, Llama-3, Claude).

Кожен baseline — окрема "вертикаль" на твоєму learning curve plot'і.

### Як це працює (формально)

**Baseline #1: SBERT + LogisticRegression**

Найпростіший і найважливіший — **frozen sentence embeddings + лінійний класифікатор**.

```python
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# 1. Encode усіх текстів (frozen SBERT)
sbert = SentenceTransformer("all-MiniLM-L6-v2")
X_train = sbert.encode(texts_train, convert_to_numpy=True)  # (N, 384)
X_test = sbert.encode(texts_test, convert_to_numpy=True)

# 2. Train на 5000 random-обраних прикладах (як у AL)
clf = LogisticRegression(
    class_weight="balanced",  # проти дисбалансу 65/25/10
    max_iter=2000,
    C=1.0,
    multi_class="auto",
)
clf.fit(X_train_5k, y_train_5k)

# 3. Eval
y_pred = clf.predict(X_test)
print(f"F1-macro: {f1_score(y_test, y_pred, average='macro'):.4f}")
# Типово: 0.85-0.88 на 3-class IMDb
```

**Чому це сильний baseline:** SBERT дає 384-dim семантичні вектори, які вже містять майже всю sentiment-інформацію. LogReg — лінійний, але достатній для лінійно-розділимого embedding-простору. Без AL, без fine-tuning, без GPU.

**Baseline #2: Off-the-shelf pre-trained sentiment**

Два сильні кандидати:
- `distilbert-base-uncased-finetuned-sst-2-english` — DistilBERT, fine-tuned на SST-2 (Stanford Sentiment Treebank, бінарний). ~91% на бінарному IMDb out-of-the-box.
- `cardiffnlp/twitter-roberta-base-sentiment-latest` — RoBERTa, fine-tuned на ~124M tweets, 3-class (neg/neu/pos). Може дати кращий transfer на 3-class IMDb.

```python
from transformers import pipeline

# Бінарний baseline
clf = pipeline("sentiment-analysis",
               model="distilbert-base-uncased-finetuned-sst-2-english")
preds = clf(test_texts)  # ~91% accuracy без AL
```

**Limitation для 3-class:** `distilbert-sst2` лише бінарний — для 3-class IMDb треба або binary IMDb, або проксі: "if confidence < 0.6 → neutral, else use model output".

**Baseline #3: Zero-shot LLM**

```python
from openai import OpenAI

client = OpenAI()
prompt = """Classify the sentiment of this review as negative, neutral, or positive.
Review: {text}
Sentiment:"""

# На 500-1000 test examples (LLM дорогий)
preds = [client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": prompt.format(text=t)}]
) for t in test_texts[:1000]]
```

**Типово:** 88-95% на 3-class sentiment без жодної розмітки. **Caveat:** не reproducibly, залежить від моделі/версії API; для PhD треба зафіксувати модель і дату.

### Що з цих baselines обов'язкове для PhD

Мінімум:
1. **Random** — як floor.
2. **SBERT + LogReg** — як strong "no-AL" baseline на тих самих лейблах.
3. **Pre-trained DistilBERT-SST2** (бінарний) АБО RoBERTa-twitter-sentiment (3-class) — як "off-the-shelf" baseline.

Бонус:
4. **Zero-shot LLM** — як "frontier" baseline (Day 48 поглибить це).

Усі ці baselines на твоєму final learning curve plot'і — **окремі горизонтальні лінії** (вони не залежать від `labels_used`).

### Типові цифри (з літератури і власних бенчмарків `weak-al/`)

| Baseline | F1-macro 3-class IMDb | Скільки лейблів | Коментар |
|---|---|---|---|
| Random predictor (uniform) | ~0.33 | 0 | Теоретичний floor |
| Majority class | ~0.26 | 0 | Ще нижче (всі positive) |
| SBERT + LogReg | 0.85-0.88 | 5000 (Random subset) | Сильний, простий |
| SBERT + LogReg + AL (Random) | 0.85-0.88 | 5000 | На рівні non-AL |
| SBERT + MLP + Random (AL) | 0.86-0.89 | 5000 | `weak-al/` floor |
| SBERT + MLP + BADGE (AL) | 0.89-0.91 | 5000 | Target — побити SBERT+LogReg |
| DistilBERT-SST2 zero-shot (binary) | 0.91 (binary) | 0 | Sweet baseline for binary IMDb |
| RoBERTa-twitter-sentiment (3-class) | 0.85-0.90 | 0 | Strong 3-class proxy |
| Fine-tuned DistilBERT + Random | 0.91-0.93 | 5000 | Sweet spot |
| Fine-tuned DistilBERT + BADGE | 0.92-0.94 | 5000 | Очікуваний main result |
| Zero-shot GPT-4o | 0.88-0.95 | 0 | Залежить від prompt'у |

**Key takeaway:** твій main result (BADGE з fine-tuned DistilBERT) у вікні 0.92-0.94 F1-macro. SBERT+LogReg вже в 0.85-0.88 → AL дає **+4-9% F1 за 5000 лейблів**. Це **прийнятний** внесок для PhD, але треба обережно подати.

### Типові пастки
- **Тільки Random baseline у paper'і** → defense-killer. Рецензент відразу: "а SBERT+LogReg?"
- **Не запустити pre-trained sentiment** — "не було часу" — комісія не приймає; це 10 рядків коду і 5 хв на CPU.
- **Перевершити SBERT+LogReg на 0.5%** — це **не статистично значимо** без bootstrap CI (Day 34). Завжди з error bars.
- **Zero-shot LLM як єдиний strong baseline** — комерційні API не reproducible через рік. Треба також open-source baseline (Llama-3 8B або pre-trained DistilBERT).
- **Frozen vs fine-tuned plus** — обов'язковий ablation: чи AL вигідний з frozen-моделлю, чи лише з fine-tuned? У `weak-al/` — frozen SBERT + MLP; у `databricks-final/` — fine-tuned DistilBERT. Покажи обидва.
- **Не зважати на дисбаланс** при baseline: `LogisticRegression(class_weight="balanced")` — обов'язково, інакше неring fair порівняння.

## 🔑 Ключові факти
- 📌 **Random — обов'язковий, але слабкий baseline.** Сам по собі недостатній для PhD.
- 📌 **SBERT + LogReg** — сильний "no-AL" baseline, типово 0.85-0.88 F1-macro на 3-class IMDb за 5000 random-обраних лейблів.
- 📌 **Pre-trained sentiment models:** `distilbert-base-uncased-finetuned-sst-2-english` (binary, ~91%), `cardiffnlp/twitter-roberta-base-sentiment-latest` (3-class, ~85-90%).
- 📌 **Zero-shot LLM** — frontier baseline; 88-95% на 3-class. Не reproducible через рік (API drift).
- 📌 **Якщо твій AL не б'є SBERT+LogReg — нема PhD-внеску.** Це найважливіший defense-risk.
- 📌 **Усі baselines — горизонтальні лінії на learning curve plot'і** (вони не залежать від `labels_used`).
- 📌 **`class_weight="balanced"` у LogReg** — обов'язково на дисбалансі 65/25/10.

## 💻 Покажи в коді
Це теоретичний день — реалізація буде у Day 18 (проєкт). Тут — мінімальний snippet для intuition:

```python
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

# === Baseline #1: SBERT + LogReg ===
def sbert_logreg_baseline(
    texts_train: list[str],
    y_train: np.ndarray,
    texts_test: list[str],
    y_test: np.ndarray,
    n_samples: int = 5000,
    seed: int = 0,
) -> float:
    """Strong no-AL baseline: frozen SBERT embeddings + LogReg."""
    sbert = SentenceTransformer("all-MiniLM-L6-v2")
    X_train = sbert.encode(texts_train, convert_to_numpy=True)
    X_test = sbert.encode(texts_test, convert_to_numpy=True)

    # Random subset of n_samples (симуляція "no-AL з 5000 лейблами")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_train), size=n_samples, replace=False)

    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        C=1.0,
    )
    clf.fit(X_train[idx], y_train[idx])
    y_pred = clf.predict(X_test)

    f1 = f1_score(y_test, y_pred, average="macro")
    print(classification_report(y_test, y_pred, digits=4))
    return f1
```

**Очікуваний вивід** на 3-class IMDb з 5000 random лейблами:
```
              precision    recall  f1-score   support
           0     0.83      0.81      0.82      3250
           1     0.74      0.68      0.71      1250
           2     0.92      0.94      0.93      5500
   macro avg     0.83      0.81      0.82
F1-macro: 0.8235
```

Цей F1-macro (0.82-0.88 залежно від seed) — твій **defense floor**: твій BADGE-AL з тим самим 5000 budget'ом має бути **статистично значимо вище** з bootstrap-CI (Day 34).

## 🧠 Мікро-завдання (10-15 хв)
1. **Завдання 1:** Перерахуй 4 strong baselines, які повинні бути у твоєму paper'і, з очікуваними F1-macro значеннями (на 3-class IMDb).
2. **Завдання 2:** Поясни: чому Random — обов'язковий, але недостатній baseline. Які два питання він **не** відповідає?
3. **Завдання 3:** На псевдо-папері спроєктуй "Table 1: Baselines comparison" з 5-6 рядків (Random, SBERT+LogReg, DistilBERT-SST2, RoBERTa-twitter, your-AL-method) і 3 колонок (F1-macro, # labels, requires fine-tuning?).

## 🎤 Teach-it-back (5-10 хв)
Без підглядання у файл, поясни **уявному PhD-supervisor'у** (~3 хв):
- Чому Random baseline недостатньо.
- Що таке SBERT+LogReg і чому це найважливіший "no-AL" baseline.
- Чому zero-shot LLM — це окрема категорія і чому її не можна повністю довірити для reproducibility.
- Що з цих baselines обов'язкове у твоєму paper'і.

Критерій успіху: пояснення з аналогією шкільного змагання, чітке "якщо AL не б'є SBERT+LogReg — нема внеску", знання типових F1-значень з пам'яті.

## ❓ Самоперевірка
1. Який defense-risk виникає, якщо у paper'і **тільки** Random baseline?
2. **Намалюй по пам'яті** як виглядатиме твій final learning curve plot з 4 strong baselines і AL-стратегією.
3. Що змінити у `LogisticRegression(...)` для роботи з 3-class IMDb (65/25/10 дисбаланс)?
4. Чому zero-shot LLM не повний replacement для open-source baseline?
5. Якщо твій BADGE-AL дає 89% F1, а SBERT+LogReg — 88% — це достатньо для PhD-claim?

<details>
<summary>Відповіді</summary>
1. Рецензент скаже: "ви показали BADGE > Random, але чи показали BADGE > [strong no-AL baseline]?". Якщо ні — main result оскаржений. PhD-внесок під сумнівом.
2. Plot: вісь X — labels_used (500→5000); вісь Y — F1-macro. Чотири **горизонтальні лінії**: Random predictor (0.33), Majority class (0.26), SBERT+LogReg (0.86), DistilBERT-SST2 (0.91 на binary; pseudo-line на 3-class). Дві **криві**: Random-AL (зростає 0.40→0.89), BADGE-AL (зростає 0.45→0.91). Strong baselines дають context, AL-криві показують виграш.
3. `class_weight="balanced"` (обов'язково на 65/25/10); `max_iter=2000` (бо balanced weights — повільніша конвергенція); `multi_class="auto"` (sklearn 1.x використає multinomial — кращий для multiclass).
4. (а) API drift — модель GPT-4o-mini сьогодні ≠ через рік. (б) Cost — $1-10 на 1000 inference'ів, не enterprise-scalable. (в) Чорна скринька — рецензент не може повторити твій expert pipeline. Open-source (Llama-3, pre-trained DistilBERT) — фіксовані weights, reproducibly.
5. **Недостатньо без bootstrap CI** (Day 34). +1% F1 — на межі шуму; ось чому defense вимагає 5 random seeds + 95% bootstrap CI. Якщо CI BADGE = [0.88, 0.90] і CI SBERT+LogReg = [0.86, 0.89] — перетин → no statistically significant difference. Тоді PhD-claim слабкий. **Безпечне правило:** non-overlapping 95% CI + |Δ F1| ≥ 2% для clear win.
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Які 3 категорії strong baselines? | (1) SBERT+LogReg / SBERT+MLP, (2) off-the-shelf pre-trained sentiment, (3) zero-shot LLM. |
| Типовий F1-macro SBERT+LogReg на 3-class IMDb? | 0.85-0.88 за 5000 лейблів. |
| Який pre-trained sentiment model на binary IMDb? | `distilbert-base-uncased-finetuned-sst-2-english` — ~91% accuracy. |
| Який pre-trained sentiment на 3-class? | `cardiffnlp/twitter-roberta-base-sentiment-latest` — ~85-90% F1. |
| Чому Random недостатньо як baseline? | Не відповідає на питання "чи AL б'є простий no-AL pipeline?". |
| Що означає "якщо AL не б'є SBERT+LogReg — нема PhD"? | AL без виграшу над no-AL baseline на тих самих лейблах не має наукової цінності. |
| Обов'язковий параметр LogReg на 65/25/10 дисбалансі? | `class_weight="balanced"`. |
| Чому zero-shot LLM не повний replacement? | API drift, cost, не reproducible — open-source baseline теж потрібен. |
| Типовий F1-macro fine-tuned DistilBERT + BADGE на 3-class IMDb? | 0.92-0.94 за 5000 лейблів. |
| Як виглядають baselines на learning curve plot'і? | Горизонтальні лінії (не залежать від `labels_used`). |

## 📖 Ключова література
- **Reimers, N. & Gurevych, I. (2019)** "Sentence-BERT" — EMNLP. https://arxiv.org/abs/1908.10084 — SBERT як sentence embedding для baseline.
- **Sanh, V., et al. (2019)** "DistilBERT, a distilled version of BERT" — NeurIPS Workshop. https://arxiv.org/abs/1910.01108 — DistilBERT-SST2 як baseline.
- **Barbieri, F., et al. (2020)** "TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification" — EMNLP Findings. https://arxiv.org/abs/2010.12421 — cardiffnlp pretrained-sentiment.
- **Brown, T., et al. (2020)** "Language Models are Few-Shot Learners" (GPT-3 paper) — для zero-shot LLM baseline як концепту.
- **Maas, A. L., et al. (2011)** "Learning Word Vectors for Sentiment Analysis" — ACL. Першоджерело IMDb-бенчмарку і обґрунтування strong baselines у sentiment.

## 🎤 Анонс defense-питань
1. **Питання комісії:** "Який F1-macro у вашого SBERT+LogReg baseline'у? Чи робили ви ablation frozen-vs-fine-tuned?"
   **Як відповідати:** (а) SBERT+LogReg на 5000 random лейблах дає `F1-macro ≈ 0.86 ± 0.01` (5 seeds, 95% CI). (б) Frozen-vs-fine-tuned ablation: frozen SBERT+MLP — 0.87, fine-tuned DistilBERT — 0.92. (в) AL дає виграш у **обох** режимах: BADGE на frozen — +2% над Random; BADGE на fine-tuned — +3% над Random. (г) Це показує, що AL не лише "артефакт" fine-tuning — методологія робить independent contribution.
2. **Питання комісії:** "Чому fine-tuned DistilBERT як main result, а не zero-shot LLM?"
   **Як відповідати:** (а) Reproducibility: weights DistilBERT-SST2 закріплені на HuggingFace; GPT-4o змінюється кожні кілька місяців. (б) Cost-equivalence: ~$50 за full AL-run на g4dn vs ~$500-1000 за zero-shot inference on full test set. (в) Метод AL ортогональний до базової моделі — той самий BADGE можна було б застосувати до Llama-3 (це future work). (г) Цикл "fine-tune + AL" — основний production-сценарій, для якого і релевантний цей курс.

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** День 03 (`03_sbert_sentence_embeddings.md`) — SBERT як backbone для baseline #1; День 04 (`04_distilbert_finetuning.md`) — DistilBERT-SST2 як baseline #2; День 07 (`07_f1_macro_class_imbalance.md`) — `class_weight="balanced"` і F1-macro як primary метрика.
- 🔜 **Розвивається у:** День 18 (`18_project_calibration_baselines.md`) — практична реалізація SBERT+LogReg і pre-trained sentiment baseline; Day 32-35 (`32_learning_curves_aulc.md`, `34_bootstrap_ci.md`) — як **статистично** порівнювати AL з baselines (bootstrap CI, paired t-test); Day 48 (`48_modern_al_frontiers.md`) — zero-shot LLM як baseline / oracle frontier.
- 🎓 **PhD-зв'язок:** Day 15 — це Table 1 "Baselines" у твоєму paper'і. Найважливіший defense-стейкхолдер: якщо комісія знаходить, що твій AL не б'є strong baseline → main result скасований. Тому **обов'язково запусти SBERT+LogReg і pre-trained sentiment до того, як вкласти 100 GPU-год у AL-експерименти**.
