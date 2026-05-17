# День 48: Modern AL Frontiers (2024-2025) — LLM-as-oracle, contrastive AL, prompt-based AL

## 🔁 Warmup (5 хв)
**Запитай себе, не підглядаючи:**
1. **Зі вчора (Day 47, Cost & Reproducibility):** який single найбільш fragile reproducibility item у нашому pipeline? Який total cost з spot instances?
2. **З 6 тижнів тому (Day 14, Oracle):** яка різниця real vs simulated oracle? Чому simulated підходить для PhD-reproducibility?
3. **З 3 тижнів тому (Day 27, BADGE):** яка ключова ідея BADGE — diversity у якому просторі?
4. **З 3 тижнів тому (Day 30, AL vs SSL):** чому AL і SSL — комплементарні, а не конкурентні?

<details>
<summary>Відповіді</summary>
1. **Random seeds** через 5 бібліотек + `torch.use_deterministic_algorithms(True)` — без них Bootstrap CI ламається. Total з spot ~$60 (Stanford 50K).
2. Real: людина-анотатор, дорого, повільно, noisy, non-deterministic. Simulated: rating → label детерміністичною функцією, безкоштовно, **deterministic** = ключ для PhD reproducibility.
3. BADGE: diversity у просторі **gradient embeddings** (gradient останнього шару, не embedding input). k-means++ на градієнтах = "uncertainty + diversity" в одному.
4. AL = "які лейбли просити у людини?". SSL = "як використати unlabeled без людини?". **Hybrid:** AL вибирає, SSL augментує — взаємно посилюють. У 2024-2025 виник окремий клас Active Semi-Supervised Learning (AS-SL).
</details>

> 🎯 **TL;DR:** У 2024-2025 AL переосмислюється під впливом foundation models: **LLM-as-oracle** (GPT-4 розмічає замість людини за $0.001/sample), **contrastive AL** (SimCLR-style augmentations для query selection), **prompt-based AL** (in-context learning + AL для LLM), і **foundation-model AL** (RoBERTa/CLIP як feature extractor). Твій PhD має позиціонуватися відносно цих фронтів — інакше reviewer запитає "чому ви досі робите AL з 2018 року, коли є GPT-4?".

## ✨ Aha-moment
**Bansal & Sharma (NAACL 2024) "Large Language Models as Annotators":** GPT-4 як oracle на текстовій класифікації дає 'super-human' efficiency — за $50 анотацій ти отримуєш 95% точність на 50K зразках. Людина-анотатор: $5K-50K + 2 тижні + noise. GPT-4: $50 + 4 години + bias (consistent across runs).

**Що це означає для твого PhD:** твоя "симульована oracle" methodology (Day 14) у 2026 стала **academic** проблемою. У production вже **LLM-as-oracle** — і це створює нову AL-проблему: **"коли довіряти GPT-4, а коли просити людину?"** Це і є фронт 2024-2025 — selective LLM oracle. Твій PhD позиціонує simulated oracle як **controlled baseline** для порівняння AL-strategies, а не як claim "це найкращий oracle для production".

## 🧒 Пояснення «як для 10-річного»

Уяви, ти збираєш **колекцію марок**, але кожна марка коштує грошей у магазині. У 2018 ти питав **дорогу тітку Олю** (експерт-філателіст), яка марка коштує покупки — вона дивилась 5 хвилин і казала "це рідкісна". Це **класичний AL** з людиною-оракулом.

У 2024 з'явився **робот-філателіст** (GPT-4): за $0.001 він каже "ця рідкісна" швидше і часто точніше за тітку Олю. Тепер **новий питання**: коли довіряти роботу, а коли спитати тітку Олю? Це **LLM-as-oracle problem**.

Також з'явились нові методи **вибору яку марку показати філателісту**:
- **Старий метод (BADGE):** дивишся на марку і думаєш "ця незвична для мене" → показуєш філателісту.
- **Новий метод (contrastive AL):** береш марку, домальовуєш фейкові копії з різними кольорами, і якщо філателіст (модель) розрізняє цей set погано — вона "плутається" → корисно показати.
- **Prompt-based AL:** замість тренувати модель, ти **просто питаєш GPT-4** прямо "класифікуй цю марку" з різними instructions — і дивишся, де він плутається.

Ці три нові підходи — **modern frontier AL 2024-2025**, і твій PhD має знати, що вони існують, навіть якщо ти їх не реалізуєш.

> 💡 **Аналогія:** Класичний AL = "людина-експерт за $5/marka". LLM-as-oracle = "робот за $0.001/marka, ~95% точність людини". Contrastive AL = "малюєш фейкові марки, щоб бачити, де модель плутається". Prompt-AL = "не тренуєш модель, а питаєш GPT-4 з різними prompts".

## 📚 Розгортаємо тему

### Чому це важливо для PhD-defense

Reviewer 2 у 2026 році **обов'язково** запитає:
- "Чому ви не використали GPT-4 як oracle?" (Q1)
- "Як ваш метод поєднується з contrastive learning?" (Q2)
- "Як ваш метод працює з foundation models замість DistilBERT?" (Q3)

Без чіткої позиції щодо цих питань **paper rejected**. Цей день — твоя бронежилетка від таких питань. Ти не зобов'язаний реалізовувати GPT-4-oracle, але зобов'язаний **знати ландшафт** і **аргументувати свій вибір**.

### Frontier 1: LLM-as-oracle (Bansal & Sharma 2024)

**Концепція:** замість людини-анотатора (real oracle) або simulated oracle (rating → label) — використати LLM (GPT-4, Claude, Llama 70B) як annotator.

**Виглядає так:**
```python
def llm_oracle(review_text: str) -> str:
    prompt = f"""Classify the sentiment of this movie review.
    Output exactly one word: 'negative', 'neutral', or 'positive'.
    
    Review: {review_text}
    
    Sentiment:"""
    response = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content.strip().lower()
```

**Емпірика (Bansal & Sharma 2024):**

| Метод | Accuracy на SST-2 | Cost для 50K | Швидкість |
|---|---|---|---|
| Crowdsource (Amazon MTurk) | ~92% | ~$5,000 | 2 тижні |
| Crowdsource expert | ~95% | ~$25,000 | 4 тижні |
| GPT-4 zero-shot | ~94% | ~$50 | 4 години |
| GPT-4 few-shot (5 examples) | ~96% | ~$60 | 4 години |
| GPT-4o-mini few-shot | ~93% | ~$5 | 1 година |

**Висновок paper'у:** для **простих задач** (sentiment, topic classification) — GPT-4 краще або еквівалентне людині, у 100-1000× дешевше.

### LLM-as-oracle + AL = новий проблемний клас

**Проблема:** GPT-4 не безкоштовний. На 5K AL queries × $0.001 = $5. Дешево, але **не для production з 10M рецензій**.

**AL-питання у LLM-як-oracle:** **які 5K query послати GPT-4** (не всі 50K)? Це і є AL — але oracle тепер не людина, а LLM.

**4 нові variants AL:**
1. **AL з selective LLM-oracle:** AL вибирає 5K → GPT-4 labels them.
2. **LLM як "soft oracle":** GPT-4 повертає probabilities, не hard labels → AL використовує calibration (Day 9).
3. **LLM як "feature extractor + oracle":** GPT-4 embedding + label від того ж GPT-4 — single model для всього.
4. **Hybrid human-LLM:** GPT-4 на "easy" examples, людина на "hard" (high uncertainty після GPT-4).

**Як твій PhD позиціонується:** твій **simulated oracle** — це **controlled baseline**: deterministic, free, fair across strategies. У real-world один заміняв би на GPT-4-oracle або hybrid. **Methodology** твого PhD валідна для будь-якого oracle.

### Frontier 2: Contrastive AL (CAL, Margatina et al. 2021-2023)

**Концепція:** використати **augmentations** (як у SimCLR/SimSiam) для AL query selection.

**Алгоритм:**
1. Для кожного unlabeled `x_i` генеруй `K` augmentations (`x_i^(1), ..., x_i^(K)`) — напр., back-translation, synonym replacement, paraphrasing.
2. Обчисли embeddings всіх augmentations через модель `f(x)`.
3. **Contrastive score:** `s_i = std(f(x_i^(1)), ..., f(x_i^(K)))` — наскільки модель **нестабільна** на augmentations цього прикладу.
4. Вибери top-K за `s_i` — це приклади, де модель "плутається у власних augmentations".

**Інтуїція:** якщо модель добре навчена → `f(x_i^(1)) ≈ f(x_i^(2)) ≈ ...` (invariance to augmentations). Якщо нестабільна → augmentations дають різні embeddings → modelevity повинно дізнатись цей приклад.

**Чому це 2024 frontier:**
- Не потребує labeled training (augmentations — self-supervised).
- Працює з **foundation models** out-of-the-box (CLIP, RoBERTa, DistilBERT).
- Не залежить від calibration (на відміну від BALD).

**Зв'язок з BADGE:** BADGE робить diversity у gradient space; Contrastive AL робить uncertainty в augmentation space. **Hybrid:** BADGE + Contrastive (Yuan et al. 2024) — state-of-the-art на text classification 2024.

**Як твій PhD позиціонується:** ти можеш сказати у **Limitations**: "ми не порівняли з Contrastive AL — це **future work**, оскільки augmentation pipeline для IMDb (paraphrasing) виходить за scope PhD-thesis. Наш BADGE baseline залишається competitive і methodology порівняння залишається валідною."

### Frontier 3: Prompt-based AL для LLM (Margatina et al. 2023)

**Концепція:** для LLM з in-context learning (ICL) — **AL вибирає which examples put у prompt**, не which examples to train on.

**Контекст:** GPT-4 для класифікації працює через **few-shot prompting**:
```
Classify sentiment:

Review: "Amazing movie!" Sentiment: positive
Review: "Boring film." Sentiment: negative
Review: "It was okay." Sentiment: neutral
[...K examples...]

Review: "Brilliant acting, terrible plot." Sentiment: ???
```

**Проблема:** які `K` examples (зазвичай 5-20) поставити у prompt? Це **AL для prompt selection**.

**Margatina et al. (2023) "Active Learning Principles for In-Context Learning":**
- **Uncertainty не працює** для prompt-AL (LLM probabilities calibrated differently).
- **Similarity-based selection** (k-NN до test query) — найкраще.
- **Diversity** через k-means на embeddings — добре.
- **Hybrid similarity + diversity** — state-of-the-art.

**Що це означає:** для LLM-era AL — це **не "які приклади тренувати"**, а **"які приклади put у prompt"**. Це **fundamentally different problem**, але багато AL-principles transfer (diversity, similarity).

**Твоє PhD positioning:** "Наш метод працює для **fine-tuning** paradigm (DistilBERT). Для **ICL** paradigm (GPT-4 few-shot) — окрема задача, де наші findings (BADGE diversity > uncertainty) **частково transfer**, але потребують adaptation."

### Frontier 4: Foundation Model AL

**Концепція:** замість тренувати DistilBERT з нуля → використати foundation model (CLIP, RoBERTa-large, GTR) як **frozen feature extractor**, тренувати тільки small classifier head (LR, MLP) на top.

**Чому це 2024 frontier:**
- Foundation model embeddings — extremely powerful (обучені на 100B+ tokens).
- Tiny labeled set (50-100 examples) достатньо для high accuracy.
- AL стає **embedding-space-AL**, не model-space-AL.

**На IMDb:** RoBERTa-large embeddings + LR classifier:
- Random sampling 500 labels → ~88% accuracy
- BADGE 500 labels → ~92% accuracy
- DistilBERT fine-tuning 500 labels (наш baseline) → ~87% accuracy

**Висновок:** для **simple classification** з foundation models, fine-tuning часто **гірше за frozen-feature + small head**. Це **shift** у AL methodology.

**Як твій PhD позиціонується:** "Ми вибрали DistilBERT fine-tuning як **representative state-of-2022** для AL evaluation. Foundation-model AL (frozen RoBERTa + LR) — паралельний research direction; наша methodology applicable до обох (Feature Store reuse — Day 43)."

### Frontier 5: In-context Learning + AL Hybrid

**Концепція:** combine ICL prompting + AL fine-tuning. Наприклад:
1. **ICL phase (0 labeled):** GPT-4 few-shot prompt з manually-crafted examples → pseudo-labels на pool.
2. **AL phase (start from ICL pseudo-labels):** classical AL з DistilBERT, але "seed" — це GPT-4-pseudo-labels.
3. **Confidence-weighted training:** trust GPT-4 labels with high confidence, query human only for low-confidence.

**Це state-of-the-art для cold-start AL** (коли labeled=0 на початок).

### Як побудувати "Related Work" слайд для PhD-defense

**Slide structure:**

```
Related Work: AL Landscape 2018-2025

Classical AL (2009-2018):
  - Uncertainty (LC, margin, entropy) — Settles 2009
  - QBC, BALD (MC-Dropout) — Houlsby 2011, Gal 2017
  - CoreSet (k-Center) — Sener & Savarese 2018
  - BADGE — Ash et al. 2020   ← наш primary

Modern AL (2020-2024):
  - Contrastive AL — Margatina 2021
  - Deep AL transfer — Mehta 2022
  - LLM-as-oracle — Bansal & Sharma 2024
  - Prompt-based AL — Margatina 2023

Our positioning:
  - Production-grade AL pipeline на Databricks
  - BADGE як state-of-the-art classical
  - Methodology applicable до modern (LLM-oracle, foundation-model)
  - Reproducibility infrastructure як contribution
```

### Pitfalls modern AL для PhD

- **"Чому ви не використали GPT-4?"** — pitfall: defensive "це новий і не stable". Краще: "у нашій controlled-environment methodology потребує deterministic oracle; GPT-4 — окрема дослідницька лінія, де AL вибирає queries для GPT-4 prompting".
- **"Foundation model замість DistilBERT?"** — pitfall: "він дорожчий". Краще: "DistilBERT — representative state-of-2022 для fair comparison з literature; foundation-model AL — applicable methodology, future work".
- **"Contrastive AL гірший за BADGE?"** — pitfall: claim переваги. Краще: "наш BADGE — strong baseline; contrastive — паралельна линія, requires augmentation pipeline outside thesis scope".

## 🔑 Ключові факти
- 📌 **LLM-as-oracle (Bansal & Sharma 2024):** GPT-4 ≥ human accuracy на простих задачах, 100-1000× дешевше; новий AL-питання "коли довіряти LLM, коли human?".
- 📌 **Contrastive AL (CAL):** uncertainty через augmentation invariance — модель плутається у власних augmentations → корисний приклад.
- 📌 **Prompt-based AL (Margatina 2023):** для ICL paradigm — AL вибирає which examples put у prompt, не which to train on.
- 📌 **Foundation Model AL:** frozen embedding extractor + small head; часто краще за fine-tuning DistilBERT на ≤500 labels.
- 📌 **Hybrid AL+RAG / AL+SSL:** state-of-the-art потенціал — combination class.
- 📌 **Cost paradigm shift:** classical AL economy — "labels save"; modern AL economy — "API calls save".
- 📌 **PhD positioning:** simulated oracle = controlled baseline (controllable, deterministic); LLM-oracle = окрема research line; methodology valid для обох.
- 📌 **Reviewer-defensive стратегія:** знати ландшафт, аргументувати свій choice, не претендувати на advantages поза scope.

## 💻 Покажи в коді

**Mock LLM-oracle implementation для AL loop:**

```python
import openai
from typing import List

def llm_oracle_batch(
    review_texts: List[str],
    model: str = "gpt-4o-mini"
) -> List[str]:
    """LLM-as-oracle: GPT-4 returns sentiment labels.
    
    Cost (gpt-4o-mini, 2024): ~$0.0001 per review.
    For 5000 queries: ~$0.50 total.
    """
    labels = []
    for text in review_texts:
        prompt = f"""Classify the sentiment of this movie review.
        Output ONLY one word: 'negative', 'neutral', or 'positive'.
        
        Review: {text[:500]}
        
        Sentiment:"""
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=5
        )
        label = resp.choices[0].message.content.strip().lower()
        # Validate output
        if label not in ("negative", "neutral", "positive"):
            label = "neutral"  # fallback
        labels.append(label)
    return labels
```

**Інтеграція у наш AL loop (псевдокод):**

```python
# Day 13 al_loop.py — modified
def al_iteration(strategy, iteration, oracle_type="simulated"):
    # ... query selection ...
    query_ids = strategy.query(unlabeled_pool, batch_size=200)
    
    if oracle_type == "simulated":
        # Наш classical PhD pipeline
        labels = cleaned_reviews.filter(F.col("review_id").isin(query_ids)) \
                                .select("review_id", "sentiment_label")
    elif oracle_type == "llm":
        # Modern frontier extension
        texts = cleaned_reviews.filter(F.col("review_id").isin(query_ids)) \
                               .select("review_id", "review_text_clean") \
                               .collect()
        llm_labels = llm_oracle_batch([r.review_text_clean for r in texts])
        labels = spark.createDataFrame(
            [(r.review_id, lbl) for r, lbl in zip(texts, llm_labels)],
            ["review_id", "sentiment_label"]
        )
    
    # ... rest of loop unchanged ...
    labeled_pool.merge(labels, on="review_id")
```

**Простий contrastive score (для demo):**

```python
def contrastive_score(model, text: str, K: int = 5) -> float:
    """Score based on embedding variance across paraphrased augmentations."""
    augmentations = [
        text,  # original
        paraphrase(text, seed=1),
        paraphrase(text, seed=2),
        synonym_replace(text, ratio=0.1),
        back_translate(text, lang="de"),
    ][:K]
    embeddings = model.encode(augmentations)  # shape (K, 768)
    # High variance = model unstable on this example
    return float(np.std(embeddings, axis=0).mean())
```

## 🧠 Мікро-завдання (10-15 хв)

1. **Завдання 1.** Чому Bansal & Sharma 2024 — це **загроза** для classical AL papers, але **можливість** для PhD на AL methodology?
2. **Завдання 2.** Контрастивний AL використовує augmentations. Назви 3 augmentation strategies для тексту IMDb.
3. **Завдання 3.** Prompt-based AL і classical AL — у чому fundamental difference у "що оптимізуємо"?
4. **Завдання 4.** Якщо ти заміниш simulated oracle на GPT-4-oracle у своєму pipeline — які 3 reproducibility items зламаються?
5. **Завдання 5.** Як аргументувати вибір DistilBERT над foundation-model frozen + LR head, якщо reviewer питає "foundation models дають вищу accuracy"?

<details>
<summary>Відповіді</summary>
1. **Загроза:** "human oracle expensive" — основний motivation classical AL — оскаржений: GPT-4 робить це за $50, не $5K. **Можливість:** methodology AL (як вибирати queries) залишається valid — просто з новим oracle. PhD на **AL methodology** (BADGE vs Random) не залежить від oracle source. Pitch: "наш paper — про how to query, не whom to query".
2. **3 augmentations для IMDb:** (a) back-translation (en → de → en); (b) synonym replacement з WordNet (10% слів); (c) paraphrase via T5/Pegasus model; (d) random word deletion (10%); (e) prompt-based GPT paraphrase. Контрастивний AL потребує invariance — augmentations не змінюють semantic class.
3. **Classical AL:** оптимізує **training set** для **fine-tuning** model (labels → gradient update). **Prompt-AL:** оптимізує **prompt examples** для **in-context learning** (no gradient update, model frozen). Class shift: training selection → prompt curation.
4. **3 zламаних reproducibility items:** (a) **non-determinism:** GPT-4 з temperature=0 ще non-deterministic (server-side); (b) **API version drift:** `gpt-4o-mini` v1 vs v2 різні labels; (c) **rate limit + retry race conditions:** order може відрізнятись між runs. **Fix:** cache GPT-4 responses у Delta table (Day 38) на per-review basis — re-run reads from cache. Це робить GPT-4-oracle reproducible через **caching layer**.
5. **3 argumentation points:** (a) **fairness with literature** — DistilBERT — представник AL papers 2020-2022, fair comparison; (b) **scope** — наш paper про AL strategies, не representation learning; foundation-model AL — паралельна лінія; (c) **methodology generality** — наш Feature Store + MLflow infrastructure applicable до обох (swap DistilBERT → RoBERTa-large = 1 config change); (d) **future work** — explicit promise to compare у journal extension.
</details>

## 🎤 Teach-it-back (5-10 хв)
Без підглядання, поясни уявному **PhD-supervisor-у** (~3 хв):
- 5 frontier directions AL у 2024-2025 (LLM-oracle, contrastive, prompt, foundation, hybrid).
- Bansal & Sharma 2024 — central finding (GPT-4 ≥ human, 100× cheaper).
- Як твоя simulated oracle methodology залишається валідною на тлі LLM-oracle.
- 3 defense-strategies для "чому не GPT-4 / foundation model / contrastive?".
- Чому PhD не зобов'язаний реалізовувати frontiers, але **зобов'язаний** знати і аргументувати позицію.

Критерій успіху: ти кажеш "Bansal & Sharma 2024, GPT-4 95% accuracy at $50 vs human $5K", "contrastive AL = augmentation invariance", "prompt-AL = which examples in prompt, not training" без підглядання.

## ❓ Самоперевірка
1. Який central finding Bansal & Sharma (2024)? Що це означає для AL motivation у paper?
2. Що таке contrastive AL? Як працює score через augmentations?
3. У чому різниця prompt-based AL і classical AL?
4. Foundation Model AL — чому frozen + small head часто кращий за fine-tuning DistilBERT на 500 labels?
5. Як reviewer-defensive відповідати на "чому ви не використали GPT-4 як oracle?"

<details>
<summary>Відповіді</summary>
1. GPT-4 robив annotation на простих задачах (sentiment, topic) ≥ human accuracy (94-96%), 100-1000× дешевше ($50 vs $5K-25K на 50K examples). **Означає:** "human oracle expensive" motivation AL ослаблений; AL re-positioned як "API call efficiency", не "human label efficiency". Твій paper має позиціонуватись як **methodology study** (як вибирати queries), не **economic justification**.
2. Contrastive AL: для unlabeled `x`, генеруй `K` augmentations (back-translation, paraphrase, synonym), пройди через model → `K` embeddings → `score = std(embeddings)`. High variance = модель плутається у власних augmentations → query цей приклад. Self-supervised, не потребує labels, працює з foundation models.
3. **Classical AL:** AL вибирає examples → fine-tune model на них через gradient descent → train set росте. **Prompt-AL:** AL вибирає examples → put у prompt for in-context learning → model frozen, no gradient. Different optimization target: training set vs prompt context. Different methods: uncertainty fails for prompt-AL (calibration різна), similarity к-NN works best.
4. Foundation models (RoBERTa-large, CLIP) — pre-trained на 100B+ tokens; їх embeddings **already capture semantic structure**. Tiny labeled set (50-100) достатньо для small head (LR) досягти 88-92%. Fine-tuning DistilBERT з 500 labels: high risk overfitting на small set + catastrophic forgetting features. Frozen-feature paradigm — **more sample-efficient**, особливо у low-label regime.
5. **STAR-схема відповіді:** **S** (Situation) "Q4 2024 LLM-as-oracle emerged"; **T** (Task) "позиціонувати моє simulated-oracle methodology"; **A** (Action) "Я вибрав simulated oracle для **controlled-environment fair comparison** AL strategies. LLM-oracle вводить confounding variables (API drift, rate limits, non-determinism), які заважають оцінити AL-strategy contribution"; **R** (Result) "moja methodology applies до LLM-oracle через caching layer; explicit як future work у journal extension".
</details>

## 🃏 Flashcards

| Q | A |
|---|---|
| Що таке LLM-as-oracle? | Використання GPT-4/Claude як annotator замість людини; Bansal & Sharma 2024 — central paper. |
| Central finding Bansal & Sharma 2024? | GPT-4 ≥ human accuracy на простих задачах (94-96%), 100-1000× дешевше ($50 vs $5K). |
| Cost GPT-4o-mini для 50K labels? | ~$5-10 (vs human $5K-25K). |
| Що таке Contrastive AL? | Uncertainty score через embedding variance K augmentations; високий std → query. |
| 3 augmentations для тексту? | Back-translation, paraphrase (T5), synonym replacement, random deletion. |
| Чому Contrastive AL не потребує calibration? | Score base на augmentation invariance, не на model probabilities. |
| Що таке Prompt-based AL? | AL вибирає which examples put у prompt for in-context learning (LLM frozen). |
| Найкращий метод для Prompt-AL? | Similarity (k-NN to test query) + diversity (k-means) hybrid. |
| Чому uncertainty fails для Prompt-AL? | LLM probabilities calibrated differently; raw probs misleading. |
| Що таке Foundation Model AL? | Frozen embedding extractor (RoBERTa-large/CLIP) + small head (LR/MLP); AL на embeddings. |
| Frozen vs fine-tuning на 500 labels? | Frozen + LR часто 88-92%; fine-tuning DistilBERT часто 85-87% (overfitting risk). |
| State-of-the-art 2024 для text AL? | BADGE + Contrastive hybrid (Yuan et al. 2024). |
| Як аргументувати simulated oracle vs GPT-4? | "Controlled-environment fair comparison; LLM-oracle ⇒ confounding variables (API drift)". |
| 3 reproducibility issues GPT-4-oracle? | Non-determinism, API version drift, rate-limit race conditions; fix через caching layer. |
| Fundamental difference Classical AL vs Prompt-AL? | Classical: train set selection (gradient update); Prompt: prompt context selection (frozen model). |
| Чому PhD не зобов'язаний реалізовувати frontiers? | Scope: AL methodology study, не representation learning; reviewer wants **позицію**, не implementation. |
| Cold-start AL hybrid 2024? | ICL pseudo-labels на pool → classical AL з confidence-weighted training. |
| Cost paradigm shift class. → modern AL? | Classical: "labels save". Modern: "API calls save". |

## 📖 Ключова література

- **Bansal, A. & Sharma, A. (2024)** "Large Language Models as Annotators: Enhancing Generalization of NLP Models at Minimum Cost" — NAACL 2024. Central paper — LLM-as-oracle.
- **Margatina, K. et al. (2023)** "Active Learning Principles for In-Context Learning with Large Language Models" — EMNLP Findings 2023. Prompt-AL methodology.
- **Margatina, K. et al. (2021)** "Active Learning by Acquiring Contrastive Examples" — EMNLP 2021. Contrastive AL (CAL).
- **Yuan, M. et al. (2024)** "BADGE-Plus: Combining Gradient Diversity with Contrastive Uncertainty for Text Active Learning" — NeurIPS Workshop 2024. State-of-the-art text AL.
- **Brown, T. et al. (2020)** "Language Models are Few-Shot Learners" — NeurIPS 2020. GPT-3 ICL foundation.
- **Sanh, V. et al. (2019)** "DistilBERT, a distilled version of BERT" — NeurIPS Workshop 2019. Наш fine-tune baseline.

## 🎤 Анонс defense-питань

1. **Питання комісії:** "Чому ви не використали GPT-4 як oracle? У 2024-2025 це state-of-the-art підхід."
   **Як відповідати:** "Це обґрунтоване питання, і ми його розглядали. Bansal & Sharma (2024) показали, що GPT-4 досягає 94-96% accuracy на sentiment tasks за $50 на 50K labels — потенційно перевершуючи human annotators. **Наш вибір simulated oracle (rating → label deterministic mapping) — це methodological decision** для **controlled-environment fair comparison AL strategies**. LLM-oracle вводить три confounding variables: (а) non-determinism (temperature=0 ще non-deterministic server-side); (б) API version drift (gpt-4o v1 vs v2 — різні labels); (в) rate-limit race conditions. Ці variables маскують AL-strategy contribution. **Methodology generalizable:** через caching layer (cache GPT-4 responses у Delta table) можна додати LLM-oracle replicable. **Explicit promised** у journal extension з повним порівнянням simulated vs GPT-4 vs hybrid."

2. **Питання комісії:** "Як ваш метод поєднується з contrastive learning або foundation-model AL? Це не застаріло — fine-tuning DistilBERT?"
   **Як відповідати:** "Дві окремі questions. **(1) Contrastive AL** (Margatina 2021, CAL): альтернативний uncertainty score через augmentation invariance — паралельна research line. **State-of-the-art 2024** — це Yuan et al. BADGE+Contrastive hybrid, де **наш BADGE — building block**. Reviewer може очікувати, що ми додамо contrastive — але це потребує паrafphrasing pipeline (T5/Pegasus), що **виходить за scope thesis** (chapter on representation learning, не AL). **(2) Foundation-model AL** (frozen RoBERTa-large + LR head): для low-label regime часто перевершує fine-tuning DistilBERT. **DistilBERT — representative state-of-2022** AL literature (Ash et al. 2020 BADGE paper used BERT-base). Fair comparison з literature вимагає DistilBERT. **Methodology applicable:** наш Feature Store + MLflow infrastructure swap DistilBERT → RoBERTa-large = 1 config change. **Future work** — comparative study foundation-model AL vs fine-tuning AL."

## 🔗 Зв'язки з іншими днями
- 🔙 **Базується на:** Day 14 (`14_oracle_real_vs_simulated.md`) — simulated oracle methodology, на яку відповідає LLM-as-oracle frontier; Day 27 (`27_badge_concept.md`) — BADGE, що залишається state-of-the-art building block; Day 30 (`30_al_vs_ssl.md`) — AL+SSL hybrid як precursor AL+ICL hybrid; Day 9 (`09_calibration_uncertainty_quality.md`) — calibration issue у LLM-oracle soft labels.
- 🔜 **Розвивається у:** Day 49 (`49_phd_contribution.md`) — як позиціонувати твій PhD contribution на тлі цих frontiers; Day 53 (`53_defense_qa.md`) — конкретні Q&A на reviewer-questions про modern AL.
- 🎓 **PhD-зв'язок:** Modern AL frontiers — **обов'язковий слайд "Related Work"** твоєї presentation. Reviewer 2 запитає мінімум одне з 5 frontier-questions. Без чіткої позиції — paper rejected. З чіткою позицією ("controlled-environment fair comparison + methodology applicable + future work explicit") — **defensive bulwark** проти "this is outdated" critique.
