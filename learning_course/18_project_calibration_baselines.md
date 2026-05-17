# День 18 [🛠 ПРОЄКТНИЙ]: Calibration DistilBERT + сильні baselines

## 🧠 Recall warmup (5 хв)
1. **Формула ECE (День 09):** яка формула Expected Calibration Error, з яких bins вона рахується?
2. **Temperature scaling (День 09):** як працює `p = softmax(z/T)`, де навчається `T`?
3. **Pre-trained sentiment (День 15):** як виглядає назва `distilbert-base-uncased-finetuned-sst-2-english` і яку accuracy він дає на binary IMDb без fine-tuning?
4. **Strong baselines (День 15):** чому "якщо AL не б'є SBERT+LogReg на тих самих лейблах — нема PhD-внеску"?
5. **Stratified seed (День 17):** на 3-class IMDb (65/25/10), що поверне `StratifiedShuffleSplit(train_size=500)` і чим це відрізняється від balanced 167/167/166?

<details>
<summary>Відповіді</summary>
1. `ECE = Σ_m (|B_m|/n) · |acc(B_m) - conf(B_m)|`, `M=10-15` bins рівної ширини на `[0, 1]`.
2. Логіти діляться на температуру: `p = softmax(z/T)`. `T` навчається на val set'і мінімізацією NLL як скаляр (фіксуються ваги моделі). Типово `T* ≈ 1.5-2.5` для DistilBERT.
3. `distilbert-base-uncased-finetuned-sst-2-english` — DistilBERT fine-tuned на SST-2 (бінарний sentiment). ~91% accuracy на binary IMDb out-of-the-box.
4. AL без виграшу над strong no-AL baseline на тих самих лейблах = немає наукової новизни. Рецензент відразу скаже "ваш AL марний, бо SBERT+LogReg досягає того ж за 0 GPU-год".
5. `StratifiedShuffleSplit` — proportional → ~325 pos / 125 neg / 50 neu. Balanced 167/167/166 — рівна кількість на клас, гарантує мінімум для minority neutral.
</details>

## 🎯 Ціль дня
Натренувати DistilBERT на малому stratified seed (500 прикладів), виміряти ECE на test set, застосувати temperature scaling, порівняти калібровані ймовірності з некаліброваними. Додати **два strong baselines**: SBERT+LogReg і pre-trained `distilbert-base-uncased-finetuned-sst-2-english`. У кінці — таблиця "Baselines Comparison" з F1-macro і ECE.

## ⏱ Час
~3-4 години (з GPU тренуванням; на CPU може бути 6-8 год; найдорожчий компонент — DistilBERT fine-tuning на 500 прикладах).

## 📋 Передумови
- Дні 09 (calibration), 15 (baselines), 17 (stratification) пройдені.
- Активоване середовище `.venv` у репозиторії.
- Встановлені: `transformers`, `torch`, `sentence-transformers`, `scikit-learn`, `matplotlib`.
- GPU доступний (T4 / A10 / M1 Pro з MPS) **або** CPU + 500-seed (не більше, інакше навчання забере >6 год).
- Кеш SBERT-ембедінгів з Day 05 — `weak-al/data/cache/imdb_train.npy`, `imdb_test.npy`.
- IMDb-data завантажена через `weak_al.data.loaders.load_imdb()`.

## 🛠 План дій

### Крок 1: Stratified seed і fine-tune DistilBERT (60-90 хв)

- [ ] Створи скрипт `experiments/day18_calibrate_baselines.py`.
- [ ] Завантаж IMDb-data і split на train / test:
```python
from weak_al.data.loaders import load_imdb
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

texts_train, y_train, texts_test, y_test = load_imdb()  # 3-class IMDb
y_train, y_test = np.array(y_train), np.array(y_test)
print(f"Train: {len(texts_train)}, Test: {len(texts_test)}")
print(f"Class distribution: {np.bincount(y_train)}")  # очікувано [25K, 10K, 65K] на 100K Kaggle
```

- [ ] Збери **balanced seed** з 167/167/166 (а не proportional):
```python
def balanced_stratified_seed(y, n_per_class=167, seed=42):
    rng = np.random.default_rng(seed)
    seed_idx = []
    for c in np.unique(y):
        class_idx = np.where(y == c)[0]
        n_take = min(n_per_class, len(class_idx))
        seed_idx.extend(rng.choice(class_idx, size=n_take, replace=False))
    return np.array(seed_idx)

seed_idx = balanced_stratified_seed(y_train, n_per_class=167, seed=42)
print(f"Seed size: {len(seed_idx)}, distribution: {np.bincount(y_train[seed_idx])}")
# Очікувано: 167/167/166
```

- [ ] Fine-tune DistilBERT на seed (стандартні гіперпараметри, Day 04):
```python
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer
)
import torch
from torch.utils.data import Dataset

class IMDbDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_len)
        self.labels = labels
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item
    def __len__(self):
        return len(self.labels)

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=3
)

texts_seed = [texts_train[i] for i in seed_idx]
y_seed = y_train[seed_idx]
train_ds = IMDbDataset(texts_seed, y_seed.tolist(), tokenizer)
test_ds = IMDbDataset(texts_test, y_test.tolist(), tokenizer)

args = TrainingArguments(
    output_dir="experiments/day18_distilbert",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    learning_rate=2e-5,
    warmup_ratio=0.1,
    weight_decay=0.01,
    fp16=torch.cuda.is_available(),
    seed=42,
    logging_steps=10,
    save_strategy="no",
)
trainer = Trainer(model=model, args=args, train_dataset=train_ds)
trainer.train()  # ~5-15 хв на GPU, 60+ хв на CPU
```

- [ ] Збережи запис у `📝 Журнал`: час тренування, фінальний train_loss.

### Крок 2: ECE на test set до калібровки (30 хв)

- [ ] Отримай logits на test set:
```python
def get_logits(model, dataset, batch_size=32, device="cuda"):
    model.eval()
    all_logits = []
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            outputs = model(**inputs)
            all_logits.append(outputs.logits.cpu().numpy())
    return np.concatenate(all_logits, axis=0)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
logits_test = get_logits(model, test_ds, device=device)        # (N_test, 3)
probs_test = torch.softmax(torch.tensor(logits_test), dim=-1).numpy()
preds_test = probs_test.argmax(axis=1)
```

- [ ] Імплементуй ECE з `M=15` bins:
```python
def expected_calibration_error(probs, y_true, n_bins=15):
    """Compute ECE = Σ_m (|B_m|/n) · |acc(B_m) − conf(B_m)|."""
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == y_true).astype(float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        acc_bin = accuracies[mask].mean()
        conf_bin = confidences[mask].mean()
        ece += (mask.sum() / len(probs)) * abs(acc_bin - conf_bin)
    return ece

ece_pre = expected_calibration_error(probs_test, y_test)
print(f"ECE before calibration: {ece_pre:.4f}")
# Очікувано: 0.08-0.15 (DistilBERT over-confident)
```

- [ ] Збережи **reliability diagram** у `experiments/day18_distilbert/reliability_pre.png`:
```python
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

# Для multiclass — беремо top-1 confidence
top1_conf = probs_test.max(axis=1)
top1_correct = (preds_test == y_test).astype(int)

prob_true, prob_pred = calibration_curve(top1_correct, top1_conf, n_bins=15)
plt.plot([0, 1], [0, 1], "k:", label="Perfect")
plt.plot(prob_pred, prob_true, "s-", label="DistilBERT")
plt.xlabel("Mean predicted confidence")
plt.ylabel("Empirical accuracy")
plt.title(f"Reliability diagram (ECE = {ece_pre:.4f})")
plt.legend()
plt.savefig("experiments/day18_distilbert/reliability_pre.png")
plt.close()
```

- [ ] Запиши `ece_pre` у журнал.

### Крок 3: Temperature scaling і ECE після (30 хв)

- [ ] Розділи test → val_calib (для T) і test_eval (для остаточної ECE), 50/50:
```python
n_test = len(y_test)
rng = np.random.default_rng(42)
val_idx = rng.choice(n_test, size=n_test // 2, replace=False)
eval_idx = np.setdiff1d(np.arange(n_test), val_idx)

logits_val = logits_test[val_idx]
y_val = y_test[val_idx]
logits_eval = logits_test[eval_idx]
y_eval = y_test[eval_idx]
```

- [ ] Навчи `T*` мінімізацією NLL на val:
```python
import torch.nn.functional as F

def fit_temperature(logits_val, y_val, lr=0.01, n_iter=200):
    """Optimize scalar T to minimize NLL."""
    logits = torch.tensor(logits_val, dtype=torch.float32)
    labels = torch.tensor(y_val, dtype=torch.long)
    T = torch.tensor(1.0, requires_grad=True)

    optimizer = torch.optim.LBFGS([T], lr=lr, max_iter=n_iter)
    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / T, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return T.item()

T_star = fit_temperature(logits_val, y_val)
print(f"Learned T*: {T_star:.4f}")  # Очікувано 1.5-2.5
```

- [ ] Перерахуй ECE на test_eval з калібровкою:
```python
probs_eval_pre = F.softmax(torch.tensor(logits_eval), dim=-1).numpy()
probs_eval_post = F.softmax(torch.tensor(logits_eval) / T_star, dim=-1).numpy()

ece_pre_eval = expected_calibration_error(probs_eval_pre, y_eval)
ece_post_eval = expected_calibration_error(probs_eval_post, y_eval)
print(f"ECE (pre-calib):  {ece_pre_eval:.4f}")
print(f"ECE (post-calib): {ece_post_eval:.4f}")
print(f"ECE reduction: {(ece_pre_eval - ece_post_eval) / ece_pre_eval * 100:.1f}%")
```

- [ ] Збережи `reliability_post.png` для tile-comparison.
- [ ] Перевір: **accuracy не змінилася** після калібровки:
```python
from sklearn.metrics import accuracy_score
acc_pre = accuracy_score(y_eval, probs_eval_pre.argmax(axis=1))
acc_post = accuracy_score(y_eval, probs_eval_post.argmax(axis=1))
assert acc_pre == acc_post, "Temperature scaling has changed argmax!"
print(f"Accuracy preserved: {acc_pre:.4f}")
```

### Крок 4: Сильні baselines на тому ж test set (45 хв)

#### Baseline #1: SBERT + LogReg

```python
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

# Use cached SBERT embeddings if available
try:
    X_train_sbert = np.load("weak-al/data/cache/imdb_train.npy")
    X_test_sbert = np.load("weak-al/data/cache/imdb_test.npy")
except FileNotFoundError:
    sbert = SentenceTransformer("all-MiniLM-L6-v2")
    X_train_sbert = sbert.encode(texts_train, convert_to_numpy=True)
    X_test_sbert = sbert.encode(texts_test, convert_to_numpy=True)

# Train LogReg on the same seed 167/167/166
clf_logreg = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    C=1.0,
)
clf_logreg.fit(X_train_sbert[seed_idx], y_train[seed_idx])

y_pred_logreg = clf_logreg.predict(X_test_sbert)
f1_logreg = f1_score(y_test, y_pred_logreg, average="macro")
print(f"SBERT + LogReg F1-macro: {f1_logreg:.4f}")
print(classification_report(y_test, y_pred_logreg, digits=4))
```

#### Baseline #2: Pre-trained `distilbert-sst2` (binary)

```python
from transformers import pipeline

sst2 = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=0 if torch.cuda.is_available() else -1,
    truncation=True,
    max_length=256,
    batch_size=32,
)

# Note: binary model → potential proxy mapping for 3-class
preds_sst2_raw = sst2(texts_test[:5000])  # на 5K для швидкості
# Бінарне передбачення: POSITIVE / NEGATIVE
# Проксі для 3-class: confidence < 0.6 → neutral, else use prediction
preds_sst2 = []
for p in preds_sst2_raw:
    if p["score"] < 0.6:
        preds_sst2.append(1)  # neutral
    elif p["label"] == "POSITIVE":
        preds_sst2.append(2)  # positive
    else:
        preds_sst2.append(0)  # negative
preds_sst2 = np.array(preds_sst2)

f1_sst2 = f1_score(y_test[:5000], preds_sst2, average="macro")
print(f"Pre-trained DistilBERT-SST2 (proxy 3-class) F1-macro: {f1_sst2:.4f}")
```

#### Зведена таблиця

```python
import pandas as pd
results = pd.DataFrame([
    {"Method": "Pre-trained DistilBERT-SST2 (proxy)", "F1-macro": f1_sst2, "ECE": "n/a", "Labels": 0},
    {"Method": "SBERT + LogReg (balanced)", "F1-macro": f1_logreg, "ECE": "n/a", "Labels": 500},
    {"Method": "Fine-tuned DistilBERT (pre-calib)", "F1-macro": f1_score(y_eval, probs_eval_pre.argmax(axis=1), average="macro"), "ECE": ece_pre_eval, "Labels": 500},
    {"Method": "Fine-tuned DistilBERT (post-calib)", "F1-macro": f1_score(y_eval, probs_eval_post.argmax(axis=1), average="macro"), "ECE": ece_post_eval, "Labels": 500},
])
print(results.to_string(index=False))
results.to_csv("experiments/day18_distilbert/baselines_table.csv", index=False)
```

## 📝 Журнал спостережень
```
Дата: ____
Seed розподіл (167/167/166): ____ / ____ / ____
Час DistilBERT fine-tune (3 epochs, batch=16): ____ хв на ____ (GPU/CPU)
Final train_loss: ____

ECE on test set (pre-calibration): ____
T* (learned on val_calib): ____
ECE on test set (post-calibration): ____
ECE reduction (%): ____

Accuracy preserved after temperature scaling? ____ (так/ні)

Baselines:
  SBERT + LogReg F1-macro: ____
  Pre-trained DistilBERT-SST2 F1-macro (3-class proxy on 5K test): ____
  Fine-tuned DistilBERT F1-macro (pre-calib): ____
  Fine-tuned DistilBERT F1-macro (post-calib): ____

Що несподівано: ____
Що зрозумів краще: ____
Питання, що залишились: ____
```

## 🎓 PhD-зв'язок
Ця таблиця "baselines comparison з калібровкою" — **слайд "Baselines" і слайд "Calibration"** у твоєму paper'і:

- **F1-macro колонка** — defense-доказ, що твій fine-tuned DistilBERT не "марно жере GPU" в porivnyanni із SBERT+LogReg. Очікувано: DistilBERT на 167/167/166 seed дає **0.78-0.82** F1-macro (модель замала, мало даних); SBERT+LogReg — **0.85-0.88**. **На 500-seed SBERT+LogReg може бути сильнішим за fine-tuned DistilBERT!** Це інтуїтивний "surprise", але це **очікувано** на малому labeled pool — DistilBERT потребує більше даних, щоб розкритися.
- **ECE колонка** — defense-доказ, що ти серйозно ставишся до калібровки перед AL. Очікувано: pre-calib ECE = 0.10-0.15 (over-confident); post-calib ECE = 0.03-0.06 (acceptable for PhD).
- **T*** — гіперпараметр, що зберігається разом з checkpoint'ом моделі і **застосовується перед entropy/margin/LC scoring у AL** (Day 21).

**Цей експеримент — обов'язковий "smoke test"** перед запуском повного AL-pipeline. Якщо тут ECE post-calib > 0.10 → треба міняти модель або калібровку (Platt scaling, isotonic regression). Якщо тут SBERT+LogReg сильніший за fine-tuned DistilBERT навіть на 5000 лейблах → AL pipeline має бути на SBERT+MLP, не на DistilBERT.

## ❓ Контрольні питання після проєкту
1. Яким був ECE до калібровки? Які значення T* і ECE після? На скільки % зменшився ECE?
2. Чи зберіглася accuracy після temperature scaling? Чому це обов'язковий sanity-check?
3. Хто переміг на 500-seed: SBERT+LogReg чи fine-tuned DistilBERT? Чому?
4. Чому pre-trained DistilBERT-SST2 — лише proxy на 3-class IMDb, і яку схему конверсії binary→3-class ти використав?
5. Який висновок для подальшого AL-pipeline робиш на основі цього baselines-comparison?
