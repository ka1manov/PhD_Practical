# weak-al — Active Learning Research Toolkit

A clean, reproducible codebase for comparing 5 Active Learning strategies on
AGNews (4-class news categorisation) and IMDb (binary sentiment) datasets.

## Design philosophy

| Component | Choice | Reason |
|-----------|--------|--------|
| Embeddings | `all-MiniLM-L6-v2` (384-dim) | Pre-computed once, cached as `.npy`; avoids repeated BERT fine-tuning |
| Classifier | 3-layer MLP (PyTorch) | Fast AL iterations; MC-Dropout natively supported |
| Backend | MPS (M1 Pro) → CUDA → CPU | Automatic fallback |

## Project layout

```
weak-al/
├── src/weak_al/
│   ├── data/          loaders.py, embeddings.py
│   ├── models/        mlp.py  (train_mlp, predict_proba, predict_proba_mc)
│   ├── al_strategies/ base, uncertainty, qbc, badge, coreset, bald
│   ├── oracle/        auto.py (AutoOracle)
│   ├── evaluation/    metrics.py (compute_aulc, evaluate)
│   └── al_loop.py     ALRunner
├── notebooks/         one .ipynb per strategy
├── configs/           agnews.yaml, imdb.yaml
├── tests/             test_strategies.py
└── pyproject.toml
```

## AL strategies

| Strategy | Class | Key idea |
|----------|-------|----------|
| Random | `RandomSampling` | Uniform random baseline |
| Least Confidence | `LeastConfidence` | Query lowest max-prob examples |
| Margin Sampling | `MarginSampling` | Query smallest top-2 class margin |
| Entropy Sampling | `EntropySampling` | Query highest predictive entropy |
| QBC | `QueryByCommittee` | 5-member MLP ensemble; vote entropy |
| BALD | `BALD` | MC-Dropout mutual information |
| BADGE | `BADGE` | Gradient embeddings + k-means++ |
| CoreSet | `CoreSet` | k-Center greedy in embedding space |

## Quick start

```bash
# Install (editable)
pip install -e .

# Run tests
pytest tests/ -v

# Launch a notebook
jupyter lab notebooks/nb_uncertainty.ipynb
```

## Embedding cache

Embeddings are cached in `data/cache/` as `{dataset}_{split}.npy`.
On the first run they are computed automatically (takes ~2 min per dataset
on an M1 Pro with MPS).

## Configuration

Edit `configs/agnews.yaml` or `configs/imdb.yaml` to change:

- `budget` — total label budget
- `batch_size` — labels per AL iteration
- `initial_seed` — stratified initial labeled set size
- `epochs` — MLP training epochs per iteration
- `seeds` — list of random seeds for averaging

## Notebooks

Each notebook follows the same structure:

1. Load embeddings (compute + cache on first run)
2. Run AL loop for all strategy variants + Random baseline
3. Plot learning curves (F1-macro vs. #labeled) for AGNews and IMDb side-by-side
4. Report AULC in a summary table

| Notebook | Strategy |
|----------|----------|
| `nb_uncertainty.ipynb` | LeastConfidence, MarginSampling, EntropySampling, Random |
| `nb_qbc.ipynb` | QueryByCommittee vs. Random |
| `nb_badge.ipynb` | BADGE vs. Random |
| `nb_coreset.ipynb` | CoreSet vs. Random |
| `nb_bald.ipynb` | BALD vs. Random |
