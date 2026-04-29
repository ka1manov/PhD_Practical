"""
Comparison: Passive Learning (No AL) vs All 5 AL Strategies
Generates all plots and saves results to JSON for notebook embedding.
"""
import sys, json, time
sys.path.insert(0, '/Users/kostiantyn.minkov/PycharmProjects/PhD_Practical/weak-al/src')
import os; os.chdir('/Users/kostiantyn.minkov/PycharmProjects/PhD_Practical/weak-al')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

from weak_al.data.loaders import load_agnews, load_imdb
from weak_al.data.embeddings import compute_embeddings
from weak_al.models.mlp import train_mlp, predict_proba
from weak_al.al_strategies import (LeastConfidence, MarginSampling, EntropySampling,
                                    RandomSampling, QueryByCommittee, BADGE, CoreSet, BALD)
from weak_al.oracle.auto import AutoOracle
from weak_al.al_loop import ALRunner
from weak_al.evaluation.metrics import compute_aulc, evaluate
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit

CACHE = Path('data/cache')
BUDGET, BATCH, SEED_SIZE, EPOCHS, SEED = 300, 20, 20, 40, 0
sns.set_style('whitegrid')

# ── palette ────────────────────────────────────────────────────────────────────
PAL = {
    'Full Supervised': '#2d2d2d',
    'Passive (1-shot)': '#e69f00',
    'Random AL':       '#888888',
    'Margin':          '#0072b2',
    'Entropy':         '#56b4e9',
    'LeastConf':       '#009e73',
    'QBC':             '#cc79a7',
    'BADGE':           '#d55e00',
    'CoreSet':         '#f0e442',
    'BALD':            '#e74c3c',
}

# ── 1. Load data ───────────────────────────────────────────────────────────────
print("Loading embeddings...", flush=True)
ag_tr_t, ag_tr_l, ag_te_t, ag_te_l = load_agnews()
im_tr_t, im_tr_l, im_te_t, im_te_l = load_imdb()

X_ag_tr = compute_embeddings(ag_tr_t, CACHE/'agnews_train.npy')
X_ag_te = compute_embeddings(ag_te_t, CACHE/'agnews_test.npy')
X_im_tr = compute_embeddings(im_tr_t, CACHE/'imdb_train.npy')
X_im_te = compute_embeddings(im_te_t, CACHE/'imdb_test.npy')

y_ag_tr = np.array(ag_tr_l); y_ag_te = np.array(ag_te_l)
y_im_tr = np.array(im_tr_l); y_im_te = np.array(im_te_l)
print(f"AGNews {len(y_ag_tr):,} train | IMDb {len(y_im_tr):,} train", flush=True)

# ── 2. Full Supervised Upper Bound ────────────────────────────────────────────
print("\n[1/3] Full Supervised upper bound...", flush=True)

t0 = time.time()
model_ag_full = train_mlp(X_ag_tr, y_ag_tr, num_classes=4, epochs=EPOCHS, seed=SEED)
preds_ag = np.argmax(predict_proba(model_ag_full, X_ag_te), axis=1)
f1_ag_full = f1_score(y_ag_te, preds_ag, average='macro')
t_ag = time.time() - t0

t0 = time.time()
model_im_full = train_mlp(X_im_tr, y_im_tr, num_classes=2, epochs=EPOCHS, seed=SEED)
preds_im = np.argmax(predict_proba(model_im_full, X_im_te), axis=1)
f1_im_full = f1_score(y_im_te, preds_im, average='macro')
t_im = time.time() - t0

print(f"  AGNews Full Supervised F1 = {f1_ag_full:.4f}  ({t_ag:.1f}s)", flush=True)
print(f"  IMDb   Full Supervised F1 = {f1_im_full:.4f}  ({t_im:.1f}s)", flush=True)

# ── 3. Passive Learning (1-shot random subsets) ───────────────────────────────
print("\n[2/3] Passive Learning (one-shot random subsets)...", flush=True)

CHECKPOINTS = list(range(20, 320, 20))   # [20, 40, ..., 300]

def passive_curve(X_tr, y_tr, X_te, y_te, nc, checkpoints, seed=SEED):
    rng = np.random.default_rng(seed)
    f1s = []
    for n in checkpoints:
        # stratified sample of exactly n labels — train ONCE, no iteration
        sss = StratifiedShuffleSplit(n_splits=1, train_size=min(n, len(y_tr)-nc), random_state=seed)
        try:
            idx, _ = next(sss.split(np.arange(len(y_tr)), y_tr))
        except:
            idx = rng.choice(len(y_tr), size=n, replace=False)
        model = train_mlp(X_tr[idx], y_tr[idx], num_classes=nc, epochs=EPOCHS, seed=seed)
        preds = np.argmax(predict_proba(model, X_te), axis=1)
        f1s.append(float(f1_score(y_te, preds, average='macro')))
        print(f"  n={n:3d}  F1={f1s[-1]:.4f}", flush=True)
    return f1s

print("  [AGNews]", flush=True)
passive_ag = passive_curve(X_ag_tr, y_ag_tr, X_ag_te, y_ag_te, 4, CHECKPOINTS)
aulc_passive_ag = compute_aulc(CHECKPOINTS, passive_ag)

print("  [IMDb]", flush=True)
passive_im = passive_curve(X_im_tr, y_im_tr, X_im_te, y_im_te, 2, CHECKPOINTS)
aulc_passive_im = compute_aulc(CHECKPOINTS, passive_im)

# ── 4. All AL Strategies ──────────────────────────────────────────────────────
print("\n[3/3] Running all AL strategies...", flush=True)

AL_STRATEGIES = [
    ('Random AL',  RandomSampling,      {}),
    ('Margin',     MarginSampling,       {}),
    ('Entropy',    EntropySampling,      {}),
    ('LeastConf',  LeastConfidence,      {}),
    ('BADGE',      BADGE,                {}),
    ('CoreSet',    CoreSet,              {}),
    ('QBC',        QueryByCommittee,     {}),
    ('BALD',       BALD,                 {'T': 20}),
]

def run_strategy(scls, X_tr, y_tr, X_te, y_te, nc, skw={}):
    strat = scls(budget=BUDGET, batch_size=BATCH, seed=SEED, **skw)
    runner = ALRunner(strat, AutoOracle(y_tr), X_tr, y_tr, X_te, y_te,
                      num_classes=nc, budget=BUDGET, batch_size=BATCH,
                      initial_seed=SEED_SIZE, epochs=EPOCHS, seed=SEED)
    return runner.run()

al_results = {'AGNews': {}, 'IMDb': {}}

for ds_name, X_tr, y_tr, X_te, y_te, nc in [
    ('AGNews', X_ag_tr, y_ag_tr, X_ag_te, y_ag_te, 4),
    ('IMDb',   X_im_tr, y_im_tr, X_im_te, y_im_te, 2),
]:
    print(f"  [{ds_name}]", flush=True)
    for sname, scls, skw in AL_STRATEGIES:
        t0 = time.time()
        r = run_strategy(scls, X_tr, y_tr, X_te, y_te, nc, skw)
        elapsed = time.time() - t0
        al_results[ds_name][sname] = r
        print(f"    {sname:12s}  AULC={r['aulc']:.4f}  F1={r['f1_scores'][-1]:.4f}  ({elapsed:.1f}s)", flush=True)

# ── 5. Compute Label Efficiency ───────────────────────────────────────────────
def label_efficiency(f1_scores, budgets, target_pct, full_f1):
    target = target_pct * full_f1
    for b, f in zip(budgets, f1_scores):
        if f >= target:
            return b
    return None  # never reached

thresholds = [0.70, 0.80, 0.90]

# ── 6. Generate All Plots ─────────────────────────────────────────────────────
print("\nGenerating plots...", flush=True)

# ── Plot 1: Main Learning Curves ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, ds_name, passive_f1s, full_f1 in [
    (axes[0], 'AGNews', passive_ag, f1_ag_full),
    (axes[1], 'IMDb',   passive_im, f1_im_full),
]:
    # Full supervised horizontal line
    ax.axhline(full_f1, color=PAL['Full Supervised'], lw=2.5, ls=':', label=f'Full Supervised ({full_f1:.3f})')

    # Passive learning
    ax.plot(CHECKPOINTS, passive_f1s, color=PAL['Passive (1-shot)'], lw=2.5, ls='-.',
            marker='s', markersize=4, label=f"Passive 1-shot (AULC={compute_aulc(CHECKPOINTS, passive_f1s):.3f})")

    # AL strategies
    for sname, _, _ in AL_STRATEGIES:
        res = al_results[ds_name][sname]
        ls = '--' if sname == 'Random AL' else '-'
        lw = 1.8 if sname == 'Random AL' else 2.2
        ax.plot(res['budgets'], res['f1_scores'], color=PAL[sname], lw=lw, ls=ls,
                marker='o', markersize=3.5, label=f"{sname} (AULC={res['aulc']:.3f})")

    ax.set_title(f'Passive vs Active Learning — {ds_name}', fontsize=13, fontweight='bold')
    ax.set_xlabel('# Labeled examples', fontsize=11)
    ax.set_ylabel('F1-macro', fontsize=11)
    ax.legend(fontsize=7.5, loc='lower right')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(CACHE / 'comparison_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: comparison_curves.png", flush=True)

# ── Plot 2: AULC Bar Chart ────────────────────────────────────────────────────
methods = ['Passive (1-shot)'] + [s for s, _, _ in AL_STRATEGIES]
aulc_ag = [compute_aulc(CHECKPOINTS, passive_ag)] + [al_results['AGNews'][s]['aulc'] for s, _, _ in AL_STRATEGIES]
aulc_im = [compute_aulc(CHECKPOINTS, passive_im)] + [al_results['IMDb'][s]['aulc'] for s, _, _ in AL_STRATEGIES]

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, aulc_vals, ds_name in [(axes[0], aulc_ag, 'AGNews'), (axes[1], aulc_im, 'IMDb')]:
    colors = [PAL.get(m, '#888') for m in methods]
    bars = ax.bar(methods, aulc_vals, color=colors, edgecolor='white', linewidth=0.8, alpha=0.9)
    for bar, v in zip(bars, aulc_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{v:.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    ax.set_title(f'AULC Comparison — {ds_name}', fontsize=13, fontweight='bold')
    ax.set_ylabel('AULC (higher = better)', fontsize=11)
    ax.set_xticklabels(methods, rotation=35, ha='right', fontsize=9)
    ax.set_ylim(0.5, max(aulc_vals) + 0.06)
    ax.grid(True, axis='y', alpha=0.3)
    # Highlight best bar
    best_idx = np.argmax(aulc_vals)
    bars[best_idx].set_edgecolor('#2d2d2d'); bars[best_idx].set_linewidth(2.5)

plt.tight_layout()
plt.savefig(CACHE / 'comparison_aulc_bars.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: comparison_aulc_bars.png", flush=True)

# ── Plot 3: Label Efficiency (% of full supervised) ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, ds_name, passive_f1s, full_f1 in [
    (axes[0], 'AGNews', passive_ag, f1_ag_full),
    (axes[1], 'IMDb',   passive_im, f1_im_full),
]:
    budgets_plot = CHECKPOINTS

    # Passive
    pct_passive = [f / full_f1 * 100 for f in passive_f1s]
    ax.plot(budgets_plot, pct_passive, color=PAL['Passive (1-shot)'], lw=2.5, ls='-.', marker='s', ms=4, label='Passive 1-shot')

    for sname, _, _ in AL_STRATEGIES:
        res = al_results[ds_name][sname]
        # Interpolate to checkpoints
        from numpy import interp
        f1_interp = interp(budgets_plot, res['budgets'], res['f1_scores'])
        pct = [f / full_f1 * 100 for f in f1_interp]
        ls = '--' if sname == 'Random AL' else '-'
        lw = 1.8 if sname == 'Random AL' else 2.0
        ax.plot(budgets_plot, pct, color=PAL[sname], lw=lw, ls=ls, marker='o', ms=3, label=sname)

    ax.axhline(100, color=PAL['Full Supervised'], lw=2, ls=':', label='Full Supervised (100%)')
    ax.axhline(90,  color='gray', lw=1, ls='--', alpha=0.5, label='90% threshold')
    ax.axhline(80,  color='gray', lw=1, ls=':', alpha=0.5, label='80% threshold')

    ax.set_title(f'% of Full Supervised F1 — {ds_name}', fontsize=13, fontweight='bold')
    ax.set_xlabel('# Labeled examples', fontsize=11)
    ax.set_ylabel('% of Full Supervised F1', fontsize=11)
    ax.legend(fontsize=7.5, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(40, 105)

plt.tight_layout()
plt.savefig(CACHE / 'comparison_label_efficiency.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: comparison_label_efficiency.png", flush=True)

# ── Plot 4: Final F1 at budget=300 ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, ds_name, passive_f1s, full_f1 in [
    (axes[0], 'AGNews', passive_ag, f1_ag_full),
    (axes[1], 'IMDb',   passive_im, f1_im_full),
]:
    final_f1s = [passive_f1s[-1]] + [al_results[ds_name][s]['f1_scores'][-1] for s, _, _ in AL_STRATEGIES]
    colors = [PAL.get(m, '#888') for m in methods]
    bars = ax.barh(methods[::-1], final_f1s[::-1], color=colors[::-1], edgecolor='white', lw=0.8, alpha=0.9)
    for bar, v in zip(bars, final_f1s[::-1]):
        ax.text(v + 0.002, bar.get_y() + bar.get_height()/2,
                f'{v:.3f}', va='center', fontsize=9, fontweight='bold')
    ax.axvline(full_f1, color=PAL['Full Supervised'], lw=2, ls=':', label=f'Full Supervised ({full_f1:.3f})')
    ax.set_title(f'Final F1 at Budget=300 — {ds_name}', fontsize=13, fontweight='bold')
    ax.set_xlabel('F1-macro', fontsize=11)
    best_idx = len(final_f1s) - 1 - np.argmax(final_f1s[::-1])
    bars[best_idx].set_edgecolor('#2d2d2d'); bars[best_idx].set_linewidth(2.5)
    ax.legend(fontsize=9); ax.grid(True, axis='x', alpha=0.3)
    ax.set_xlim(0.3, full_f1 + 0.08)

plt.tight_layout()
plt.savefig(CACHE / 'comparison_final_f1.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: comparison_final_f1.png", flush=True)

# ── 7. Save all results to JSON ───────────────────────────────────────────────
results_json = {
    'full_supervised': {'AGNews': f1_ag_full, 'IMDb': f1_im_full},
    'passive': {
        'AGNews': {'budgets': CHECKPOINTS, 'f1_scores': passive_ag, 'aulc': aulc_passive_ag},
        'IMDb':   {'budgets': CHECKPOINTS, 'f1_scores': passive_im, 'aulc': aulc_passive_im},
    },
    'al': {
        ds: {sname: {'budgets': r['budgets'], 'f1_scores': r['f1_scores'], 'aulc': r['aulc']}
             for sname, r in al_results[ds].items()}
        for ds in ('AGNews', 'IMDb')
    }
}
with open(CACHE / 'comparison_results.json', 'w') as f:
    json.dump(results_json, f, indent=2)
print("  Saved: comparison_results.json", flush=True)

# ── 8. Print Summary Table ────────────────────────────────────────────────────
print("\n" + "="*70, flush=True)
print("SUMMARY TABLE", flush=True)
print("="*70, flush=True)
print(f"\n{'Full Supervised':} → AGNews F1={f1_ag_full:.4f}  |  IMDb F1={f1_im_full:.4f}\n", flush=True)
print(f"{'Method':<20} {'AGNews AULC':>12} {'AGNews F1':>10} {'IMDb AULC':>10} {'IMDb F1':>10}", flush=True)
print("-"*65, flush=True)
print(f"{'Passive (1-shot)':<20} {aulc_passive_ag:>12.4f} {passive_ag[-1]:>10.4f} {aulc_passive_im:>10.4f} {passive_im[-1]:>10.4f}", flush=True)
for sname, _, _ in AL_STRATEGIES:
    ag = al_results['AGNews'][sname]
    im = al_results['IMDb'][sname]
    print(f"  {sname:<18} {ag['aulc']:>12.4f} {ag['f1_scores'][-1]:>10.4f} {im['aulc']:>10.4f} {im['f1_scores'][-1]:>10.4f}", flush=True)

# Label efficiency
print(f"\nLabel Efficiency (labels needed to reach X% of Full Supervised F1):", flush=True)
print(f"{'Method':<20} {'AG 80%':>8} {'AG 90%':>8} {'IM 80%':>8} {'IM 90%':>8}", flush=True)
print("-"*50, flush=True)
for label, f1s_ag, f1s_im, budgets_ag, budgets_im in [
    ('Passive', passive_ag, passive_im, CHECKPOINTS, CHECKPOINTS),
    *[(s, al_results['AGNews'][s]['f1_scores'], al_results['IMDb'][s]['f1_scores'],
          al_results['AGNews'][s]['budgets'],   al_results['IMDb'][s]['budgets'])
      for s, _, _ in AL_STRATEGIES]
]:
    ag80 = label_efficiency(f1s_ag, budgets_ag, 0.80, f1_ag_full)
    ag90 = label_efficiency(f1s_ag, budgets_ag, 0.90, f1_ag_full)
    im80 = label_efficiency(f1s_im, budgets_im, 0.80, f1_im_full)
    im90 = label_efficiency(f1s_im, budgets_im, 0.90, f1_im_full)
    fmt = lambda x: f"{x:>8d}" if x else "    >300"
    print(f"  {label:<18} {fmt(ag80)} {fmt(ag90)} {fmt(im80)} {fmt(im90)}", flush=True)

print("\nALL DONE.", flush=True)
