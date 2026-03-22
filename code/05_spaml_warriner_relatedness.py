"""
ASBH Analysis 05: SPAML Word Pairs + Warriner VAD
===================================================
Tests whether S² angular distance in VAD space predicts
semantic relatedness (embedding cosine) for real word pairs.

Data sources:
- SPAML (Buchanan et al., 2025): 1000 related + 1000 unrelated English word pairs
- Warriner et al. (2013): VAD ratings for ~14,000 English words

Key question: Does normalization to S² preserve semantic structure?
"""

import numpy as np
import pandas as pd
from scipy import stats
from numpy.linalg import lstsq

# --- Load data ---
pairs = pd.read_csv('SPAML/03_Materials/finalize_stimuli/en/en_trials_final.csv')
warriner = pd.read_csv('xanew/Ratings_Warriner_et_al.csv')
warriner = warriner[['Word', 'V.Mean.Sum', 'A.Mean.Sum', 'D.Mean.Sum']].copy()
warriner.columns = ['word', 'V', 'A', 'D']
warriner['word_lower'] = warriner['word'].str.lower().str.strip()
warriner = warriner.drop_duplicates(subset='word_lower', keep='first')
w_dict = dict(zip(warriner['word_lower'], zip(warriner['V'], warriner['A'], warriner['D'])))

def bic_r2(y, X):
    n = len(y)
    X = np.column_stack([X, np.ones(n)])
    b = lstsq(X, y, rcond=None)[0]
    rss = np.sum((y - X @ b) ** 2)
    return n * np.log(rss / n) + X.shape[1] * np.log(n), 1 - rss / np.sum((y - y.mean()) ** 2)

def partial_corr(x, y, z):
    z = np.column_stack([z, np.ones(len(z))])
    rx = x - z @ lstsq(z, x, rcond=None)[0]
    ry = y - z @ lstsq(z, y, rcond=None)[0]
    return stats.pearsonr(rx, ry)

# --- Process both related and unrelated pairs ---
all_results = []
for ptype in ['related', 'unrelated']:
    subset = pairs[pairs['type'] == ptype][['en_cue', 'en_target', 'en_cosine']].copy()
    subset['cue_lower'] = subset['en_cue'].str.lower().str.strip()
    subset['target_lower'] = subset['en_target'].str.lower().str.strip()

    for _, row in subset.iterrows():
        cv = w_dict.get(row['cue_lower'])
        tv = w_dict.get(row['target_lower'])
        if cv is None or tv is None:
            continue
        cv, tv = np.array(cv), np.array(tv)
        cn, tn = np.linalg.norm(cv), np.linalg.norm(tv)
        if cn < 0.1 or tn < 0.1:
            continue
        cs2, ts2 = cv / cn, tv / tn
        dot = np.clip(np.dot(cs2, ts2), -1, 1)
        all_results.append({
            'cue': row['en_cue'],
            'target': row['en_target'],
            'type': ptype,
            'emb_cosine': row['en_cosine'],
            'ang_s2': np.arccos(dot),
            'euc_dist': np.linalg.norm(cv - tv),
            'cos_dist': 1 - np.dot(cv, tv) / (cn * tn),
            'norm_diff': abs(cn - tn),
        })

df = pd.DataFrame(all_results)
df_rel = df[df['type'] == 'related']
df_unr = df[df['type'] == 'unrelated']

print(f"Related pairs matched: {len(df_rel)}")
print(f"Unrelated pairs matched: {len(df_unr)}")

# --- Predict embedding cosine within related pairs ---
y = df_rel['emb_cosine'].values
preds = {
    'S² angular': df_rel['ang_s2'].values,
    'Euclidean ℝ³': df_rel['euc_dist'].values,
    'VAD cosine': df_rel['cos_dist'].values,
}

print(f"\n{'='*65}")
print(f"PREDICTING SEMANTIC RELATEDNESS FROM VAD GEOMETRY")
print(f"N = {len(df_rel)} related word pairs")
print(f"{'='*65}")

print(f"\n  {'Predictor':20s}  {'r':>8s}  {'ρ':>8s}  {'BIC':>10s}  {'R²':>8s}")
print(f"  {'─'*58}")
for name, x in preds.items():
    r, p = stats.pearsonr(x, y)
    rho, _ = stats.spearmanr(x, y)
    b, r2 = bic_r2(y, x.reshape(-1, 1))
    print(f"  {name:20s}  {r:+8.4f}  {rho:+8.4f}  {b:10.1f}  {r2:8.4f}")

rp1, pp1 = partial_corr(df_rel['ang_s2'].values, y, df_rel['euc_dist'].values.reshape(-1, 1))
rp2, pp2 = partial_corr(df_rel['euc_dist'].values, y, df_rel['ang_s2'].values.reshape(-1, 1))
print(f"\n  Partial S² | Euclidean:   r = {rp1:+.4f}  (p = {pp1:.2e})")
print(f"  Partial Euclidean | S²:   r = {rp2:+.4f}  (p = {pp2:.2e})")

# --- Discriminate related vs unrelated ---
print(f"\n{'='*65}")
print("DISCRIMINATING RELATED vs UNRELATED")
print(f"{'='*65}")

for metric in ['ang_s2', 'euc_dist']:
    rel_vals = df[df['type'] == 'related'][metric]
    unr_vals = df[df['type'] == 'unrelated'][metric]
    t, p = stats.ttest_ind(rel_vals, unr_vals)
    d = (rel_vals.mean() - unr_vals.mean()) / np.sqrt((rel_vals.std()**2 + unr_vals.std()**2) / 2)
    label = 'S² angular' if metric == 'ang_s2' else 'Euclidean'
    print(f"  {label:15s}: t={t:7.2f}, p={p:.2e}, Cohen's d={d:+.3f}")
    print(f"    related mean={rel_vals.mean():.3f}, unrelated mean={unr_vals.mean():.3f}")

print(f"\nDone.")
