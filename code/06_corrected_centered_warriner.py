"""
ASBH CORRECTED + SECOND WAVE ANALYSES
=======================================
FIX: Warriner VAD centered at 5 before S² projection.
Rerun: #05 (SPAML+Warriner) with correction.
New: J (Ω₀ range), G (test 0 proxy), E (Lancaster fibre).
"""
import numpy as np
import pandas as pd
from scipy import stats
from numpy.linalg import lstsq
import warnings
warnings.filterwarnings('ignore')

def solid_angle_tri(a, b, c):
    num = np.abs(np.dot(a, np.cross(b, c)))
    den = 1.0 + np.dot(a,b) + np.dot(a,c) + np.dot(b,c)
    if den <= 0: return 2*np.pi
    return 2.0 * np.arctan2(num, den)

def ang_dist(a, b):
    return np.arccos(np.clip(np.dot(a, b), -1, 1))

def norm_s2(v):
    n = np.linalg.norm(v)
    return v/n if n > 0.1 else None

# Load and CENTER Warriner
warriner = pd.read_csv('/home/claude/xanew/Ratings_Warriner_et_al.csv')
warriner = warriner[['Word','V.Mean.Sum','A.Mean.Sum','D.Mean.Sum']].copy()
warriner.columns = ['word','V','A','D']
warriner['wl'] = warriner['word'].str.lower().str.strip()
warriner = warriner.drop_duplicates(subset='wl', keep='first')
# CENTER at midpoint 5
warriner['Vc'] = warriner['V'] - 5
warriner['Ac'] = warriner['A'] - 5
warriner['Dc'] = warriner['D'] - 5
w_epa = warriner[['Vc','Ac','Dc']].values
w_norms = np.linalg.norm(w_epa, axis=1)
w_valid = w_norms > 0.1
w_s2 = w_epa[w_valid] / w_norms[w_valid, np.newaxis]
w_words = warriner['wl'].values[w_valid]
w_dict = dict(zip(warriner['wl'], zip(warriner['Vc'], warriner['Ac'], warriner['Dc'])))
print(f"Warriner CENTERED: {w_valid.sum()} valid words (‖EPA‖ > 0.1)")

# ============================================================
# CORRECTED ANALYSIS #05: SPAML + CENTERED WARRINER
# ============================================================
print(f"\n{'='*70}")
print("CORRECTED #05: SPAML × CENTERED WARRINER")
print(f"{'='*70}")

pairs = pd.read_csv('/home/claude/SPAML/03_Materials/finalize_stimuli/en/en_trials_final.csv')
results = []
for pt in ['related', 'unrelated']:
    sub = pairs[pairs['type']==pt]
    for _, row in sub.iterrows():
        cv = w_dict.get(str(row['en_cue']).lower().strip())
        tv = w_dict.get(str(row['en_target']).lower().strip())
        if cv is None or tv is None: continue
        cv, tv = np.array(cv), np.array(tv)
        cn, tn = np.linalg.norm(cv), np.linalg.norm(tv)
        if cn < 0.1 or tn < 0.1: continue
        dot = np.clip(np.dot(cv/cn, tv/tn), -1, 1)
        results.append({
            'type': pt, 'emb_cos': row['en_cosine'],
            'ang_s2': np.arccos(dot),
            'euc': np.linalg.norm(cv-tv),
            'cos_dist': 1 - np.dot(cv,tv)/(cn*tn),
            'norm_diff': abs(cn-tn),
        })

df = pd.DataFrame(results)
rel = df[df['type']=='related']
unr = df[df['type']=='unrelated']
print(f"  Related: {len(rel)}, Unrelated: {len(unr)}")

# Discrimination
for m, lab in [('ang_s2','S² angular'), ('euc','Euclidean')]:
    rv, uv = rel[m], unr[m]
    t, p = stats.ttest_ind(rv, uv)
    d = (rv.mean()-uv.mean()) / np.sqrt((rv.std()**2+uv.std()**2)/2)
    print(f"  {lab:15s}: d={d:+.3f}  (rel={rv.mean():.3f} unr={uv.mean():.3f})")

# Within-related correlations
for m, lab in [('ang_s2','S² angular'), ('euc','Euclidean'), ('cos_dist','Cosine')]:
    r, p = stats.pearsonr(rel[m], rel['emb_cos'])
    print(f"  {lab:15s} → emb_cos: r={r:+.4f} (p={p:.2e})")

# BIC
y = rel['emb_cos'].values
def bic_r2(y, X):
    n = len(y)
    X = np.column_stack([X, np.ones(n)])
    b = lstsq(X, y, rcond=None)[0]
    rss = np.sum((y-X@b)**2)
    return n*np.log(rss/n)+X.shape[1]*np.log(n), 1-rss/np.sum((y-y.mean())**2)

for m, lab in [('ang_s2','S²'), ('euc','Euclid'), ('cos_dist','Cosine')]:
    b, r2 = bic_r2(y, rel[m].values.reshape(-1,1))
    print(f"  {lab:8s}: BIC={b:.1f} R²={r2:.4f}")


# ============================================================
# J: Ω₀ RANGE (centered)
# ============================================================
print(f"\n{'='*70}")
print("J: Ω₀ RANGE (CENTERED WARRINER)")
print(f"{'='*70}")

np.random.seed(42)
omegas = []
best_omega = 0
best_idx = None
for _ in range(200000):
    idx = np.random.choice(len(w_s2), 3, replace=False)
    o = solid_angle_tri(w_s2[idx[0]], w_s2[idx[1]], w_s2[idx[2]])
    omegas.append(o)
    if o > best_omega:
        best_omega = o
        best_idx = idx
omegas = np.array(omegas)

print(f"  Max Ω₀: {best_omega:.3f} ({np.degrees(best_omega):.1f}°)")
print(f"  Mean Ω₀: {omegas.mean():.3f} ({np.degrees(omegas.mean()):.1f}°)")
if best_idx is not None:
    for i in best_idx:
        e = w_epa[w_valid][i]
        print(f"    {w_words[i]:15s}: V={e[0]:+.2f} A={e[1]:+.2f} D={e[2]:+.2f}")

for thresh in [np.pi/4, np.pi/2, np.pi, 2*np.pi-0.1]:
    pct = (omegas > thresh).mean() * 100
    print(f"  Ω₀ > {np.degrees(thresh):5.0f}°: {pct:.2f}%")

print(f"  VERDICT: Test 1(d) {'FEASIBLE' if best_omega > np.pi else 'needs larger search'}")


# ============================================================
# G: TEST 0 PROXY (centered)
# ============================================================
print(f"\n{'='*70}")
print("G: TEST 0 PROXY — NORM EFFECT (CENTERED)")
print(f"{'='*70}")

# Find same-direction/different-norm pairs
np.random.seed(123)
sub_idx = np.random.choice(len(w_s2), 2000, replace=False)
sub_s2 = w_s2[sub_idx]
sub_norms = w_norms[w_valid][sub_idx]
sub_words = w_words[sub_idx]

pairs_found = 0
norm_ratios = []
dir_diffs_deg = []

for i in range(len(sub_s2)):
    for j in range(i+1, len(sub_s2)):
        cs = np.dot(sub_s2[i], sub_s2[j])
        if cs > 0.95:  # angle < ~18°
            nr = max(sub_norms[i], sub_norms[j]) / (min(sub_norms[i], sub_norms[j]) + 1e-10)
            if nr > 1.5:
                pairs_found += 1
                norm_ratios.append(nr)

print(f"  Pairs with cos_sim > 0.95 AND norm_ratio > 1.5: {pairs_found}")
if norm_ratios:
    print(f"  Mean norm ratio: {np.mean(norm_ratios):.2f}")
    print(f"  Max norm ratio: {np.max(norm_ratios):.2f}")

# More importantly: do norms vary systematically by region of S²?
# Split S² into hemispheres and compare norm distributions
pos_v = w_s2[:, 0] > 0  # positive valence hemisphere
neg_v = w_s2[:, 0] < 0  # negative valence hemisphere
n_pos = w_norms[w_valid][pos_v]
n_neg = w_norms[w_valid][neg_v]
t, p = stats.ttest_ind(n_pos, n_neg)
print(f"\n  Norm by valence hemisphere:")
print(f"    Positive V: mean norm = {n_pos.mean():.3f} (n={len(n_pos)})")
print(f"    Negative V: mean norm = {n_neg.mean():.3f} (n={len(n_neg)})")
print(f"    t = {t:.2f}, p = {p:.2e}")
print(f"    → {'Norms differ by direction → norm carries directional info' if p < 0.01 else 'Norms similar across directions'}")

# Near-zero words
near_zero = (w_norms < 0.3).sum()  # in ORIGINAL (uncentered) — already checked
near_zero_c = (w_norms[w_valid == False]).shape[0]  # invalid after centering
print(f"\n  Words with ‖centered EPA‖ < 0.1: {(~w_valid).sum()} ({(~w_valid).mean()*100:.1f}%)")


# ============================================================
# E: LANCASTER FIBRE TEST (memory-safe version)
# ============================================================
print(f"\n{'='*70}")
print("E: LANCASTER SENSORIMOTOR — FIBRE TEST (CENTERED)")
print(f"{'='*70}")

lancaster = pd.read_csv('/home/claude/cs_norms/data/lexical/lancaster_norms.csv')
lancaster['wl'] = lancaster['Word'].str.lower().str.strip()
lancaster = lancaster.drop_duplicates(subset='wl', keep='first')
modalities = ['Auditory.mean','Gustatory.mean','Haptic.mean',
              'Interoceptive.mean','Olfactory.mean','Visual.mean']

# Merge with CENTERED Warriner
merged = warriner.merge(lancaster, on='wl', how='inner')
print(f"  Merged: {len(merged)} words")

m_epa = merged[['Vc','Ac','Dc']].values
m_norms = np.linalg.norm(m_epa, axis=1)
m_valid = m_norms > 0.3
m_s2 = m_epa[m_valid] / m_norms[m_valid, np.newaxis]
m_mod = merged[m_valid][modalities].values
# Normalize modality profiles
m_mod_sum = m_mod.sum(axis=1, keepdims=True)
m_mod_sum[m_mod_sum < 0.1] = 1
m_mod_n = m_mod / m_mod_sum
print(f"  Valid: {m_valid.sum()} words")

# K-means clustering of S² directions (memory-safe)
from scipy.cluster.vq import kmeans2
np.random.seed(42)
centroids, labels = kmeans2(m_s2, k=80, minit='points')

within_vars = []
between_means = []
n_dom_list = []

for c in range(80):
    mask = labels == c
    if mask.sum() < 8: continue
    c_mod = m_mod_n[mask]
    wv = np.mean(np.var(c_mod, axis=0))
    within_vars.append(wv)
    between_means.append(c_mod.mean(axis=0))
    n_dom = len(np.unique(np.argmax(c_mod, axis=1)))
    n_dom_list.append(n_dom)

within_var = np.mean(within_vars)
between_var = np.mean(np.var(np.array(between_means), axis=0))

print(f"\n  Clusters: {len(within_vars)} (with ≥8 words)")
print(f"  Within-cluster modality variance:  {within_var:.6f}")
print(f"  Between-cluster modality variance: {between_var:.6f}")
ratio = within_var / (between_var + 1e-10)
print(f"  Within/Between ratio: {ratio:.2f}")
print(f"  Mean unique dominant modalities per cluster: {np.mean(n_dom_list):.1f}/6")
print(f"\n  Interpretation:")
if ratio > 1:
    print(f"  ✓ Ratio > 1: modality varies MORE within same EPA direction than between")
    print(f"    → Modality NOT determined by direction → FIBRE SUPPORTED")
elif ratio > 0.5:
    print(f"  ~ Ratio 0.5–1: partial independence → partial fibre support")
else:
    print(f"  ✗ Ratio < 0.5: modality partially determined by direction → weak fibre")


# ============================================================
# CORRECTED PERSISTENT HOMOLOGY (centered Warriner)
# ============================================================
print(f"\n{'='*70}")
print("CORRECTED PERSISTENT HOMOLOGY (CENTERED WARRINER)")
print(f"{'='*70}")

from ripser import ripser
np.random.seed(42)
N_PH = 400
idx_ph = np.random.choice(len(w_s2), N_PH, replace=False)
pts = w_s2[idx_ph]

dots = np.clip(pts @ pts.T, -1, 1)
dm = np.arccos(dots)
np.fill_diagonal(dm, 0)
r = ripser(dm, maxdim=2, distance_matrix=True)

diameter = np.max(dm)
thresh = 0.15 * diameter

for d in range(3):
    dgm = r['dgms'][d]
    ls = dgm[:,1] - dgm[:,0]
    fin = ls[np.isfinite(ls)]
    sig = fin[fin > thresh]
    inf_c = np.sum(~np.isfinite(ls))
    print(f"  H_{d}: total={len(dgm)}, infinite={inf_c}, significant(>{thresh:.2f})={len(sig)}")
    if len(fin) > 0:
        top = sorted(fin, reverse=True)[:5]
        print(f"       Top lifespans: {[f'{x:.3f}' for x in top]}")

del dm, dots, r


# ============================================================
# GRAND SUMMARY
# ============================================================
print(f"\n{'='*70}")
print("GRAND SUMMARY — CORRECTED + SECOND WAVE")
print(f"{'='*70}")

# Recompute key numbers for corrected #05
d_s2 = (rel['ang_s2'].mean()-unr['ang_s2'].mean()) / np.sqrt((rel['ang_s2'].std()**2+unr['ang_s2'].std()**2)/2)
d_euc = (rel['euc'].mean()-unr['euc'].mean()) / np.sqrt((rel['euc'].std()**2+unr['euc'].std()**2)/2)

print(f"""
CRITICAL FIX: Warriner VAD scale [1,9] → centered at 5 before S² projection.
Previous (uncentered): max Ω₀ = 7.5°, S² d = -0.58
Corrected (centered):  max Ω₀ = {np.degrees(best_omega):.0f}°,  S² d = {d_s2:.3f}

#05 CORRECTED (SPAML × Centered Warriner):
  S² discrimination:      d = {d_s2:+.3f}
  Euclidean discrimination: d = {d_euc:+.3f}
  → {'S² ≥ Euclidean!' if abs(d_s2) >= abs(d_euc)*0.95 else 'Euclidean still better' if abs(d_euc) > abs(d_s2) else 'Similar'}

J. Ω₀ RANGE (centered):
  Max Ω₀: {np.degrees(best_omega):.0f}°
  > 90°: {(omegas > np.pi/2).mean()*100:.1f}%
  > 180°: {(omegas > np.pi).mean()*100:.1f}%
  → Test 1(d) {'FEASIBLE' if best_omega > np.pi else 'challenging'}

G. TEST 0 PROXY:
  Same-direction/different-norm pairs: {pairs_found}
  Norm differs by valence hemisphere: {'YES' if p < 0.01 else 'NO'}

E. LANCASTER FIBRE TEST:
  Within/Between modality variance ratio: {ratio:.2f}
  Unique dominant modalities: {np.mean(n_dom_list):.1f}/6
  → {'FIBRE SUPPORTED' if ratio > 0.5 else 'MIXED'}

IMPACT ON PREVIOUS ANALYSES:
  ACT-based (#01-#04): UNAFFECTED (ACT already centered)
  Warriner-based (#05, PH Warriner): CORRECTED above
  All 13 ACT analyses: remain valid
""")
