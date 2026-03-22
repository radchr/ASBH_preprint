"""
ASBH Third Wave Analyses — Reviewer-Suggested (No New Downloads)
================================================================
#4: Deflection × Ω₀ at fixed norm (stratify by EPA norm)
#5: Ellipsoidal correction of Ω₀ 
#5b: Ellipsoidal Ω₀ vs round Ω₀ for angular shift prediction
#8: Cross-cultural PH — check which ACT dictionaries are available
#X: SPAML trial-level RT × centered Warriner (direct RT test)
"""
import numpy as np
import pandas as pd
from scipy import stats
from numpy.linalg import lstsq
import warnings, os
warnings.filterwarnings('ignore')

def norm_s2(v):
    n = np.linalg.norm(v)
    return v/n if n > 0.1 else None

def ang_dist(a, b):
    return np.arccos(np.clip(np.dot(a, b), -1, 1))

def solid_angle_tri(a, b, c):
    num = np.abs(np.dot(a, np.cross(b, c)))
    den = 1.0 + np.dot(a,b) + np.dot(a,c) + np.dot(b,c)
    if den <= 0: return 2*np.pi
    return 2.0 * np.arctan2(num, den)

def load_eqns(path):
    terms = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            coeffs = [float(x) for x in parts[1:]]
            exponents = [int(d) for d in parts[0][1:]]
            terms.append((exponents, coeffs))
    return terms

def compute_transient(a, b, o, eq):
    inp = np.array([*a, *b, *o])
    res = np.zeros(9)
    for exp, c in eq:
        v = 1.0
        for j, e in enumerate(exp):
            if e > 0: v *= inp[j]**e
        res += v * np.array(c)
    return res

# Load ACT
base = '/home/claude/actdata/data-raw/dicts/means_only/'
identities = pd.read_csv(base + 'usfullsurveyor2015_identities.csv', encoding='utf-8-sig')
identities.columns = identities.columns.str.strip()
behaviors = pd.read_csv(base + 'usfullsurveyor2015_behaviors.csv', encoding='utf-8-sig')
behaviors.columns = behaviors.columns.str.strip()
eqn = load_eqns('/home/claude/actdata/data-raw/eqns/us2010_impressionabo_f.dat')

id_epa = identities[['E','P','A']].values
id_norms = np.linalg.norm(id_epa, axis=1)
id_valid = id_norms > 0.1
id_s2 = id_epa[id_valid] / id_norms[id_valid, np.newaxis]
id_raw = id_epa[id_valid]
id_raw_norms = id_norms[id_valid]

print(f"ACT: {id_valid.sum()} identities, {len(behaviors)} behaviors")


# ============================================================
# ANALYSIS #4: DEFLECTION × Ω₀ AT FIXED NORM
# ============================================================
print(f"\n{'='*70}")
print("ANALYSIS #4: DEFLECTION × Ω₀ STRATIFIED BY EPA NORM")
print(f"{'='*70}")
print("Question: Does the weak r=0.04 (defl ↔ Ω₀) become stronger")
print("when we control for EPA norm? If yes → norm was confound.")

np.random.seed(42)
bh_epa = behaviors[['E','P','A']].values

strat_results = []
for _ in range(5000):
    ai = np.random.randint(len(id_raw))
    bi = np.random.randint(len(bh_epa))
    oi = np.random.randint(len(id_raw))
    if ai == oi: continue
    
    ea, eb, eo = id_raw[ai], bh_epa[bi], id_raw[oi]
    a_s2, o_s2 = norm_s2(ea), norm_s2(eo)
    b_s2 = norm_s2(eb)
    if a_s2 is None or o_s2 is None or b_s2 is None: continue
    
    omega = solid_angle_tri(a_s2, b_s2, o_s2)
    
    trans = compute_transient(ea, eb, eo, eqn)
    defl = np.linalg.norm(trans[0:3] - ea)
    
    mean_norm = (np.linalg.norm(ea) + np.linalg.norm(eo)) / 2
    
    strat_results.append({
        'omega': omega,
        'deflection': defl,
        'mean_norm': mean_norm,
        'a_norm': np.linalg.norm(ea),
        'o_norm': np.linalg.norm(eo),
    })

df_s = pd.DataFrame(strat_results)

# Overall correlation
r_all, p_all = stats.pearsonr(df_s['omega'], df_s['deflection'])
print(f"\n  Overall: r(Ω₀, deflection) = {r_all:.4f} (p={p_all:.2e}), N={len(df_s)}")

# Stratify by norm terciles
df_s['norm_tercile'] = pd.qcut(df_s['mean_norm'], q=3, labels=['low','mid','high'])
print(f"\n  Stratified by mean EPA norm:")
for terc in ['low', 'mid', 'high']:
    sub = df_s[df_s['norm_tercile'] == terc]
    r, p = stats.pearsonr(sub['omega'], sub['deflection'])
    print(f"    {terc:4s} norm (mean={sub['mean_norm'].mean():.2f}): "
          f"r = {r:.4f} (p={p:.2e}), N={len(sub)}")

# Partial correlation: Ω₀ → deflection | norm
def partial_corr(x, y, z):
    z = np.column_stack([z, np.ones(len(z))])
    rx = x - z @ lstsq(z, x, rcond=None)[0]
    ry = y - z @ lstsq(z, y, rcond=None)[0]
    return stats.pearsonr(rx, ry)

rp, pp = partial_corr(df_s['omega'].values, df_s['deflection'].values, 
                       df_s['mean_norm'].values.reshape(-1,1))
print(f"\n  Partial r(Ω₀, deflection | norm) = {rp:.4f} (p={pp:.2e})")

# Also: norm → deflection
rn, pn = stats.pearsonr(df_s['mean_norm'], df_s['deflection'])
print(f"  r(norm, deflection) = {rn:.4f} (p={pn:.2e})")

rn2, pn2 = stats.pearsonr(df_s['mean_norm'], df_s['omega'])
print(f"  r(norm, Ω₀) = {rn2:.4f} (p={pn2:.2e})")

print(f"\n  Interpretation:")
if abs(rp) > abs(r_all) + 0.02:
    print(f"  → Partial r ({rp:.3f}) > raw r ({r_all:.3f}): norm WAS confound")
    print(f"    After controlling norm, Ω₀ and deflection correlate more strongly")
else:
    print(f"  → Partial r ({rp:.3f}) ≈ raw r ({r_all:.3f}): norm NOT the main confound")
    print(f"    Deflection and Ω₀ genuinely measure different things")


# ============================================================
# ANALYSIS #5: ELLIPSOIDAL CORRECTION
# ============================================================
print(f"\n{'='*70}")
print("ANALYSIS #5: ELLIPSOIDAL CORRECTION OF Ω₀")
print(f"{'='*70}")

# Axis scales from ACT
scales = np.std(id_raw, axis=0)
print(f"  ACT axis scales: σ_E={scales[0]:.3f}, σ_P={scales[1]:.3f}, σ_A={scales[2]:.3f}")
print(f"  Ratio: {scales[0]/scales[2]:.2f} : {scales[1]/scales[2]:.2f} : 1.00")

# Rescale to unit sphere
lambda_inv = 1.0 / scales  # stretch compressed axes
id_rescaled = id_raw * lambda_inv[np.newaxis, :]
id_rescaled_norms = np.linalg.norm(id_rescaled, axis=1)
id_rescaled_s2 = id_rescaled / id_rescaled_norms[:, np.newaxis]

# Compare round vs ellipsoidal Ω₀ for angular shift prediction
np.random.seed(42)
n_comp = 5000
comp_results = []

for _ in range(n_comp):
    ai = np.random.randint(len(id_raw))
    bi = np.random.randint(len(bh_epa))
    oi = np.random.randint(len(id_raw))
    if ai == oi: continue
    
    ea, eb, eo = id_raw[ai], bh_epa[bi], id_raw[oi]
    
    # Round S²
    a_s2 = norm_s2(ea)
    b_s2 = norm_s2(eb)
    o_s2 = norm_s2(eo)
    if a_s2 is None or b_s2 is None or o_s2 is None: continue
    omega_round = solid_angle_tri(a_s2, b_s2, o_s2)
    
    # Ellipsoidal S²  
    ea_r = ea * lambda_inv
    eb_r = eb * lambda_inv
    eo_r = eo * lambda_inv
    a_e = norm_s2(ea_r)
    b_e = norm_s2(eb_r)
    o_e = norm_s2(eo_r)
    if a_e is None or b_e is None or o_e is None: continue
    omega_ellip = solid_angle_tri(a_e, b_e, o_e)
    
    # ACT transition
    trans = compute_transient(ea, eb, eo, eqn)
    a_t_s2 = norm_s2(trans[0:3])
    if a_t_s2 is None: continue
    shift = ang_dist(a_s2, a_t_s2)
    
    comp_results.append({
        'omega_round': omega_round,
        'omega_ellip': omega_ellip,
        'angular_shift': shift,
    })

df_c = pd.DataFrame(comp_results)

r_round, p_round = stats.pearsonr(df_c['omega_round'], df_c['angular_shift'])
r_ellip, p_ellip = stats.pearsonr(df_c['omega_ellip'], df_c['angular_shift'])

rho_round, _ = stats.spearmanr(df_c['omega_round'], df_c['angular_shift'])
rho_ellip, _ = stats.spearmanr(df_c['omega_ellip'], df_c['angular_shift'])

print(f"\n  Predicting angular shift on S²:")
print(f"  Round Ω₀:      r = {r_round:.4f}  ρ = {rho_round:.4f}")
print(f"  Ellipsoidal Ω₀: r = {r_ellip:.4f}  ρ = {rho_ellip:.4f}")
print(f"  Improvement: Δr = {r_ellip - r_round:+.4f} ({(r_ellip-r_round)/abs(r_round)*100:+.1f}%)")

# BIC comparison
def bic_r2(y, X):
    n = len(y)
    X = np.column_stack([X, np.ones(n)])
    b = lstsq(X, y, rcond=None)[0]
    rss = np.sum((y-X@b)**2)
    return n*np.log(rss/n)+X.shape[1]*np.log(n), 1-rss/np.sum((y-y.mean())**2)

y = df_c['angular_shift'].values
bic_r, r2_r = bic_r2(y, df_c['omega_round'].values.reshape(-1,1))
bic_e, r2_e = bic_r2(y, df_c['omega_ellip'].values.reshape(-1,1))

print(f"\n  BIC comparison:")
print(f"  Round:      BIC = {bic_r:.1f}, R² = {r2_r:.4f}")
print(f"  Ellipsoidal: BIC = {bic_e:.1f}, R² = {r2_e:.4f}")
print(f"  ΔBIC = {bic_e - bic_r:.1f} ({'ellipsoidal better' if bic_e < bic_r else 'round better or similar'})")


# ============================================================
# ANALYSIS X: SPAML TRIAL-LEVEL RT × CENTERED WARRINER
# ============================================================
print(f"\n{'='*70}")
print("ANALYSIS X: SPAML TRIAL-LEVEL RT × CENTERED WARRINER")
print(f"{'='*70}")
print("Using extracted SPAML English trial data with actual RT.")

# Load SPAML trial data (extracted earlier)
spaml_trials = pd.read_csv('/home/claude/spaml_en_trials.csv')
spaml_trials = spaml_trials[spaml_trials['correct'] == True].copy()
print(f"  SPAML correct trials: {len(spaml_trials)}")
print(f"  Unique words: {spaml_trials['word'].nunique()}")

# Load centered Warriner
warriner = pd.read_csv('/home/claude/xanew/Ratings_Warriner_et_al.csv')
warriner = warriner[['Word','V.Mean.Sum','A.Mean.Sum','D.Mean.Sum']].copy()
warriner.columns = ['word','V','A','D']
warriner['wl'] = warriner['word'].str.lower().str.strip()
warriner = warriner.drop_duplicates(subset='wl', keep='first')
warriner['Vc'] = warriner['V'] - 5
warriner['Ac'] = warriner['A'] - 5
warriner['Dc'] = warriner['D'] - 5
w_dict = dict(zip(warriner['wl'], zip(warriner['Vc'], warriner['Ac'], warriner['Dc'])))

# Load SPAML word list to get cue-target pairs
spaml_words = pd.read_csv('/home/claude/SPAML/05_Data/pre_registered/input_data/en_words.csv')
print(f"  SPAML word list: {len(spaml_words)} entries")
print(f"  Columns: {spaml_words.columns.tolist()}")

# SPAML trials have individual words (cue then target presented sequentially)
# Each trial is a single word RT in a lexical decision task
# We need to reconstruct pairs from the sequential presentation

# Alternative approach: use SPAML word-level RT as dependent variable
# and test if RT depends on position on S²

# For single-word RT: does position on S² predict RT?
spaml_trials['wl'] = spaml_trials['word'].str.lower().str.strip()
spaml_word_rt = spaml_trials.groupby('wl')['rt'].agg(['mean','std','count']).reset_index()
spaml_word_rt.columns = ['wl','mean_rt','std_rt','n_obs']
spaml_word_rt = spaml_word_rt[spaml_word_rt['n_obs'] >= 3]

# Merge with Warriner
merged_rt = spaml_word_rt.merge(warriner[['wl','Vc','Ac','Dc']], on='wl', how='inner')
print(f"  Matched words with RT + VAD: {len(merged_rt)}")

if len(merged_rt) > 50:
    epa = merged_rt[['Vc','Ac','Dc']].values
    norms = np.linalg.norm(epa, axis=1)
    valid = norms > 0.1
    merged_rt_valid = merged_rt[valid].copy()
    epa_v = epa[valid]
    norms_v = norms[valid]
    s2_v = epa_v / norms_v[:, np.newaxis]
    
    # Test: does EPA norm predict RT?
    r_norm_rt, p_norm_rt = stats.pearsonr(norms_v, merged_rt_valid['mean_rt'])
    print(f"\n  EPA norm → RT: r = {r_norm_rt:.4f} (p={p_norm_rt:.2e})")
    
    # Test: does valence predict RT? (known effect: negative words slower)
    r_v_rt, p_v_rt = stats.pearsonr(epa_v[:,0], merged_rt_valid['mean_rt'])
    print(f"  Valence → RT: r = {r_v_rt:.4f} (p={p_v_rt:.2e})")
    
    # Test: does arousal predict RT?
    r_a_rt, p_a_rt = stats.pearsonr(epa_v[:,1], merged_rt_valid['mean_rt'])
    print(f"  Arousal → RT: r = {r_a_rt:.4f} (p={p_a_rt:.2e})")
    
    # Test: does position on S² (theta, phi) predict RT?
    theta = np.arccos(np.clip(s2_v[:,2], -1, 1))  # polar angle
    phi = np.arctan2(s2_v[:,1], s2_v[:,0])  # azimuthal
    
    r_theta, p_theta = stats.pearsonr(theta, merged_rt_valid['mean_rt'])
    r_phi, p_phi = stats.pearsonr(phi, merged_rt_valid['mean_rt'])
    print(f"  θ (polar) → RT: r = {r_theta:.4f} (p={p_theta:.2e})")
    print(f"  φ (azimuthal) → RT: r = {r_phi:.4f} (p={p_phi:.2e})")
    
    # Multiple regression: RT ~ norm + theta + phi
    from numpy.linalg import lstsq
    X = np.column_stack([norms_v, theta, phi, np.ones(len(norms_v))])
    y = merged_rt_valid['mean_rt'].values
    b = lstsq(X, y, rcond=None)[0]
    pred = X @ b
    ss_res = np.sum((y - pred)**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - ss_res/ss_tot
    print(f"\n  Multiple regression RT ~ norm + θ + φ:")
    print(f"    R² = {r2:.4f}")
    print(f"    β_norm = {b[0]:.4f}, β_θ = {b[1]:.4f}, β_φ = {b[2]:.4f}")
    
    # Compare: norm only vs direction only vs both
    for name, Xsub in [('Norm only', norms_v.reshape(-1,1)), 
                         ('Direction (θ,φ)', np.column_stack([theta, phi])),
                         ('Both', np.column_stack([norms_v, theta, phi]))]:
        Xf = np.column_stack([Xsub, np.ones(len(Xsub))])
        bf = lstsq(Xf, y, rcond=None)[0]
        rss = np.sum((y - Xf@bf)**2)
        k = Xf.shape[1]
        n = len(y)
        bic = n*np.log(rss/n) + k*np.log(n)
        r2f = 1 - rss/ss_tot
        print(f"    {name:20s}: BIC = {bic:.1f}, R² = {r2f:.4f}")


# ============================================================
# GRAND SUMMARY
# ============================================================
print(f"\n{'='*70}")
print("GRAND SUMMARY — THIRD WAVE")
print(f"{'='*70}")

print(f"""
#4. DEFLECTION × Ω₀ AT FIXED NORM:
   Raw r(Ω₀, deflection) = {r_all:.4f}
   Partial r(Ω₀, deflection | norm) = {rp:.4f}
   r(norm, deflection) = {rn:.4f}
   Stratified:
     Low norm:  r = {stats.pearsonr(df_s[df_s['norm_tercile']=='low']['omega'], df_s[df_s['norm_tercile']=='low']['deflection'])[0]:.4f}
     Mid norm:  r = {stats.pearsonr(df_s[df_s['norm_tercile']=='mid']['omega'], df_s[df_s['norm_tercile']=='mid']['deflection'])[0]:.4f}
     High norm: r = {stats.pearsonr(df_s[df_s['norm_tercile']=='high']['omega'], df_s[df_s['norm_tercile']=='high']['deflection'])[0]:.4f}
   → {'Norm was confound' if abs(rp) > abs(r_all) + 0.02 else 'Deflection and Ω₀ genuinely measure different things'}

#5. ELLIPSOIDAL CORRECTION:
   Round Ω₀ → angular shift:      r = {r_round:.4f}
   Ellipsoidal Ω₀ → angular shift: r = {r_ellip:.4f}
   Improvement: {(r_ellip-r_round)/abs(r_round)*100:+.1f}%
   ΔBIC = {bic_e - bic_r:.1f}
   → {'Ellipsoidal BETTER' if bic_e < bic_r - 2 else 'No significant difference' if abs(bic_e-bic_r) < 2 else 'Round slightly better (unexpected)'}

X. SPAML TRIAL RT × CENTERED WARRINER:
   Words with RT + VAD: {len(merged_rt_valid) if len(merged_rt) > 50 else 'insufficient'}
   Norm → RT: r = {r_norm_rt:.4f}
   Valence → RT: r = {r_v_rt:.4f}
   → {'Norm predicts RT (supports S²×ℝ₊)' if abs(r_norm_rt) > 0.1 else 'Norm effect weak'}
   → {'Position on S² predicts RT' if r2 > 0.02 else 'Weak or no S² effect on single-word RT'}
""")
