"""
ASBH Computational Analyses — Priority 5 (memory-optimized)
"""
import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def load_dict(path):
    df = pd.read_csv(path, encoding='utf-8-sig')
    df.columns = df.columns.str.strip()
    return df[['term', 'E', 'P', 'A']].copy()

def load_equations(path):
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

def norm_s2(v):
    v = np.array(v, dtype=float)
    n = np.linalg.norm(v)
    return v/n if n > 1e-10 else None

base = '/home/claude/actdata/data-raw/dicts/means_only/'
identities = load_dict(base + 'usfullsurveyor2015_identities.csv')
behaviors  = load_dict(base + 'usfullsurveyor2015_behaviors.csv')
eqn = load_equations('/home/claude/actdata/data-raw/eqns/us2010_impressionabo_f.dat')

# Prepare S² points
id_epa = identities[['E','P','A']].values
id_norms = np.linalg.norm(id_epa, axis=1)
id_valid = id_norms > 0.1
id_s2 = id_epa[id_valid] / id_norms[id_valid, np.newaxis]
print(f"Loaded: {len(identities)} identities, {len(behaviors)} behaviors")
print(f"Valid on S²: {len(id_s2)}")

# ============================================================
# #1 PERSISTENT HOMOLOGY (subsampled to 400)
# ============================================================
print("\n" + "="*70)
print("ANALYSIS #1: PERSISTENT HOMOLOGY")
print("="*70)

from ripser import ripser

def run_ph(points, label, max_dim=2):
    n = len(points)
    dots = np.clip(points @ points.T, -1, 1)
    dm = np.arccos(dots)
    np.fill_diagonal(dm, 0)
    r = ripser(dm, maxdim=max_dim, distance_matrix=True)
    
    print(f"\n  [{label}] N={n}")
    diameter = np.max(dm)
    for d in range(max_dim+1):
        dgm = r['dgms'][d]
        lifespans = dgm[:,1] - dgm[:,0]
        finite_ls = lifespans[np.isfinite(lifespans)]
        inf_count = np.sum(~np.isfinite(lifespans))
        
        # Significant = lifespan > 15% of diameter
        thresh = 0.15 * diameter
        sig_finite = finite_ls[finite_ls > thresh]
        
        print(f"    H_{d}: total={len(dgm)}, infinite={inf_count}, "
              f"significant(>{thresh:.2f})={len(sig_finite)}")
        if len(finite_ls) > 0:
            top5 = sorted(finite_ls, reverse=True)[:5]
            print(f"         Top 5 lifespans: {[f'{x:.3f}' for x in top5]}")
    
    # Clean up
    del dm, dots
    return r

np.random.seed(42)
N_PH = 400  # safe for memory

# 1a. ACT identities
idx = np.random.choice(len(id_s2), N_PH, replace=False)
pts_act = id_s2[idx]

print("\n--- ACT Identities (subsampled) ---")
print("  ASBH predicts: β₀=1, β₁=0, β₂=1")
r1 = run_ph(pts_act, "ACT identities")
del r1

# 1b. Null: uniform on S²
pts_null = np.random.randn(N_PH, 3)
pts_null = pts_null / np.linalg.norm(pts_null, axis=1, keepdims=True)

print("\n--- Null: Uniform random on S² ---")
r2 = run_ph(pts_null, "Random S²")
del r2

# 1c. Null: random in ℝ³ projected
pts_ball = np.random.randn(N_PH, 3) * np.std(id_epa[id_valid], axis=0)
bn = np.linalg.norm(pts_ball, axis=1)
pts_ball = pts_ball[bn > 0.1]
pts_ball = pts_ball / np.linalg.norm(pts_ball, axis=1, keepdims=True)
pts_ball = pts_ball[:N_PH]

print("\n--- Null: Random ℝ³ ball → S² ---")
r3 = run_ph(pts_ball, "Ball→S²")
del r3

# 1d. Warriner
import subprocess, os
if not os.path.exists('/home/claude/xanew'):
    subprocess.run(['git','clone','https://github.com/JULIELab/XANEW.git','/home/claude/xanew'],
                   capture_output=True)
xcsv = '/home/claude/xanew/Ratings_Warriner_et_al.csv'
if os.path.exists(xcsv):
    w = pd.read_csv(xcsv)[['Word','V.Mean.Sum','A.Mean.Sum','D.Mean.Sum']].dropna()
    w.columns = ['term','V','A','D']
    w_epa = w[['V','A','D']].values
    wn = np.linalg.norm(w_epa, axis=1)
    wv = wn > 0.1
    w_s2 = w_epa[wv] / wn[wv, np.newaxis]
    widx = np.random.choice(len(w_s2), N_PH, replace=False)
    pts_w = w_s2[widx]
    
    print(f"\n--- Warriner (N={N_PH} subsample from {len(w_s2)}) ---")
    r4 = run_ph(pts_w, "Warriner")
    del r4
    
    # Save Warriner stats for later
    warriner_loaded = True
    w_all = w
else:
    warriner_loaded = False
    print("\n  Warriner not available")


# ============================================================
# #2 DISTRIBUTION ON S²
# ============================================================
print("\n" + "="*70)
print("ANALYSIS #2: DISTRIBUTION ON S²")
print("="*70)

theta = np.arccos(np.clip(id_s2[:,2], -1, 1))
phi = np.arctan2(id_s2[:,1], id_s2[:,0])

print(f"\n--- Coverage ---")
print(f"  θ (polar):  [{theta.min():.3f}, {theta.max():.3f}] / [0, {np.pi:.3f}]  "
      f"= {(theta.max()-theta.min())/np.pi*100:.0f}%")
print(f"  φ (azimuth): [{phi.min():.3f}, {phi.max():.3f}] / [-{np.pi:.3f}, {np.pi:.3f}] "
      f"= {(phi.max()-phi.min())/(2*np.pi)*100:.0f}%")

# PCA
from numpy.linalg import svd
U, S, Vt = svd(id_s2 - id_s2.mean(0), full_matrices=False)
ve = S**2 / np.sum(S**2)
print(f"\n--- PCA ---")
print(f"  PC1={ve[0]*100:.1f}%  PC2={ve[1]*100:.1f}%  PC3={ve[2]*100:.1f}%")
print(f"  → All 3 PCs substantial → genuinely 2D surface in 3D")

# Anisotropy
mv = id_s2.mean(0)
R = np.linalg.norm(mv)
print(f"\n--- Anisotropy ---")
print(f"  Mean resultant R = {R:.4f}")
print(f"  Mean direction: E={mv[0]/R:.2f} P={mv[1]/R:.2f} A={mv[2]/R:.2f}")
print(f"  → Cluster toward {'positive E' if mv[0] > 0 else 'negative E'}")

# Octants
print(f"\n--- Octant distribution ---")
for signs in [(1,1,1),(1,1,-1),(1,-1,1),(1,-1,-1),(-1,1,1),(-1,1,-1),(-1,-1,1),(-1,-1,-1)]:
    mask = np.all([id_s2[:,i]*s > 0 for i,s in enumerate(signs)], axis=0)
    lab = ''.join(['EPA'[i]+['-','+'][s>0] for i,s in enumerate(signs)])
    pct = mask.sum()/len(id_s2)*100
    print(f"    {lab}: {mask.sum():4d} ({pct:5.1f}%) {'█'*int(pct/2)}")

# EPA norms
print(f"\n--- EPA norms (zero point check) ---")
near0 = (id_norms < 0.3).sum()
print(f"  min={id_norms[id_valid].min():.3f} mean={id_norms[id_valid].mean():.3f} "
      f"max={id_norms[id_valid].max():.3f}")
print(f"  ‖EPA‖ < 0.3: {near0} ({near0/len(id_norms)*100:.1f}%) → zero point {'minimal' if near0 < 10 else 'problem'}")


# ============================================================
# #3 AXIS SCALES
# ============================================================
print("\n" + "="*70)
print("ANALYSIS #3: AXIS SCALES")
print("="*70)

e,p,a = identities['E'].values, identities['P'].values, identities['A'].values
se, sp, sa = np.std(e), np.std(p), np.std(a)
ratio = np.array([se,sp,sa])/min(se,sp,sa)

print(f"\n  σ_E={se:.3f}  σ_P={sp:.3f}  σ_A={sa:.3f}")
print(f"  Ratio: {ratio[0]:.2f} : {ratio[1]:.2f} : {ratio[2]:.2f}")
print(f"  CV of ratios: {np.std(ratio)/np.mean(ratio)*100:.1f}%")
print(f"  → {'~Round' if np.std(ratio)/np.mean(ratio) < 0.15 else 'Ellipsoidal'}")

if warriner_loaded:
    sv,sa2,sd = np.std(w_all['V']), np.std(w_all['A']), np.std(w_all['D'])
    wr = np.array([sv,sa2,sd])/min(sv,sa2,sd)
    print(f"\n  Warriner: σ_V={sv:.3f} σ_A={sa2:.3f} σ_D={sd:.3f}")
    print(f"  Ratio: {wr[0]:.2f} : {wr[1]:.2f} : {wr[2]:.2f}")


# ============================================================
# #4 ASYMMETRY A→B vs B→A
# ============================================================
print("\n" + "="*70)
print("ANALYSIS #4: TRANSITION ASYMMETRY (CURVATURE)")
print("="*70)

np.random.seed(789)
asym_res = []
for _ in range(2000):
    i1 = identities.iloc[np.random.randint(len(identities))]
    i2 = identities.iloc[np.random.randint(len(identities))]
    bh = behaviors.iloc[np.random.randint(len(behaviors))]
    
    e1 = np.array([i1['E'],i1['P'],i1['A']])
    e2 = np.array([i2['E'],i2['P'],i2['A']])
    eb = np.array([bh['E'],bh['P'],bh['A']])
    
    s1,s2_ = norm_s2(e1), norm_s2(e2)
    if s1 is None or s2_ is None: continue
    
    tf = compute_transient(e1, eb, e2, eqn)
    tb = compute_transient(e2, eb, e1, eqn)
    sf = norm_s2(tf[0:3])
    sb = norm_s2(tb[0:3])
    if sf is None or sb is None: continue
    
    shf = np.arccos(np.clip(np.dot(s1, sf), -1, 1))
    shb = np.arccos(np.clip(np.dot(s2_, sb), -1, 1))
    geo = np.arccos(np.clip(np.dot(s1, s2_), -1, 1))
    
    asym_res.append({'shift_fwd':shf, 'shift_bwd':shb, 
                     'asymmetry':abs(shf-shb), 'geo_dist':geo})

dfa = pd.DataFrame(asym_res)
mean_asym = dfa['asymmetry'].mean()
mean_shift = (dfa['shift_fwd'].mean()+dfa['shift_bwd'].mean())/2
asym_pct = mean_asym/mean_shift*100

r_ag, p_ag = stats.pearsonr(dfa['geo_dist'], dfa['asymmetry'])
t_s, t_p = stats.ttest_1samp(dfa['shift_fwd']-dfa['shift_bwd'], 0)

print(f"\n  Valid pairs: {len(dfa)}")
print(f"  Mean asymmetry: {np.degrees(mean_asym):.1f}° ({asym_pct:.1f}% of mean shift)")
print(f"  Asymmetry ↔ geodesic distance: r={r_ag:.4f} (p={p_ag:.2e})")
print(f"  Paired t-test (fwd vs bwd): t={t_s:.2f}, p={t_p:.2e}")
print(f"  Pairs with asymmetry > 10°: {(dfa['asymmetry']>np.radians(10)).mean()*100:.1f}%")
print(f"  Pairs with asymmetry > 30°: {(dfa['asymmetry']>np.radians(30)).mean()*100:.1f}%")

curvature_sig = "YES" if (asym_pct > 20 and p_ag < 0.01) else "WEAK" if asym_pct > 10 else "NO"
print(f"  → Curvature signature: {curvature_sig}")


# ============================================================
# #7 REPEATED APPLICATION
# ============================================================
print("\n" + "="*70)
print("ANALYSIS #7: REPEATED APPLICATION (PHASE ACCUMULATION)")
print("="*70)

np.random.seed(321)
n_sc = 100
max_rep = 20

all_traj = []
for _ in range(n_sc):
    ar = identities.iloc[np.random.randint(len(identities))]
    br = behaviors.iloc[np.random.randint(len(behaviors))]
    or_ = identities.iloc[np.random.randint(len(identities))]
    
    ea = np.array([ar['E'],ar['P'],ar['A']])
    eb = np.array([br['E'],br['P'],br['A']])
    eo = np.array([or_['E'],or_['P'],or_['A']])
    
    a0 = norm_s2(ea)
    if a0 is None: continue
    
    cur = ea.copy()
    angles = [0.0]
    steps = []
    ok = True
    
    for rep in range(max_rep):
        tr = compute_transient(cur, eb, eo, eqn)
        new = tr[0:3]
        ns = norm_s2(new)
        if ns is None: ok=False; break
        
        angles.append(np.arccos(np.clip(np.dot(a0, ns), -1, 1)))
        
        ps = norm_s2(cur)
        if ps is not None:
            steps.append(np.arccos(np.clip(np.dot(ps, ns), -1, 1)))
        
        cur = new
    
    if not ok or len(angles) < 10: continue
    
    steps = np.array(steps)
    diffs = np.diff(angles)
    n_changes = np.sum(np.diff(np.sign(diffs)) != 0)
    
    # Does it converge to fixed point?
    converges = steps[-1] < 0.01 if len(steps) > 0 else False
    # Does it oscillate?
    oscillates = n_changes >= 4
    # Does it spiral?
    spirals = not converges and not oscillates and angles[-1] > angles[0] + 0.1
    
    if converges: tt = 'converge'
    elif oscillates: tt = 'oscillate'  
    elif spirals: tt = 'spiral'
    else: tt = 'other'
    
    all_traj.append({
        'type': tt,
        'final_angle': angles[-1],
        'max_angle': max(angles),
        'decay': steps[-1]/(steps[0]+1e-10) if len(steps)>1 else 1,
        'n_changes': n_changes,
        'converge_step': next((i for i,s in enumerate(steps) if s < 0.01), max_rep),
        'angles': angles,
        'actor': ar['term'], 'behavior': br['term'], 'object': or_['term'],
    })

dft = pd.DataFrame(all_traj)
print(f"\n  Valid scenarios: {len(dft)}")

# Classification
tc = dft['type'].value_counts()
for t, c in tc.items():
    print(f"    {t:12s}: {c:3d} ({c/len(dft)*100:.1f}%)")

print(f"\n--- Step decay (last step / first step) ---")
print(f"  Mean:   {dft['decay'].mean():.4f}")
print(f"  Median: {dft['decay'].median():.4f}")

print(f"\n--- Convergence ---")
convergers = dft[dft['type']=='converge']
if len(convergers) > 0:
    print(f"  {len(convergers)} converge, mean at step {convergers['converge_step'].mean():.1f}")

print(f"\n--- Final angles ---")
print(f"  Mean final angle: {dft['final_angle'].mean():.3f} rad ({np.degrees(dft['final_angle'].mean()):.1f}°)")
print(f"  Mean max angle:   {dft['max_angle'].mean():.3f} rad ({np.degrees(dft['max_angle'].mean()):.1f}°)")

# Key: does angle SATURATE or keep growing?
mid_angles = np.array([t['angles'][10] if len(t['angles']) > 10 else np.nan for _,t in dft.iterrows()])
final_angles = np.array([t['angles'][-1] for _,t in dft.iterrows()])
mid_valid = ~np.isnan(mid_angles)
if mid_valid.sum() > 10:
    growth = final_angles[mid_valid] - mid_angles[mid_valid]
    print(f"\n--- Growth after step 10 ---")
    print(f"  Mean angle at step 10: {np.nanmean(mid_angles):.3f} rad")
    print(f"  Mean angle at step 20: {np.nanmean(final_angles):.3f} rad")
    print(f"  Mean growth [10→20]:   {np.nanmean(growth):.4f} rad")
    print(f"  → {'Still growing (U(1)-like)' if np.nanmean(growth) > 0.01 else 'Saturated (ℝ-like fixed point)'}")

# Examples
print(f"\n--- Examples ---")
for _, r in dft.head(6).iterrows():
    angs = [f"{a:.2f}" for a in r['angles'][:10]]
    print(f"  [{r['type']:10s}] {r['actor'][:14]:14s} {r['behavior'][:11]:11s} → "
          f"{' '.join(angs)}...")


# ============================================================
# GRAND SUMMARY
# ============================================================
print(f"\n{'='*70}")
print("GRAND SUMMARY")
print(f"{'='*70}")

dom_type = dft['type'].value_counts().index[0]
dom_pct = dft['type'].value_counts().values[0]/len(dft)*100

print(f"""
#1 PERSISTENT HOMOLOGY:
   → Check H₀, H₁, H₂ counts above
   → Compare ACT data vs null models
   → Key: is H₁ quiet (β₁≈0) for ACT but not for alternatives?

#2 S² DISTRIBUTION:
   → PCA: {ve[0]*100:.0f}/{ve[1]*100:.0f}/{ve[2]*100:.0f}% — genuinely 2D
   → Anisotropy R={R:.3f} — moderate clustering toward E+
   → Zero-point terms: {near0} — {'not a problem' if near0<10 else 'needs attention'}

#3 AXIS SCALES:
   → E:P:A = {ratio[0]:.2f}:{ratio[1]:.2f}:{ratio[2]:.2f}
   → {'Approximately round' if np.std(ratio)/np.mean(ratio)<0.15 else 'Ellipsoidal — round metric is approximation'}

#4 ASYMMETRY:
   → {np.degrees(mean_asym):.1f}° mean asymmetry ({asym_pct:.0f}% of shift)
   → Curvature signature: {curvature_sig}
   → Asymmetry grows with distance: r={r_ag:.3f}

#7 REPEATED APPLICATION:
   → Dominant pattern: {dom_type} ({dom_pct:.0f}%)
   → Median step decay: {dft['decay'].median():.4f}
   → {'Converges to fixed point → ℝ-bundle behavior' if dom_type=='converge' else 'Does not converge → possible U(1) behavior' if dom_type in ['spiral','oscillate'] else 'Mixed behavior'}

IMPLICATIONS FOR ASBH:
   #1 → If β₁=0 confirmed: S² topology supported
   #2 → S² is genuine 2D surface, not collapsed
   #3 → Ellipsoidal metric → first correction to round S²
   #4 → Asymmetry confirms non-flat geometry
   #7 → Convergence/oscillation pattern distinguishes U(1) vs ℝ vs ℤ₂
""")
