"""
ASBH–ACT Compatibility Test — Analysis 2
==========================================
Correct comparison: holonomy-like measures vs solid angle.

Key insight from Analysis 1: deflection ≠ holonomy.
Deflection = deviation from expectations (single event, in ℝ³).
Holonomy = cumulative phase shift after closed loop (on S²).

This analysis computes:
A) Actor angular shift on S² after single event (proxy for parallel transport)
B) Closed-loop cumulative shift: A→B→C→A (true holonomy analog)
C) Comparison: does Ω₀ predict angular shift better than ℝ³ alternatives?
"""

import numpy as np
import pandas as pd
from scipy import stats
from numpy.linalg import lstsq
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# REUSE: Load data and equations from Analysis 1
# ============================================================

def load_dict(path):
    df = pd.read_csv(path, encoding='utf-8-sig')
    df.columns = df.columns.str.strip()
    df = df[['term', 'E', 'P', 'A']].copy()
    df['term'] = df['term'].str.strip()
    return df

def load_equations(path):
    terms = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            zcode = parts[0]
            coeffs = [float(x) for x in parts[1:]]
            exponents = [int(d) for d in zcode[1:]]
            terms.append((exponents, coeffs))
    return terms

def compute_transient(actor_epa, behavior_epa, object_epa, eqn_terms):
    inputs = np.array([
        actor_epa[0], actor_epa[1], actor_epa[2],
        behavior_epa[0], behavior_epa[1], behavior_epa[2],
        object_epa[0], object_epa[1], object_epa[2]
    ])
    result = np.zeros(9)
    for exponents, coeffs in eqn_terms:
        term_value = 1.0
        for j, exp in enumerate(exponents):
            if exp > 0:
                term_value *= inputs[j] ** exp
        result += term_value * np.array(coeffs)
    return result  # (Ae', Ap', Aa', Be', Bp', Ba', Oe', Op', Oa')

def normalize_to_s2(v):
    v = np.array(v, dtype=float)
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        return None
    return v / norm

def angular_distance_s2(a, b):
    """Angular distance between two unit vectors on S²."""
    dot = np.clip(np.dot(a, b), -1.0, 1.0)
    return np.arccos(dot)

def solid_angle_triangle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    numerator = np.abs(np.dot(a, np.cross(b, c)))
    denominator = 1.0 + np.dot(a, b) + np.dot(a, c) + np.dot(b, c)
    if denominator <= 0:
        return 2 * np.pi  # large angle fallback
    return 2.0 * np.arctan2(numerator, denominator)

base = '/home/claude/actdata/data-raw/dicts/means_only/'
identities = load_dict(base + 'usfullsurveyor2015_identities.csv')
behaviors  = load_dict(base + 'usfullsurveyor2015_behaviors.csv')
eqn_terms  = load_equations('/home/claude/actdata/data-raw/eqns/us2010_impressionabo_f.dat')

print(f"Loaded: {len(identities)} identities, {len(behaviors)} behaviors, {len(eqn_terms)} equation terms")

# ============================================================
# ANALYSIS A: Actor angular shift on S² after single event
# ============================================================

print("\n" + "="*60)
print("ANALYSIS A: Actor Angular Shift on S² vs Solid Angle")
print("="*60)
print("Question: when A does X to B, how much does A's direction")
print("on S² rotate? Is this rotation predicted by Ω₀(A,X,B)?")

np.random.seed(42)
n_triples = 5000

results_a = []

for _ in range(n_triples):
    a_row = identities.iloc[np.random.randint(len(identities))]
    b_row = behaviors.iloc[np.random.randint(len(behaviors))]
    o_row = identities.iloc[np.random.randint(len(identities))]
    
    a_epa = np.array([a_row['E'], a_row['P'], a_row['A']])
    b_epa = np.array([b_row['E'], b_row['P'], b_row['A']])
    o_epa = np.array([o_row['E'], o_row['P'], o_row['A']])
    
    # Normalize to S²
    a_s2 = normalize_to_s2(a_epa)
    b_s2 = normalize_to_s2(b_epa)
    o_s2 = normalize_to_s2(o_epa)
    if a_s2 is None or b_s2 is None or o_s2 is None:
        continue
    
    # Check non-degenerate
    cross = np.cross(b_s2 - a_s2, o_s2 - a_s2)
    if np.linalg.norm(cross) < 1e-8:
        continue
    
    # Compute transient
    transient = compute_transient(a_epa, b_epa, o_epa, eqn_terms)
    a_transient = transient[0:3]  # Actor's transient EPA
    
    # Actor's angular shift on S²
    a_trans_s2 = normalize_to_s2(a_transient)
    if a_trans_s2 is None:
        continue
    
    ang_shift = angular_distance_s2(a_s2, a_trans_s2)
    
    # Solid angle
    omega = solid_angle_triangle(a_s2, b_s2, o_s2)
    
    # ℝ³ alternatives
    euc_shift = np.linalg.norm(a_epa - a_transient)  # Euclidean shift in ℝ³
    euc_area = 0.5 * np.linalg.norm(np.cross(b_epa - a_epa, o_epa - a_epa))
    
    results_a.append({
        'actor': a_row['term'],
        'behavior': b_row['term'],
        'object': o_row['term'],
        'angular_shift_s2': ang_shift,
        'euclidean_shift': euc_shift,
        'solid_angle': omega,
        'euclidean_area': euc_area,
        'actor_norm': np.linalg.norm(a_epa),
    })

df_a = pd.DataFrame(results_a)
print(f"\nValid triples: {len(df_a)}")

# Correlations
r1, p1 = stats.pearsonr(df_a['solid_angle'], df_a['angular_shift_s2'])
rho1, prho1 = stats.spearmanr(df_a['solid_angle'], df_a['angular_shift_s2'])
r2, p2 = stats.pearsonr(df_a['euclidean_area'], df_a['angular_shift_s2'])
r3, p3 = stats.pearsonr(df_a['euclidean_area'], df_a['euclidean_shift'])
r4, p4 = stats.pearsonr(df_a['solid_angle'], df_a['euclidean_shift'])

print(f"\n--- Angular shift on S² (direction change) ---")
print(f"  Ω₀ → Angular shift (S²):     r = {r1:.4f}  (p = {p1:.2e})  ρ = {rho1:.4f}")
print(f"  Euclidean area → Ang shift:   r = {r2:.4f}  (p = {p2:.2e})")
print(f"\n--- Euclidean shift in ℝ³ (magnitude change) ---")
print(f"  Ω₀ → Euclidean shift (ℝ³):   r = {r4:.4f}  (p = {p4:.2e})")
print(f"  Euclidean area → Euc shift:   r = {r3:.4f}  (p = {p3:.2e})")

# Partial: Ω₀ → angular shift | euclidean area
def partial_corr(x, y, z):
    z = np.column_stack([z, np.ones(len(z))])
    bx = lstsq(z, x, rcond=None)[0]; rx = x - z @ bx
    by = lstsq(z, y, rcond=None)[0]; ry = y - z @ by
    return stats.pearsonr(rx, ry)

rp1, pp1 = partial_corr(df_a['solid_angle'].values, df_a['angular_shift_s2'].values,
                         df_a['euclidean_area'].values.reshape(-1,1))

print(f"\n--- Partial: Ω₀ → Angular shift | Euclidean area ---")
print(f"  r_partial = {rp1:.4f}  (p = {pp1:.2e})")

# Norm effect
rn, pn = stats.pearsonr(df_a['actor_norm'], df_a['angular_shift_s2'])
print(f"\n--- EPA norm → Angular shift: r = {rn:.4f} (p = {pn:.2e}) ---")


# ============================================================
# ANALYSIS B: Closed Loop — True Holonomy Analog
# ============================================================

print("\n" + "="*60)
print("ANALYSIS B: Closed Loop A→X→B→Y→C→Z→A (Holonomy Analog)")
print("="*60)
print("Question: after a round trip through 3 identities,")
print("how much does A's direction on S² rotate?")
print("Is this cumulative rotation predicted by Ω₀(A,B,C)?")

np.random.seed(123)
n_loops = 3000

results_b = []

for _ in range(n_loops):
    # Pick 3 identities (A, B, C) and 3 behaviors (X, Y, Z)
    ids = identities.iloc[np.random.choice(len(identities), 3, replace=False)]
    bhs = behaviors.iloc[np.random.choice(len(behaviors), 3, replace=True)]
    
    id_a = np.array([ids.iloc[0]['E'], ids.iloc[0]['P'], ids.iloc[0]['A']])
    id_b = np.array([ids.iloc[1]['E'], ids.iloc[1]['P'], ids.iloc[1]['A']])
    id_c = np.array([ids.iloc[2]['E'], ids.iloc[2]['P'], ids.iloc[2]['A']])
    bh_x = np.array([bhs.iloc[0]['E'], bhs.iloc[0]['P'], bhs.iloc[0]['A']])
    bh_y = np.array([bhs.iloc[1]['E'], bhs.iloc[1]['P'], bhs.iloc[1]['A']])
    bh_z = np.array([bhs.iloc[2]['E'], bhs.iloc[2]['P'], bhs.iloc[2]['A']])
    
    # Normalize identities to S²
    a_s2 = normalize_to_s2(id_a)
    b_s2 = normalize_to_s2(id_b)
    c_s2 = normalize_to_s2(id_c)
    if a_s2 is None or b_s2 is None or c_s2 is None:
        continue
    
    # Check non-degenerate
    cross = np.cross(b_s2 - a_s2, c_s2 - a_s2)
    if np.linalg.norm(cross) < 1e-8:
        continue
    
    # Solid angle of identity triangle on S²
    omega = solid_angle_triangle(a_s2, b_s2, c_s2)
    
    # CLOSED LOOP via ACT impression formation:
    # Event 1: A does X to B → A gets transient impression
    trans1 = compute_transient(id_a, bh_x, id_b, eqn_terms)
    a_after_1 = trans1[0:3]  # Actor (A) transient after event 1
    
    # Event 2: A(transient) does Y to C
    # Use A's transient as new actor fundamental for next event
    trans2 = compute_transient(a_after_1, bh_y, id_c, eqn_terms)
    a_after_2 = trans2[0:3]  # A transient after event 2
    
    # Event 3: A(transient2) does Z to ... back toward A's original meaning
    # Use A's original fundamental as object — closing the loop
    trans3 = compute_transient(a_after_2, bh_z, id_a, eqn_terms)
    a_after_3 = trans3[0:3]  # A transient after full loop
    
    # Holonomy analog: angular distance on S² between
    # A's original direction and A's direction after the loop
    a_orig_s2 = normalize_to_s2(id_a)
    a_final_s2 = normalize_to_s2(a_after_3)
    if a_final_s2 is None:
        continue
    
    holonomy_angle = angular_distance_s2(a_orig_s2, a_final_s2)
    
    # ℝ³ alternatives
    euc_loop_shift = np.linalg.norm(id_a - a_after_3)
    euc_area = 0.5 * np.linalg.norm(np.cross(id_b - id_a, id_c - id_a))
    
    results_b.append({
        'A': ids.iloc[0]['term'],
        'B': ids.iloc[1]['term'],
        'C': ids.iloc[2]['term'],
        'X': bhs.iloc[0]['term'],
        'Y': bhs.iloc[1]['term'],
        'Z': bhs.iloc[2]['term'],
        'solid_angle': omega,
        'holonomy_angle': holonomy_angle,
        'euc_loop_shift': euc_loop_shift,
        'euclidean_area': euc_area,
    })

df_b = pd.DataFrame(results_b)
print(f"\nValid loops: {len(df_b)}")

print(f"\nDescriptive statistics:")
print(df_b[['solid_angle', 'holonomy_angle', 'euc_loop_shift', 'euclidean_area']].describe().round(4))

# Correlations
r1, p1 = stats.pearsonr(df_b['solid_angle'], df_b['holonomy_angle'])
rho1, prho1 = stats.spearmanr(df_b['solid_angle'], df_b['holonomy_angle'])
r2, p2 = stats.pearsonr(df_b['euclidean_area'], df_b['holonomy_angle'])
r3, p3 = stats.pearsonr(df_b['euclidean_area'], df_b['euc_loop_shift'])
r4, p4 = stats.pearsonr(df_b['solid_angle'], df_b['euc_loop_shift'])

print(f"\n--- Holonomy angle on S² (direction change after loop) ---")
print(f"  Ω₀ → Holonomy angle:         r = {r1:.4f}  (p = {p1:.2e})  ρ = {rho1:.4f}")
print(f"  Euclidean area → Holonomy:    r = {r2:.4f}  (p = {p2:.2e})")
print(f"\n--- Euclidean loop shift in ℝ³ ---")
print(f"  Ω₀ → Euclidean loop shift:    r = {r4:.4f}  (p = {p4:.2e})")
print(f"  Euclidean area → Euc shift:   r = {r3:.4f}  (p = {p3:.2e})")

# Partial
rp1, pp1 = partial_corr(df_b['solid_angle'].values, df_b['holonomy_angle'].values,
                         df_b['euclidean_area'].values.reshape(-1,1))
print(f"\n--- Partial: Ω₀ → Holonomy | Euclidean area ---")
print(f"  r_partial = {rp1:.4f}  (p = {pp1:.2e})")

# BIC comparison
def compute_bic(y, X):
    n = len(y)
    X = np.column_stack([X, np.ones(n)])
    beta = lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    rss = np.sum(resid**2)
    k = X.shape[1]
    bic = n * np.log(rss / n) + k * np.log(n)
    r2 = 1 - rss / np.sum((y - y.mean())**2)
    return bic, r2

y = df_b['holonomy_angle'].values
bic1, r2_1 = compute_bic(y, df_b[['solid_angle']].values)
bic2, r2_2 = compute_bic(y, df_b[['euclidean_area']].values)

print(f"\n--- BIC: Predicting holonomy angle ---")
print(f"  Ω₀ (S²):           BIC = {bic1:.1f}  R² = {r2_1:.4f}")
print(f"  Euclidean area:     BIC = {bic2:.1f}  R² = {r2_2:.4f}")


# ============================================================
# ANALYSIS C: Effect of LOOP SIZE — nonmonotonicity test
# ============================================================

print("\n" + "="*60)
print("ANALYSIS C: Holonomy vs Solid Angle — Binned Analysis")
print("="*60)
print("Does holonomy angle follow Ω₀ monotonically,")
print("or does it peak and fall (as ASBH predicts for U(1))?")

# Bin by solid angle
df_b['omega_bin'] = pd.qcut(df_b['solid_angle'], q=10, duplicates='drop')
binned = df_b.groupby('omega_bin', observed=True).agg(
    mean_omega=('solid_angle', 'mean'),
    mean_holonomy=('holonomy_angle', 'mean'),
    std_holonomy=('holonomy_angle', 'std'),
    n=('holonomy_angle', 'count')
).reset_index()

print(f"\n  {'Ω₀ range':>25s}  {'mean Ω₀':>8s}  {'mean Hol':>8s}  {'std Hol':>8s}  {'N':>5s}")
print(f"  {'─'*60}")
for _, row in binned.iterrows():
    print(f"  {str(row['omega_bin']):>25s}  {row['mean_omega']:8.3f}  {row['mean_holonomy']:8.3f}  {row['std_holonomy']:8.3f}  {int(row['n']):5d}")


# ============================================================
# ANALYSIS D: Same loop geometry, different behaviors
# ============================================================

print("\n" + "="*60)
print("ANALYSIS D: Same Identity Triangle, Different Behaviors")
print("="*60)
print("Fix A,B,C (same Ω₀). Vary behaviors X,Y,Z.")
print("How much does holonomy vary? This tests whether")
print("the connection (behavior = dominanta) matters beyond geometry.")

np.random.seed(456)

# Pick 20 identity triangles, for each try 50 different behavior triples
n_triangles = 20
n_behaviors_per = 50

variance_results = []

for t in range(n_triangles):
    ids = identities.iloc[np.random.choice(len(identities), 3, replace=False)]
    id_a = np.array([ids.iloc[0]['E'], ids.iloc[0]['P'], ids.iloc[0]['A']])
    id_b = np.array([ids.iloc[1]['E'], ids.iloc[1]['P'], ids.iloc[1]['A']])
    id_c = np.array([ids.iloc[2]['E'], ids.iloc[2]['P'], ids.iloc[2]['A']])
    
    a_s2 = normalize_to_s2(id_a)
    b_s2 = normalize_to_s2(id_b)
    c_s2 = normalize_to_s2(id_c)
    if a_s2 is None or b_s2 is None or c_s2 is None:
        continue
    
    cross = np.cross(b_s2 - a_s2, c_s2 - a_s2)
    if np.linalg.norm(cross) < 1e-8:
        continue
    
    omega = solid_angle_triangle(a_s2, b_s2, c_s2)
    
    holonomies = []
    for _ in range(n_behaviors_per):
        bhs = behaviors.iloc[np.random.choice(len(behaviors), 3, replace=True)]
        bh_x = np.array([bhs.iloc[0]['E'], bhs.iloc[0]['P'], bhs.iloc[0]['A']])
        bh_y = np.array([bhs.iloc[1]['E'], bhs.iloc[1]['P'], bhs.iloc[1]['A']])
        bh_z = np.array([bhs.iloc[2]['E'], bhs.iloc[2]['P'], bhs.iloc[2]['A']])
        
        trans1 = compute_transient(id_a, bh_x, id_b, eqn_terms)
        trans2 = compute_transient(trans1[0:3], bh_y, id_c, eqn_terms)
        trans3 = compute_transient(trans2[0:3], bh_z, id_a, eqn_terms)
        
        a_final_s2 = normalize_to_s2(trans3[0:3])
        if a_final_s2 is not None:
            holonomies.append(angular_distance_s2(a_s2, a_final_s2))
    
    if len(holonomies) > 10:
        variance_results.append({
            'triangle': f"{ids.iloc[0]['term']}—{ids.iloc[1]['term']}—{ids.iloc[2]['term']}",
            'omega': omega,
            'mean_hol': np.mean(holonomies),
            'std_hol': np.std(holonomies),
            'cv_hol': np.std(holonomies) / (np.mean(holonomies) + 1e-10),
            'n': len(holonomies),
        })

df_d = pd.DataFrame(variance_results)

print(f"\n  Triangles analyzed: {len(df_d)}")
print(f"\n  Mean CV of holonomy (across behavior variations): {df_d['cv_hol'].mean():.3f}")
print(f"  This means: ~{df_d['cv_hol'].mean()*100:.0f}% of holonomy variation comes from behaviors (connection),")
print(f"  not from geometry (base). In ASBH terms: the connection matters.")

print(f"\n  {'Ω₀':>6s}  {'Mean Hol':>9s}  {'Std Hol':>9s}  {'CV':>6s}  Triangle")
print(f"  {'─'*75}")
for _, row in df_d.sort_values('omega').iterrows():
    print(f"  {row['omega']:6.3f}  {row['mean_hol']:9.3f}  {row['std_hol']:9.3f}  {row['cv_hol']:6.3f}  {row['triangle'][:50]}")


# ============================================================
# SUMMARY
# ============================================================

r_main, p_main = stats.pearsonr(df_b['solid_angle'], df_b['holonomy_angle'])
rho_main, _ = stats.spearmanr(df_b['solid_angle'], df_b['holonomy_angle'])

print(f"\n{'='*60}")
print(f"OVERALL SUMMARY")
print(f"{'='*60}")
print(f"""
ANALYSIS A (single event, actor shift on S²):
  Ω₀ → Angular shift:  r = {stats.pearsonr(df_a['solid_angle'], df_a['angular_shift_s2'])[0]:.4f}
  Euc area → Ang shift: r = {stats.pearsonr(df_a['euclidean_area'], df_a['angular_shift_s2'])[0]:.4f}

ANALYSIS B (closed loop, holonomy analog):
  Ω₀ → Holonomy angle: r = {r_main:.4f}  ρ = {rho_main:.4f}
  Euc area → Holonomy:  r = {stats.pearsonr(df_b['euclidean_area'], df_b['holonomy_angle'])[0]:.4f}

ANALYSIS C (binned): See table above for monotonicity pattern.

ANALYSIS D (same triangle, different behaviors):
  Mean CV = {df_d['cv_hol'].mean():.3f}
  → Behaviors (≈ connection) explain ~{df_d['cv_hol'].mean()*100:.0f}% variation in holonomy.

INTERPRETATION:
  If Ω₀ predicts holonomy (r > 0.3): geometry of S² matters for transitions
  If behaviors dominate (high CV): connection (dominanta) matters too
  If both: ASBH structure (base + connection) captures real dynamics
  If neither: ACT dynamics are not geometric in ASBH sense
""")
