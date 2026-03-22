"""
ASBH–ACT Compatibility Test
============================
Computes correlation between ACT deflection and ASBH solid angle (Ω₀)
on S² for Actor–Behavior–Object triples.

Question: When ACT says "this event creates large deflection",
does ASBH say "this event covers a large solid angle on the sphere"?
"""

import numpy as np
import pandas as pd
from itertools import product
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. LOAD ACT DICTIONARIES
# ============================================================

def load_dict(path):
    """Load an ACT EPA dictionary CSV."""
    df = pd.read_csv(path, encoding='utf-8-sig')
    df.columns = df.columns.str.strip()
    # Keep only term, E, P, A (first set — averaged)
    df = df[['term', 'E', 'P', 'A']].copy()
    df['term'] = df['term'].str.strip()
    return df

base = '/home/claude/actdata/data-raw/dicts/means_only/'
identities = load_dict(base + 'usfullsurveyor2015_identities.csv')
behaviors  = load_dict(base + 'usfullsurveyor2015_behaviors.csv')

print(f"Identities: {len(identities)} terms")
print(f"Behaviors:  {len(behaviors)} terms")
print(f"\nSample identities:")
print(identities.head(10).to_string(index=False))
print(f"\nSample behaviors:")
print(behaviors.head(10).to_string(index=False))

# ============================================================
# 2. LOAD IMPRESSION FORMATION EQUATIONS
# ============================================================

def load_equations(path):
    """Parse ACT impression formation equation coefficients.
    
    Z-code format: 9 digits = exponents for (Ae, Ap, Aa, Be, Bp, Ba, Oe, Op, Oa)
    9 output columns = transient (Ae', Ap', Aa', Be', Bp', Ba', Oe', Op', Oa')
    """
    terms = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            zcode = parts[0]
            coeffs = [float(x) for x in parts[1:]]
            # Parse Z-code: Z followed by 9 digits
            exponents = [int(d) for d in zcode[1:]]
            terms.append((exponents, coeffs))
    return terms

eqn_terms = load_equations('/home/claude/actdata/data-raw/eqns/us2010_impressionabo_f.dat')
print(f"\nEquation terms: {len(eqn_terms)}")

def compute_transient(actor_epa, behavior_epa, object_epa, eqn_terms):
    """Compute transient EPA impressions after an ABO event.
    
    Returns 9-vector: (Ae', Ap', Aa', Be', Bp', Ba', Oe', Op', Oa')
    """
    # Input vector: (Ae, Ap, Aa, Be, Bp, Ba, Oe, Op, Oa)
    inputs = np.array([
        actor_epa[0], actor_epa[1], actor_epa[2],
        behavior_epa[0], behavior_epa[1], behavior_epa[2],
        object_epa[0], object_epa[1], object_epa[2]
    ])
    
    result = np.zeros(9)
    for exponents, coeffs in eqn_terms:
        # Compute the product of input^exponent for each term
        term_value = 1.0
        for j, exp in enumerate(exponents):
            if exp > 0:
                term_value *= inputs[j] ** exp
        result += term_value * np.array(coeffs)
    
    return result

def compute_deflection(actor_epa, behavior_epa, object_epa, eqn_terms):
    """Compute ACT deflection = sum of squared differences between
    fundamental sentiments and transient impressions."""
    fundamental = np.array([
        actor_epa[0], actor_epa[1], actor_epa[2],
        behavior_epa[0], behavior_epa[1], behavior_epa[2],
        object_epa[0], object_epa[1], object_epa[2]
    ])
    transient = compute_transient(actor_epa, behavior_epa, object_epa, eqn_terms)
    deflection = np.sum((fundamental - transient) ** 2)
    return deflection

# ============================================================
# 3. SOLID ANGLE ON S²
# ============================================================

def normalize_to_s2(epa):
    """Project EPA vector onto S²."""
    v = np.array(epa, dtype=float)
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        return None  # Zero point — undefined on S²
    return v / norm

def solid_angle_triangle(a, b, c):
    """Compute solid angle (spherical excess) of triangle on S²
    with vertices a, b, c (unit vectors).
    
    Uses the formula: tan(Ω/2) = |a·(b×c)| / (1 + a·b + a·c + b·c)
    (Van Oosterom & Strackee, 1983)
    """
    a, b, c = np.array(a), np.array(b), np.array(c)
    
    numerator = np.abs(np.dot(a, np.cross(b, c)))
    denominator = 1.0 + np.dot(a, b) + np.dot(a, c) + np.dot(b, c)
    
    if denominator <= 0:
        # Points span more than hemisphere — use extended formula
        return 2 * np.pi - solid_angle_triangle(a, b, -c)  # fallback
    
    omega = 2.0 * np.arctan2(numerator, denominator)
    return omega

def euclidean_area(epa_a, epa_b, epa_c):
    """Area of triangle in ℝ³ (not normalized)."""
    a, b, c = np.array(epa_a), np.array(epa_b), np.array(epa_c)
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a))

def cosine_distance_sum(epa_a, epa_b, epa_c):
    """Sum of pairwise cosine distances."""
    def cos_dist(x, y):
        x, y = np.array(x), np.array(y)
        d = np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-10)
        return 1 - d
    return cos_dist(epa_a, epa_b) + cos_dist(epa_b, epa_c) + cos_dist(epa_a, epa_c)

# ============================================================
# 4. GENERATE ABO TRIPLES AND COMPUTE BOTH MEASURES
# ============================================================

print("\n" + "="*60)
print("GENERATING TRIPLES AND COMPUTING MEASURES")
print("="*60)

# Strategy: sample random ABO triples from the dictionary
np.random.seed(42)

n_triples = 3000

# Sample actors, behaviors, objects
actor_indices = np.random.choice(len(identities), n_triples, replace=True)
behavior_indices = np.random.choice(len(behaviors), n_triples, replace=True)
object_indices = np.random.choice(len(identities), n_triples, replace=True)

results = []

for i in range(n_triples):
    actor_row = identities.iloc[actor_indices[i]]
    behavior_row = behaviors.iloc[behavior_indices[i]]
    object_row = identities.iloc[object_indices[i]]
    
    a_epa = [actor_row['E'], actor_row['P'], actor_row['A']]
    b_epa = [behavior_row['E'], behavior_row['P'], behavior_row['A']]
    o_epa = [object_row['E'], object_row['P'], object_row['A']]
    
    # Normalize to S²
    a_s2 = normalize_to_s2(a_epa)
    b_s2 = normalize_to_s2(b_epa)
    o_s2 = normalize_to_s2(o_epa)
    
    if a_s2 is None or b_s2 is None or o_s2 is None:
        continue
    
    # Check for degenerate triangle (collinear points)
    cross = np.cross(b_s2 - a_s2, o_s2 - a_s2)
    if np.linalg.norm(cross) < 1e-8:
        continue
    
    # Compute solid angle on S²
    omega = solid_angle_triangle(a_s2, b_s2, o_s2)
    
    # Compute ACT deflection
    deflection = compute_deflection(a_epa, b_epa, o_epa, eqn_terms)
    
    # Compute alternative predictors
    euc_area = euclidean_area(a_epa, b_epa, o_epa)
    cos_dist = cosine_distance_sum(a_epa, b_epa, o_epa)
    
    # EPA norms
    a_norm = np.linalg.norm(a_epa)
    b_norm = np.linalg.norm(b_epa)
    o_norm = np.linalg.norm(o_epa)
    
    results.append({
        'actor': actor_row['term'],
        'behavior': behavior_row['term'],
        'object': object_row['term'],
        'deflection': deflection,
        'solid_angle': omega,
        'euclidean_area': euc_area,
        'cosine_dist_sum': cos_dist,
        'actor_norm': a_norm,
        'behavior_norm': b_norm,
        'object_norm': o_norm,
    })

df = pd.DataFrame(results)
print(f"\nValid triples: {len(df)}")
print(f"\nDescriptive statistics:")
print(df[['deflection', 'solid_angle', 'euclidean_area', 'cosine_dist_sum']].describe().round(4))

# ============================================================
# 5. CORRELATION ANALYSIS
# ============================================================

print("\n" + "="*60)
print("CORRELATION ANALYSIS")
print("="*60)

# Primary question: deflection ↔ solid angle
r_omega, p_omega = stats.pearsonr(df['solid_angle'], df['deflection'])
rho_omega, p_rho_omega = stats.spearmanr(df['solid_angle'], df['deflection'])

# Comparison predictors
r_euc, p_euc = stats.pearsonr(df['euclidean_area'], df['deflection'])
r_cos, p_cos = stats.pearsonr(df['cosine_dist_sum'], df['deflection'])

print(f"\n--- Deflection vs Geometric Predictors ---")
print(f"")
print(f"  Solid angle Ω₀ (S²):    r = {r_omega:.4f}  (p = {p_omega:.2e})  ρ = {rho_omega:.4f}")
print(f"  Euclidean area (ℝ³):     r = {r_euc:.4f}  (p = {p_euc:.2e})")
print(f"  Cosine distance sum:     r = {r_cos:.4f}  (p = {p_cos:.2e})")

# Partial correlations: does Ω₀ predict deflection BEYOND euclidean area?
from numpy.linalg import lstsq

def partial_correlation(x, y, z):
    """Partial correlation of x and y, controlling for z."""
    # Residualize x on z
    z = np.column_stack([z, np.ones(len(z))])
    beta_x = lstsq(z, x, rcond=None)[0]
    resid_x = x - z @ beta_x
    beta_y = lstsq(z, y, rcond=None)[0]
    resid_y = y - z @ beta_y
    return stats.pearsonr(resid_x, resid_y)

r_partial, p_partial = partial_correlation(
    df['solid_angle'].values,
    df['deflection'].values,
    df['euclidean_area'].values
)

r_partial2, p_partial2 = partial_correlation(
    df['solid_angle'].values,
    df['deflection'].values,
    df[['euclidean_area', 'cosine_dist_sum']].values
)

print(f"\n--- Partial Correlations (Ω₀ → Deflection, controlling for alternatives) ---")
print(f"")
print(f"  Controlling Euclidean area:              r_partial = {r_partial:.4f}  (p = {p_partial:.2e})")
print(f"  Controlling Euclidean area + cosine dist: r_partial = {r_partial2:.4f}  (p = {p_partial2:.2e})")

# ============================================================
# 6. MODEL COMPARISON (BIC)
# ============================================================

print(f"\n--- Model Comparison (BIC) ---")

def compute_bic(y, X):
    """BIC for OLS regression y ~ X."""
    n = len(y)
    X = np.column_stack([X, np.ones(n)])
    beta = lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    rss = np.sum(resid**2)
    k = X.shape[1]
    bic = n * np.log(rss / n) + k * np.log(n)
    r2 = 1 - rss / np.sum((y - y.mean())**2)
    return bic, r2

y = df['deflection'].values

bic_omega, r2_omega = compute_bic(y, df[['solid_angle']].values)
bic_euc, r2_euc = compute_bic(y, df[['euclidean_area']].values)
bic_cos, r2_cos = compute_bic(y, df[['cosine_dist_sum']].values)
bic_combined, r2_combined = compute_bic(y, df[['euclidean_area', 'cosine_dist_sum']].values)

print(f"")
print(f"  Model                        BIC        R²")
print(f"  {'─'*50}")
print(f"  Ω₀ (solid angle, S²)       {bic_omega:10.1f}   {r2_omega:.4f}")
print(f"  Euclidean area (ℝ³)        {bic_euc:10.1f}   {r2_euc:.4f}")
print(f"  Cosine distance sum        {bic_cos:10.1f}   {r2_cos:.4f}")
print(f"  Euclidean + Cosine         {bic_combined:10.1f}   {r2_combined:.4f}")

# ============================================================
# 7. EFFECT OF EPA NORM (test 0 relevance)
# ============================================================

print(f"\n--- EPA Norm Effects (Test 0 relevance) ---")

mean_norm = (df['actor_norm'] + df['behavior_norm'] + df['object_norm']) / 3
r_norm_defl, p_norm_defl = stats.pearsonr(mean_norm, df['deflection'])
r_norm_omega, p_norm_omega = stats.pearsonr(mean_norm, df['solid_angle'])

print(f"")
print(f"  Mean EPA norm → Deflection:   r = {r_norm_defl:.4f}  (p = {p_norm_defl:.2e})")
print(f"  Mean EPA norm → Solid angle:  r = {r_norm_omega:.4f}  (p = {p_norm_omega:.2e})")

# ============================================================
# 8. SHOW EXTREME EXAMPLES
# ============================================================

print(f"\n--- Top 10 highest deflection events ---")
top = df.nlargest(10, 'deflection')
for _, row in top.iterrows():
    print(f"  {row['actor']:20s} {row['behavior']:20s} {row['object']:20s}  "
          f"D={row['deflection']:6.1f}  Ω={row['solid_angle']:.3f}")

print(f"\n--- Top 10 lowest deflection events ---")
bot = df.nsmallest(10, 'deflection')
for _, row in bot.iterrows():
    print(f"  {row['actor']:20s} {row['behavior']:20s} {row['object']:20s}  "
          f"D={row['deflection']:6.1f}  Ω={row['solid_angle']:.3f}")

# ============================================================
# 9. SUMMARY
# ============================================================

print(f"\n{'='*60}")
print(f"SUMMARY")
print(f"{'='*60}")
print(f"""
N triples: {len(df)}
Dictionary: US Full Surveyor 2015
Equations: US 2010

PRIMARY RESULT:
  Correlation(Ω₀, Deflection) = {r_omega:.4f}  (p = {p_omega:.2e})
  Spearman ρ(Ω₀, Deflection)  = {rho_omega:.4f}

COMPARISON:
  Ω₀ (S²) BIC:          {bic_omega:.1f}  (R² = {r2_omega:.4f})
  Euclidean area BIC:    {bic_euc:.1f}  (R² = {r2_euc:.4f})
  Cosine dist BIC:       {bic_cos:.1f}  (R² = {r2_cos:.4f})
  
PARTIAL (Ω₀ → Deflection | Euclidean area):
  r_partial = {r_partial:.4f}  (p = {p_partial:.2e})

INTERPRETATION:
  r > 0.3, Ω₀ best BIC  → Strong support for ASBH–ACT compatibility
  r > 0.3, Ω₀ not best   → Correlation exists but S² not specific
  r ≈ 0                  → ASBH and ACT measure different things
  r < 0                  → Unexpected; needs investigation
""")
