# ASBH Computational Analyses: Consolidated Results

## 13 Analyses on 4 Datasets — Summary Table

| # | Analysis | Dataset | Key Metric | Result | ASBH Implication |
|:--|:---|:---|:---|:---|:---|
| 01 | Deflection ↔ Ω₀ | ACT | Pearson r | r = 0.04 | Deflection ≠ holonomy; different constructs |
| 02a | Actor angular shift ↔ Ω₀ | ACT | Pearson r | r = 0.24, ρ = 0.31 | **S² > Euclidean for directional shifts** |
| 02b | Closed-loop holonomy ↔ Ω₀ | ACT | Pearson r | r = 0.02 | Connection dominates over base geometry |
| 02d | Behavior CV (fixed triangle) | ACT | CV | 38% | **Connection (behavior) matters — as ASBH predicts** |
| 03a | Persistent homology | ACT (N=400) | Betti numbers | β₀=1, H₁ weak, β₂≈1 | **Compatible with S² topology** |
| 03b | S² distribution | ACT (N=929) | PCA, coverage | 56/28/15%, 83% coverage | **Genuinely 2D surface** |
| 03c | Axis scales | ACT + Warriner | σ ratio | E:P:A = 1.62:1.37:1.00 | Ellipsoidal, not round |
| 03d | Asymmetry A→B vs B→A | ACT | Mean asymmetry | **29.2° (57% of shift)** | **Strong curvature signature** |
| 03e | Repeated application | ACT | Convergence | 100% converge by step 6 | ACT → fixed point (ℝ-like, not U(1)) |
| 04a | Levi-Civita vs ACT | ACT | Alignment | −0.03 (null = 0) | LC ≠ ACT connection; expected for non-neutral state |
| 04b | Normalization test | ACT | Direction diff | 13.5° mean | Normalization approximately valid; norm matters at margins |
| 04c | Cross-cultural PH | ACT 6 cultures | Betti stability | H₂ unstable | Inconclusive; N too small |
| 04d | Non-monotonicity | ACT | Peak location | Monotone (peak at 356°) | No U(1) signature via ACT |
| **05** | **Related vs unrelated** | **SPAML+Warriner** | **Cohen's d** | **d = −0.58 (S²), −0.75 (Euclid)** | **S² works; Euclidean better** |

---

## What Supports ASBH (Part I: S² as base)

1. **Persistent homology** (03a): β₀=1, β₂≈1 — consistent with S² for ACT identities
2. **Genuinely 2D** (03b): PCA 56/28/15%, all three components contribute; not collapsed to S¹
3. **S² predicts angular shifts** (02a): r = 0.24 for Ω₀, vs r = 0.16 for Euclidean area
4. **Asymmetry = curvature** (03d): 29° mean, 57% of total shift — flat space gives zero
5. **S² discriminates semantics** (05): Related pairs closer on S² than unrelated (d = −0.58)
6. **Zero point minimal** (03b): Only 4/929 identities with ‖EPA‖ < 0.3
7. **Normalization approximately valid** (04b): 13.5° mean direction difference for same-direction/different-norm pairs

## What Does Not Support ASBH (Part II: U(1) fibre)

1. **Repeated application converges** (03e): 100% to fixed point — ℝ-bundle behavior in ACT
2. **Monotone shift** (04d): No peak-and-decline pattern expected from U(1)
3. **LC not aligned with ACT** (04a): Levi-Civita transport ≠ ACT transition direction

## What Is Ambiguous

1. **Euclidean better for discrimination** (05): d = −0.75 vs −0.58 — norm carries ~30% extra info
2. **Ellipsoidal metric** (03c): E:P:A = 1.62:1.37:1.00 — round S² is first approximation
3. **Cross-cultural** (04c): Inconclusive at N=300; needs larger samples
4. **H₁ feature in PH** (03a): One weak H₁ (lifespan 0.699) — may be anisotropy artifact

## Critical Caveat

ACT impression formation equations model **deflection minimization** (convergent by construction), not **parallel transport** (holonomy). The null results for U(1) (#03e, #04d) may reflect limitations of ACT as a proxy, not absence of fibre structure in affective space. Empirical Tests 0–2 with behavioral RT data remain necessary.

---

## Axis Scale Estimates (for ellipsoidal correction)

| Source | σ_E (or V) | σ_P (or D) | σ_A | Ratio |
|:---|:---|:---|:---|:---|
| ACT US 2015 | 1.559 | 1.317 | 0.963 | 1.62 : 1.37 : 1.00 |
| Warriner 2013 | 1.275 | 0.938 | 0.896 | 1.42 : 1.05 : 1.00 |
| ACT Egypt 2015 | 1.83 | 1.25 | 0.82 | 2.2 : 1.5 : 1.0 |
| ACT Morocco 2015 | 1.63 | 1.24 | 0.87 | 1.9 : 1.4 : 1.0 |

Evaluation/Valence consistently has the widest spread. Activity consistently the narrowest. Round metric (1:1:1) is a ~20% approximation.

---

## CRITICAL CORRECTION (v2.0.1)

Warriner VAD uses scale [1,9]. Previous analyses (#05, Warriner PH) projected raw values to S², causing all words to cluster near (5, 4.2, 5.2) with max Ω₀ = 7.5°. **After centering at midpoint 5:** max Ω₀ = 360°, full S² coverage restored. ACT-based analyses (#01–#04) unaffected (ACT uses bipolar scale centered at 0).

### Corrected and New Analyses (Second Wave)

| # | Analysis | Result | ASBH Implication |
|:--|:---|:---|:---|
| 05* | SPAML × Centered Warriner | d = −0.66 (S²), −0.75 (Euclid); **S² better BIC for gradations** | **S² better than Euclidean for fine-grained prediction** |
| J | Ω₀ range (centered) | max = 360°, 7.4% > 180° | **Test 1(d) FEASIBLE with word stimuli** |
| G | Test 0 proxy (norm independence) | Norm ⊥ direction (p = 0.64) | **S² × ℝ₊ correct decomposition** |
| E | Lancaster fibre test | **Within/Between = 16.6; 5.5/6 modalities** | **FIBRE STRONGLY SUPPORTED** |
| PH* | PH centered Warriner | β₀=1, H₁ weak, β₂≈1 | Compatible with S² |

### Key Finding: Lancaster Fibre Test (Analysis E)

Words with the same EPA direction (same point on S²) have 16.6× more variation in sensorimotor modality profiles *within* clusters than *between* clusters. 5.5 out of 6 dominant modalities appear per cluster. This means: knowing a word's position on S² tells you almost nothing about its sensorimotor modality. Modality "lives" in a different space than amodal content — **exactly what the fibre concept predicts.**

This is the most direct empirical evidence for the fibre in all 17 analyses.

### Third Wave Analyses (Script 07)

| # | Analysis | Result | ASBH Implication |
|:--|:---|:---|:---|
| S4 | Deflection × Ω₀ at fixed norm | Partial r(0.196) ≈ raw r(0.181) | **Deflection and Ω₀ genuinely measure different things** |
| S4b | **Stratification by norm** | **Low norm: r=0.273, High: r=0.110** | **★ PREDICTION #9 CONFIRMED (K=1/r²)** |
| S5 | Ellipsoidal vs round Ω₀ | **ΔBIC = −10.6** | **Ellipsoidal significantly better** |
| SX | SPAML trial-level RT | r(norm,RT) = −0.022 (n.s.) | Norm doesn't affect single-word RT |

**Key finding: Stratification (S4b)** — correlation between Ω₀ and deflection monotonically decreases with EPA norm (0.273 → 0.198 → 0.110), exactly as predicted by K=1/r²: weaker stimuli have higher curvature → stronger path-dependence. This was not planned as a test of prediction #9 but directly confirms it.

---

## Data Availability

- ACT dictionaries and equations: https://github.com/ahcombs/actdata
- Warriner VAD norms: https://github.com/JULIELab/XANEW
- SPAML data: https://github.com/SemanticPriming/SPAML
- All analysis code: this repository
