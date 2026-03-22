# ASBH Supplement E: Open Science Materials

## Computational Analyses on Existing Data

This repository contains all code, data references, and results for the preliminary computational analyses reported in the ASBH preprint.

### Data Sources

| Source | N | Type | Access |
|:---|:---|:---|:---|
| ACT US Full Surveyor 2015 | 929 identities, 814 behaviors | EPA ratings | `actdata` R package (github.com/ahcombs/actdata) |
| ACT US 2010 Equations | 15 terms | Impression formation coefficients | `actdata` R package |
| ACT cross-cultural | 6 dictionaries (US, Morocco, Egypt, Uganda) | EPA ratings | `actdata` R package |
| Warriner et al. (2013) | 13,915 words | VAD ratings | github.com/JULIELab/XANEW |
| SPAML (Buchanan et al., 2025) | 1,000 related + 1,000 unrelated pairs | Word pairs with embedding cosine | github.com/SemanticPriming/SPAML |
| Lancaster Sensorimotor Norms (Lynott et al., 2020) | 39,707 words × 11 dimensions | Perceptual + action strength | osf.io/7emr6 (via github.com/seantrott/cs_norms) |

### Analysis Scripts

| Script | Analysis | Key Question |
|:---|:---|:---|
| `01_act_deflection_vs_omega.py` | ACT deflection vs solid angle Ω₀ | Does deflection correlate with S² geometry? |
| `02_holonomy_analog.py` | Closed loops, actor angular shift | Does holonomy-analog depend on Ω₀ or on behavior (connection)? |
| `03_priority5_ph_distribution_asymmetry.py` | Persistent homology, S² distribution, axis scales, asymmetry A→B, repeated application | Test 3 proxy, Test 0 proxy, curvature, U(1) vs ℝ |
| `04_tier2_lc_normalization_crosscultural.py` | Levi-Civita vs ACT, normalization test, cross-cultural, non-monotonicity | Connection type, Test 0, Test 4, c₁=1 vs c₁=2 |
| `05_spaml_warriner_relatedness.py` | SPAML word pairs + Warriner VAD | Does S² distance predict semantic relatedness? |
| `06_corrected_centered_warriner.py` | **CORRECTED**: centered Warriner + Ω₀ range + Test 0 proxy + Lancaster fibre | Centering fix; feasibility; norm independence; fibre test |

### CRITICAL CORRECTION

Warriner VAD uses a [1,9] scale (midpoint = 5). Scripts 05 and earlier Warriner PH used raw values, causing all words to cluster near (5, 4.2, 5.2) on S² with max Ω₀ = 7.5°. **Script 06 corrects this by centering at 5.** After centering: max Ω₀ = 360°, S² discrimination d = −0.66 (improved from −0.58), and S² becomes the better predictor by BIC for fine-grained semantic relatedness. ACT-based analyses (scripts 01–04) are unaffected (ACT uses bipolar scale centered at 0).

### Results Summary

See `results/SUMMARY.md` for a consolidated table of all findings.

### Requirements

```
python >= 3.10
numpy
pandas
scipy
ripser
persim
matplotlib (optional, for visualization)
```

### Reproducibility

All analyses use fixed random seeds. Results should be exactly reproducible on any system with the same package versions. Data is fetched from public repositories at runtime.

### Citation

If you use this code, please cite:
- ASBH preprint: [PsyArXiv DOI]
- ACT data: Combs, A. (2023). actdata R package. github.com/ahcombs/actdata
- Warriner, A.B., Kuperman, V., & Brysbaert, M. (2013). Norms of valence, arousal, and dominance for 13,915 English lemmas. Behavior Research Methods, 45(4), 1191–1207.
- Buchanan, E.M. et al. (2025). Measuring the semantic priming effect across many languages. Nature Human Behaviour.

### License

MIT
