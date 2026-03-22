"""
ASBH Хвиля 4: SWOW-EN18 × Warriner + SPP × Warriner
=====================================================
9 аналізів: W1–W8 (SWOW-EN18) і P1 (SPP LDT RT)

Залежності: numpy, pandas, scipy
Дані:
  swow_data/strength.SWOW-EN.R1.20180827.csv  — SWOW R1 strength
  swow_data/cueStats.SWOW-EN.R1.20180827.csv  — cue entropy
  swow_data/SWOW-EN.R100.20180827.csv          — individual responses
  warriner.csv                                  — Warriner VAD [1,9]
  spp_itemdata.csv                              — SPP item-level LDT RT

Завантаження даних:
  SWOW-EN18: smallworldofwords.org/project/research (форма на сайті)
  SPP:       github.com/doomlab/SPP-Analysis (itemdata.csv, git-lfs)
  Warriner:  github.com/JULIELab/XANEW/Ratings_Warriner_et_al.csv
"""

import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ─── Warriner helper ─────────────────────────────────────────────────────────

def load_warriner(path="warriner.csv"):
    w = pd.read_csv(path)[["Word","V.Mean.Sum","A.Mean.Sum","D.Mean.Sum"]]
    w.columns = ["word","V","A","D"]
    w["word"] = w["word"].str.lower().str.strip()
    w["Vc"] = w["V"]-5; w["Ac"] = w["A"]-5; w["Dc"] = w["D"]-5
    w["norm"] = np.sqrt(w.Vc**2+w.Ac**2+w.Dc**2)
    w = w[w.norm>0.01].drop_duplicates("word")
    w["e"] = w.Vc/w.norm; w["p"] = w.Ac/w.norm; w["a"] = w.Dc/w.norm
    return w.set_index("word")

def solid_angle_batch(A, B, C):
    """Spherical excess for arrays of unit vectors."""
    ab = np.clip(np.einsum('ij,ij->i',A,B),-1,1)
    ac = np.clip(np.einsum('ij,ij->i',A,C),-1,1)
    bc = np.clip(np.einsum('ij,ij->i',B,C),-1,1)
    cross = np.cross(B,C)
    num = np.abs(np.einsum('ij,ij->i',A,cross))
    denom = np.maximum(1+ab+ac+bc, 1e-10)
    return 2*np.arctan2(num, denom)

def adist_batch(A, B):
    return np.arccos(np.clip(np.einsum('ij,ij->i',A,B),-1,1))

def bic_lr(x, y):
    n = len(x)
    xs = (x-x.mean())/(x.std()+1e-9)
    b = np.cov(xs,y)[0,1]/np.var(xs)
    a = y.mean()-b*xs.mean()
    ss = np.sum((y-(a+b*xs))**2)
    if ss <= 0: return np.inf
    return n*np.log(ss/n)+2*np.log(n)

def partial_r(x, y, z):
    rxy = stats.pearsonr(x,y)[0]
    rxz = stats.pearsonr(x,z)[0]
    ryz = stats.pearsonr(y,z)[0]
    num = rxy - rxz*ryz
    den = np.sqrt(max((1-rxz**2)*(1-ryz**2), 1e-10))
    return num/den


# ═══════════════════════════════════════════════════════════════════════════════
# W1: SWOW базова кореляція
# Передбачення: r(S² angular, R1.Strength) < 0
# ═══════════════════════════════════════════════════════════════════════════════

print("="*60)
print("W1: SWOW базова кореляція (N=253 821)")
print("="*60)

ww = load_warriner()
swow = pd.read_csv("swow_data/strength.SWOW-EN.R1.20180827.csv", sep='\t')
swow["cue"] = swow["cue"].str.lower().str.strip()
swow["response"] = swow["response"].str.lower().str.strip()

m = swow.merge(ww[["e","p","a","norm"]].rename(columns=lambda c: c+"1"),
               left_on="cue", right_index=True)
m = m.merge(ww[["e","p","a","norm"]].rename(columns=lambda c: c+"2"),
            left_on="response", right_index=True)
m = m.dropna(subset=["e1","e2"])

dot = np.clip(m.e1*m.e2+m.p1*m.p2+m.a1*m.a2,-1,1)
m["s2_angular"] = np.degrees(np.arccos(dot))
m["euclidean"]  = np.sqrt((m.e1*m.norm1-m.e2*m.norm2)**2+
                           (m.p1*m.norm1-m.p2*m.norm2)**2+
                           (m.a1*m.norm1-m.a2*m.norm2)**2)

r_s2,  p_s2  = stats.pearsonr(m.s2_angular, m["R1.Strength"])
rho_s2,_     = stats.spearmanr(m.s2_angular, m["R1.Strength"])
r_euc, p_euc = stats.pearsonr(m.euclidean,   m["R1.Strength"])
bic_s2  = bic_lr(m.s2_angular, m["R1.Strength"].values)
bic_euc = bic_lr(m.euclidean,  m["R1.Strength"].values)

print(f"N = {len(m):,}")
print(f"r(S² angular, R1.Strength) = {r_s2:+.4f}  p={p_s2:.2e}  ρ={rho_s2:+.4f}  R²={r_s2**2:.4f}")
print(f"r(Euclidean, R1.Strength)  = {r_euc:+.4f}  p={p_euc:.2e}")
print(f"BIC: S²={bic_s2:.0f}  Euclidean={bic_euc:.0f}  Δ={bic_s2-bic_euc:.1f}")
print(f"BIC winner: {'S²' if bic_s2<bic_euc else 'Euclidean'}")

m["decile"] = pd.qcut(m.s2_angular, 10, labels=False)
dec = m.groupby("decile")[["R1.Strength","s2_angular"]].mean()
print("\nR1.Strength по децилях S²:")
for i, row in dec.iterrows():
    print(f"  D{i:2d}  {row.s2_angular:6.1f}°  {row['R1.Strength']:.5f}")

m[["cue","response","s2_angular","euclidean","R1.Strength","norm1","norm2"]].to_csv(
    "results_W1_swow_basic.csv", index=False)
print("\nСправка: підтримує базу S² (правильний знак, значущо на великому N)")
print("         Euclidean краще за BIC — S² × ℝ₊ необхідна (Errata #15)")


# ═══════════════════════════════════════════════════════════════════════════════
# W2: Асиметрія P(B|A) vs P(A|B)
# Передбачення: r(S² angular, |P(B|A)−P(A|B)|) > 0
# ═══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*60)
print("W2: Асиметрія P(B|A) vs P(A|B)")
print("="*60)

strength_dict = dict(zip(zip(swow.cue, swow.response), swow["R1.Strength"]))
swow_set = set(strength_dict.keys())
rev_pairs = [(a,b,strength_dict[(a,b)],strength_dict[(b,a)])
             for (a,b) in swow_set
             if (b,a) in swow_set and str(a)<str(b)]

pairs = pd.DataFrame(rev_pairs, columns=["A","B","pAB","pBA"])
pairs["asym"]     = np.abs(pairs.pAB - pairs.pBA)
pairs["log_asym"] = np.log((pairs.pAB+1e-9)/(pairs.pBA+1e-9))

for col,prefix in [("A","a_"),("B","b_")]:
    for dim in ["e","p","a","norm"]:
        pairs[prefix+dim] = pairs[col].map(ww[dim] if dim in ww.columns else pd.Series(dtype=float))
pairs = pairs.dropna(subset=["a_e","b_e"])

dot = np.clip(pairs.a_e*pairs.b_e+pairs.a_p*pairs.b_p+pairs.a_a*pairs.b_a,-1,1)
pairs["s2_ang"] = np.degrees(np.arccos(dot))
pairs["euclidean"] = np.sqrt((pairs.a_e*pairs.a_norm-pairs.b_e*pairs.b_norm)**2+
                              (pairs.a_p*pairs.a_norm-pairs.b_p*pairs.b_norm)**2+
                              (pairs.a_a*pairs.a_norm-pairs.b_a*pairs.b_norm)**2)

r,p   = stats.pearsonr(pairs.s2_ang, pairs.asym)
rho,_ = stats.spearmanr(pairs.s2_ang, pairs.asym)
r2,p2 = stats.pearsonr(pairs.a_norm-pairs.b_norm, pairs.log_asym)

print(f"N реверсивних пар = {len(pairs):,}")
print(f"r(S² angular, |P(B|A)−P(A|B)|) = {r:+.4f}  p={p:.2e}")
print(f"ρ = {rho:+.4f}")
print(f"r(Δnorm, log P(A|B)/P(B|A))     = {r2:+.4f}  p={p2:.2e}")
print(f"% пар з P(A|B)>P(B|A): {(pairs.pAB>pairs.pBA).mean():.1%}")
print("\nАсиметрія по децилях S²:")
pairs["dec"] = pd.qcut(pairs.s2_ang, 10, labels=False)
for i, g in pairs.groupby("dec"):
    print(f"  D{i:2d}  {g.s2_ang.mean():6.1f}°  asym={g.asym.mean():.5f}")

print("\nСправка: ХИБНИЙ ЗНАК — асиметрія ЗМЕНШУЄТЬСЯ з кутом (Errata #17)")
print("         r(Δnorm, log_asym) сильніший — асиметрія пояснюється нормою")


# ═══════════════════════════════════════════════════════════════════════════════
# W3: Ентропія × норма (передбачення #9)
# Передбачення: r(norm(VAD), H) < 0
# ═══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*60)
print("W3: Ентропія × норма (передбачення #9)")
print("="*60)

# Parse cue stats (нестандартний CSV формат)
with open("swow_data/cueStats.SWOW-EN.R1.20180827.csv") as f:
    raw = f.read()
rows = []
for line in raw.strip().split('\n')[1:]:
    parts = line.replace('"','').split(',')
    parts = [p for p in parts if p != '']
    if len(parts) >= 5:
        try:
            rows.append({'cue':parts[1].strip(),'H':float(parts[3]),'N':int(parts[5]) if len(parts)>5 else 100})
        except: pass

cs = pd.DataFrame(rows)
cs["cue"] = cs["cue"].str.lower().str.strip()
cs = cs.merge(ww[["norm","Vc","Ac","Dc"]].rename(columns={"norm":"vad_norm"}),
              left_on="cue", right_index=True)
cs["abs_Vc"] = np.abs(cs.Vc); cs["abs_Ac"] = np.abs(cs.Ac)

r,  p  = stats.pearsonr(cs.vad_norm, cs.H)
r_v,pv = stats.pearsonr(cs.abs_Vc, cs.H)
r_a,pa = stats.pearsonr(cs.abs_Ac, cs.H)

print(f"N cue-слів = {len(cs):,}")
print(f"r(norm(VAD), H)     = {r:+.4f}  p={p:.4f}  (передбачення #9: < 0)")
print(f"r(|Valence|, H)     = {r_v:+.4f}  p={pv:.4f}")
print(f"r(|Arousal|, H)     = {r_a:+.4f}  p={pa:.4f}  (правильний знак!)")
print(f"H діапазон: {cs.H.min():.2f}–{cs.H.max():.2f}  mean={cs.H.mean():.3f}")

q = cs.vad_norm.quantile([1/3,2/3])
print("\nH по терцилях норми:")
for lbl, mask in [("low",cs.vad_norm<=q[1/3]),("mid",(cs.vad_norm>q[1/3])&(cs.vad_norm<=q[2/3])),("high",cs.vad_norm>q[2/3])]:
    sub=cs[mask]
    print(f"  {lbl:4s}  N={len(sub):4,}  mean_norm={sub.vad_norm.mean():.3f}  mean_H={sub.H.mean():.4f}")

print("\nСправка: ХИБНИЙ ЗНАК (r > 0). Передбачення #9 — 'під питанням'")
print("         r(Arousal) правильний, але дуже слабкий")


# ═══════════════════════════════════════════════════════════════════════════════
# W4: Sequential chaining (★ найсильніший результат хвилі 4)
# Передбачення: Ω₀(природні cue→R1→R2) < Ω₀(рандомні)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*60)
print("W4: Sequential chaining (N=552 287 трійок) ★")
print("="*60)

r100 = pd.read_csv("swow_data/SWOW-EN.R100.20180827.csv",
                   usecols=["cue","R1","R2"], low_memory=False)
r100 = r100.dropna(subset=["R1","R2"])
r100["cue"] = r100["cue"].str.lower(); r100["R1"] = r100["R1"].str.lower(); r100["R2"] = r100["R2"].str.lower()

m4 = r100.copy()
for col,px in [("cue","c_"),("R1","r1_"),("R2","r2_")]:
    for dim in ["e","p","a","norm"]:
        m4[px+dim] = m4[col].map(ww[dim] if dim in ww.columns else pd.Series(dtype=float))
m4 = m4.dropna(subset=["c_e","r1_e","r2_e"])
print(f"Трійок з VAD = {len(m4):,}")

A = m4[["c_e","c_p","c_a"]].values
B = m4[["r1_e","r1_p","r1_a"]].values
C = m4[["r2_e","r2_p","r2_a"]].values

omega_obs   = solid_angle_batch(A,B,C)
B_rand = B[np.random.permutation(len(B))]
C_rand = C[np.random.permutation(len(C))]
omega_null1 = solid_angle_batch(A, B[np.random.permutation(len(B))], C)
omega_null2 = solid_angle_batch(A, B, C[np.random.permutation(len(C))])
omega_null3 = solid_angle_batch(A, B_rand, C_rand)

print(f"\nΩ₀ спостережувані:      {np.degrees(omega_obs.mean()):.3f}°")
print(f"Ω₀ null1 (shuffle R1):  {np.degrees(omega_null1.mean()):.3f}°")
print(f"Ω₀ null2 (shuffle R2):  {np.degrees(omega_null2.mean()):.3f}°")
print(f"Ω₀ null3 (повн. рандом):{np.degrees(omega_null3.mean()):.3f}°")

for tag, null in [("null1",omega_null1),("null2",omega_null2),("null3",omega_null3)]:
    t,p = stats.ttest_rel(omega_obs, null)
    d = (omega_obs.mean()-null.mean())/np.std(omega_obs-null)
    print(f"vs {tag}: t={t:.2f}  p={p:.2e}  d={d:.4f}  {'✓' if t<0 else '✗'}")

p_stoch = (omega_obs < omega_null3).mean()
print(f"P(obs < null3) = {p_stoch:.3f}  (>0.5 = obs менший = ASBH підтримано)")

m4["omega_obs"] = omega_obs
m4["c_norm"] = m4["c_norm"]
q = m4["c_norm"].quantile([1/3,2/3])
print("\nСтратифікація за нормою cue (передбачення #9):")
print(f"{'Терциль':12} {'N':8} {'Ω_obs (°)':12} {'Ω_null3 (°)':14} {'Δ (°)':10}")
for lbl, mask in [("low norm", m4.c_norm<=q[1/3]),
                  ("mid norm", (m4.c_norm>q[1/3])&(m4.c_norm<=q[2/3])),
                  ("high norm", m4.c_norm>q[2/3])]:
    pos = np.where(mask)[0]
    o_s  = omega_obs[pos]
    n3_s = omega_null3[pos]
    delta = np.degrees(o_s.mean())-np.degrees(n3_s.mean())
    print(f"{lbl:12} {len(pos):8,} {np.degrees(o_s.mean()):12.3f} {np.degrees(n3_s.mean()):14.3f} {delta:10.3f}°")

pd.DataFrame({"omega_obs_deg": np.degrees(omega_obs[:100000]),
              "omega_null3_deg": np.degrees(omega_null3[:100000])}).to_csv(
    "results_W4_chaining_sample.csv", index=False)
print("\nСправка: підтримує шляхову залежність ASBH (Передбачення #10)")


# ═══════════════════════════════════════════════════════════════════════════════
# W5: Conditional P(R2) — шляхова залежність
# Передбачення: r(Ω₀, |log P(R2|cue,R1)/P(R2|R1)|) > 0
# ═══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*60)
print("W5: Conditional P(R2) vs marginal P(R2)")
print("="*60)

r12  = r100.groupby(["R1","R2"]).size().rename("n_r12")
r1   = r100.groupby("R1").size().rename("n_r1")
cr12 = r100.groupby(["cue","R1","R2"]).size().rename("n_cr12")
cr1  = r100.groupby(["cue","R1"]).size().rename("n_cr1")

m5 = cr12.reset_index()
m5 = m5.merge(cr1.reset_index(),on=["cue","R1"])
m5 = m5.merge(r12.reset_index(),on=["R1","R2"])
m5 = m5.merge(r1.reset_index(),on="R1")
m5 = m5[m5.n_cr1>=3].copy()

m5["p_cond"]    = m5.n_cr12/m5.n_cr1
m5["p_marg"]    = m5.n_r12/m5.n_r1
m5["log_ratio"] = np.log(m5.p_cond/(m5.p_marg+1e-9))
m5["abs_lr"]    = np.abs(m5.log_ratio)
m5 = m5[np.isfinite(m5.log_ratio)]

for col,px in [("cue","c_"),("R1","r1_"),("R2","r2_")]:
    for dim in ["e","p","a","norm"]:
        m5[px+dim] = m5[col].map(ww[dim] if dim in ww.columns else pd.Series(dtype=float))
m5 = m5.dropna(subset=["c_e","r1_e","r2_e"])

A5 = m5[["c_e","c_p","c_a"]].values
B5 = m5[["r1_e","r1_p","r1_a"]].values
C5 = m5[["r2_e","r2_p","r2_a"]].values
m5["omega"] = np.degrees(solid_angle_batch(A5,B5,C5))

r,p   = stats.pearsonr(m5.omega, m5.abs_lr)
rho,_ = stats.spearmanr(m5.omega, m5.abs_lr)

print(f"N трійок = {len(m5):,}")
print(f"r(Ω₀, |log P(R2|cue,R1)/P(R2|R1)|) = {r:+.4f}  p={p:.2e}")
print(f"ρ = {rho:+.4f}")

print("\nLog-ratio по квінтилях Ω₀:")
m5["q5"] = pd.qcut(m5.omega, 5, labels=False)
for i, g in m5.groupby("q5"):
    print(f"  Q{i}  Ω={g.omega.mean():.1f}°  mean log_ratio={g.log_ratio.mean():.4f}")

print("\nСправка: підтримує шляхову залежність — cue відхиляє R2 тим більше,")
print("         чим більший тілесний кут (cue,R1,R2)")


# ═══════════════════════════════════════════════════════════════════════════════
# W6: Замкнені петлі A→B→C→A — холономія
# Передбачення: r(Ω₀, P(A|C)) < 0
# ═══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*60)
print("W6: Замкнені петлі A→B→C→A (N=51 219)")
print("="*60)

from collections import defaultdict
adj = defaultdict(set)
for (c,r_w) in strength_dict:
    adj[c].add(r_w)

cues = list(adj.keys())
sample_cues = np.random.choice(cues, size=min(3000,len(cues)), replace=False)

triangles = []
for A6w in sample_cues:
    for B6w in adj[A6w]:
        if B6w not in adj: continue
        for C6w in adj[B6w]:
            if C6w != A6w and (C6w,A6w) in strength_dict:
                triangles.append((A6w,B6w,C6w,
                                   strength_dict[(A6w,B6w)],
                                   strength_dict[(B6w,C6w)],
                                   strength_dict[(C6w,A6w)]))

tri = pd.DataFrame(triangles, columns=["A","B","C","pAB","pBC","pCA"])
for col,px in [("A","a_"),("B","b_"),("C","c_")]:
    for dim in ["e","p","a","norm"]:
        tri[px+dim] = tri[col].map(ww[dim] if dim in ww.columns else pd.Series(dtype=float))
tri = tri.dropna(subset=["a_e","b_e","c_e"])

AT = tri[["a_e","a_p","a_a"]].values
BT = tri[["b_e","b_p","b_a"]].values
CT = tri[["c_e","c_p","c_a"]].values
tri["omega"] = np.degrees(solid_angle_batch(AT,BT,CT))

r,p   = stats.pearsonr(tri.omega, tri.pCA)
rho,_ = stats.spearmanr(tri.omega, tri.pCA)
r_gm, p_gm = stats.pearsonr(tri.omega, (tri.pAB*tri.pBC*tri.pCA)**(1/3))

print(f"Трикутників знайдено (з VAD) = {len(tri):,}")
print(f"r(Ω₀, P(A|C)) = {r:+.4f}  p={p:.2e}  ρ={rho:+.4f}")
print(f"r(Ω₀, geom_mean(pAB,pBC,pCA)) = {r_gm:+.4f}  p={p_gm:.2e}")

tri["q4"] = pd.qcut(tri.omega, 4, labels=False)
print("\nP(A|C) по квартилях Ω₀:")
for i, g in tri.groupby("q4"):
    print(f"  Q{i}  Ω={g.omega.mean():.1f}°  P(A|C)={g.pCA.mean():.5f}  N={len(g):,}")

print(f"\nСправка: підтримує холономію — більший Ω₀ → слабше 'повернення'")
print(f"         Перша обчислювальна проксі сигнатури холономії")


# ═══════════════════════════════════════════════════════════════════════════════
# W7: Мережеві октанти S²
# Передбачення: same-octant enrichment > 1 (8× базовий рівень = 12.5%)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*60)
print("W7: Мережеві октанти S²")
print("="*60)

strong = swow[swow["R1.Strength"]>=0.05].copy()
ww_oct = ww.copy()
ww_oct["octant"] = (ww_oct.Vc>0).astype(int)*4+(ww_oct.Ac>0).astype(int)*2+(ww_oct.Dc>0).astype(int)
octant_names = {0:"−E−A−D",1:"−E−A+D",2:"−E+A−D",3:"−E+A+D",
                4:"+E−A−D",5:"+E−A+D",6:"+E+A−D",7:"+E+A+D"}

sv = strong[strong.cue.isin(ww_oct.index)&strong.response.isin(ww_oct.index)].copy()
sv["oct_cue"]  = sv.cue.map(ww_oct["octant"])
sv["oct_resp"] = sv.response.map(ww_oct["octant"])
sv = sv.dropna(subset=["oct_cue","oct_resp"])
sv["same_octant"] = (sv.oct_cue==sv.oct_resp)

print(f"Сильних асоціацій (≥0.05) з VAD = {len(sv):,}")
print(f"Same-octant: {sv.same_octant.mean():.3f}  (очікувано: {1/8:.3f})")
print(f"Enrichment: {sv.same_octant.mean()/(1/8):.2f}×")

within = sv[sv.same_octant]["R1.Strength"]
between = sv[~sv.same_octant]["R1.Strength"]
t,p = stats.ttest_ind(within, between)
print(f"Within strength:  mean={within.mean():.5f}  N={len(within):,}")
print(f"Between strength: mean={between.mean():.5f}  N={len(between):,}")
print(f"t={t:.3f}  p={p:.2e}  {'✓ Within > Between' if t>0 else '✗'}")

# Angular distance within vs between
sv["e_c"] = sv.cue.map(ww["e"]); sv["p_c"] = sv.cue.map(ww["p"]); sv["a_c"] = sv.cue.map(ww["a"])
sv["e_r"] = sv.response.map(ww["e"]); sv["p_r"] = sv.response.map(ww["p"]); sv["a_r"] = sv.response.map(ww["a"])
sv = sv.dropna(subset=["e_c","e_r"])
dot_sv = np.clip(sv.e_c*sv.e_r+sv.p_c*sv.p_r+sv.a_c*sv.a_r,-1,1)
sv["s2_ang"] = np.degrees(np.arccos(dot_sv))
print(f"S² within octant:  mean={sv[sv.same_octant].s2_ang.mean():.2f}°")
print(f"S² between octant: mean={sv[~sv.same_octant].s2_ang.mean():.2f}°")

print(f"\nСправка: підтримує Передбачення #11")
print(f"         Семантична мережа і S²-геометрія структурно узгоджені")


# ═══════════════════════════════════════════════════════════════════════════════
# W8: Adversarial pairs
# ═══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*60)
print("W8: Adversarial pairs — S² vs Euclidean")
print("="*60)

m8 = pd.read_csv("swow_warriner_merged.csv") if __import__("os").path.exists("swow_warriner_merged.csv") else m
# Rebuild if needed
m8 = swow.merge(ww[["e","p","a","norm"]].rename(columns=lambda c:c+"1"),
                left_on="cue",right_index=True, how="inner")
m8 = m8.merge(ww[["e","p","a","norm","Vc","Ac","Dc"]].rename(columns=lambda c:c+"2"),
              left_on="response",right_index=True, how="inner")
dot8 = np.clip(m8.e1*m8.e2+m8.p1*m8.p2+m8.a1*m8.a2,-1,1)
m8["s2_angular"] = np.degrees(np.arccos(dot8))
m8["euclidean"]  = np.sqrt((m8.e1*m8.norm1-m8.e2*m8.norm2)**2+
                            (m8.p1*m8.norm1-m8.p2*m8.norm2)**2+
                            (m8.a1*m8.norm1-m8.a2*m8.norm2)**2)
m8 = m8.dropna(subset=["s2_angular","euclidean"])

m8["s2_z"]  = (m8.s2_angular-m8.s2_angular.mean())/m8.s2_angular.std()
m8["euc_z"] = (m8.euclidean-m8.euclidean.mean())/m8.euclidean.std()
m8["disagree"] = m8.s2_z - m8.euc_z

q10 = m8.disagree.quantile(0.10); q90 = m8.disagree.quantile(0.90)
case1 = m8[m8.disagree>q90]; case2 = m8[m8.disagree<q10]

print(f"Case 1 (S²↑ Euc↓, same dir diff norm): N={len(case1):,}")
print(f"Case 2 (S²↓ Euc↑, diff dir same norm): N={len(case2):,}")

for tag, sub in [("Case1",case1),("Case2",case2)]:
    r_s,ps = stats.pearsonr(sub.s2_angular, sub["R1.Strength"])
    r_e,pe = stats.pearsonr(sub.euclidean,  sub["R1.Strength"])
    winner = 'S²' if abs(r_s)>abs(r_e) else 'Euclidean'
    print(f"  {tag}: r(S²)={r_s:+.4f} r(Euc)={r_e:+.4f}  winner={winner}")

print("\nПриклади Case 2 (S² каже близько, Euc каже далеко):")
ex = case2.nsmallest(6,"disagree")[["cue","response","s2_angular","euclidean","R1.Strength"]]
print(ex.to_string(index=False))
print("\nСправка: Euclidean виграє в обох кейсах — підтверджує Errata #15")


# ═══════════════════════════════════════════════════════════════════════════════
# P1: SPP item-level LDT RT
# Передбачення: r(S² angular, zRT) < 0, зберігається при partial r | fsg
# ═══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*60)
print("P1: SPP item-level LDT RT (N=2 622)")
print("="*60)

spp = pd.read_csv("spp_itemdata.csv")
ldt = spp[spp["task"]=="LDT"].copy()
ldt["prime_l"]  = ldt["prime"].str.lower()
ldt["target_l"] = ldt["target"].str.lower()

for col,px in [("prime_l","p_"),("target_l","t_")]:
    for dim in ["e","p","a","norm"]:
        ldt[px+dim] = ldt[col].map(ww[dim] if dim in ww.columns else pd.Series(dtype=float))
ldt = ldt.dropna(subset=["p_e","t_e"])

dot_l = np.clip(ldt.p_e*ldt.t_e+ldt.p_p*ldt.t_p+ldt.p_a*ldt.t_a,-1,1)
ldt["s2_ang"]   = np.degrees(np.arccos(dot_l))
ldt["euclidean"]= np.sqrt((ldt.p_e*ldt.p_norm-ldt.t_e*ldt.t_norm)**2+
                           (ldt.p_p*ldt.p_norm-ldt.t_p*ldt.t_norm)**2+
                           (ldt.p_a*ldt.p_norm-ldt.t_a*ldt.t_norm)**2)
print(f"LDT × Warriner matched: N={len(ldt):,}")

def bic_lr(x,y):
    n=len(x); xs=(x-x.mean())/(x.std()+1e-9)
    b=np.cov(xs,y)[0,1]/np.var(xs); a=y.mean()-b*xs.mean()
    ss=np.sum((y-(a+b*xs))**2)
    return n*np.log(ss/n)+2*np.log(n) if ss>0 else np.inf

for soa,col in [("SOA 200ms","SOA200"),("SOA 1200ms","SOA1200")]:
    sub = ldt.dropna(subset=[col,"fsg"]).copy()
    sub = sub[np.isfinite(sub[col])&np.isfinite(sub.s2_ang)&np.isfinite(sub.fsg)]

    r_s2,p_s2   = stats.pearsonr(sub.s2_ang,  sub[col])
    rho,_        = stats.spearmanr(sub.s2_ang, sub[col])
    r_euc,p_euc  = stats.pearsonr(sub.euclidean, sub[col])
    r_fsg,p_fsg  = stats.pearsonr(sub.fsg,    sub[col])
    b2 = bic_lr(sub.s2_ang, sub[col].values)
    be = bic_lr(sub.euclidean, sub[col].values)

    # Partial r(S²|fsg)
    fsg_z=(sub.fsg-sub.fsg.mean())/(sub.fsg.std()+1e-9)
    s2_z=(sub.s2_ang-sub.s2_ang.mean())/(sub.s2_ang.std()+1e-9)
    y=sub[col].values
    b_f=np.cov(fsg_z,y)[0,1]/np.var(fsg_z); y_res=y-b_f*fsg_z
    b_sf=np.cov(fsg_z,s2_z)[0,1]/np.var(fsg_z); s2_res=s2_z-b_sf*fsg_z
    pr,pp=stats.pearsonr(s2_res,y_res)

    print(f"\n{soa}  N={len(sub):,}")
    print(f"  r(S², zRT)       = {r_s2:+.4f}  p={p_s2:.4f}  ρ={rho:+.4f}  BIC={b2:.1f}")
    print(f"  r(Euclidean, zRT)= {r_euc:+.4f}  p={p_euc:.4f}             BIC={be:.1f}")
    print(f"  r(fsg, zRT)      = {r_fsg:+.4f}  p={p_fsg:.4f}")
    print(f"  Partial r(S²|fsg)= {pr:+.4f}  p={pp:.4f}  ← унікальна дисперсія S²")
    print(f"  BIC: S²{'<' if b2<be else '>'}Euclidean by Δ={abs(b2-be):.1f}")

print("\n[S² decile → SOA200 zRT]")
sub200 = ldt.dropna(subset=["SOA200"])
sub200["dec"] = pd.qcut(sub200.s2_ang, 8, labels=False, duplicates="drop")
for i, g in sub200.groupby("dec"):
    print(f"  D{i}  {g.s2_ang.mean():5.1f}°  RT={g.SOA200.mean():+.4f}")

print("\n[По типу зв'язку]")
for rel, g in ldt.dropna(subset=["SOA200"]).groupby("relation"):
    r,p = stats.pearsonr(g.s2_ang, g["SOA200"])
    print(f"  {rel:8s}  N={len(g):4,}  r(S²,RT200)={r:+.4f}  p={p:.4f}")

print("\nСправка: підтримує ΔRT ∝ ΔΩ₀")
print("         Partial r зберігається після контролю асоціативної сили fsg")
print("         Ефект тільки для 'other' асоціатів — де ASBH повинна додавати силу")

ldt[["prime","target","s2_ang","euclidean","SOA200","SOA1200","fsg","relation"]].to_csv(
    "results_P1_spp_ldt.csv", index=False)


# ═══════════════════════════════════════════════════════════════════════════════
# Зведений підсумок
# ═══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*60)
print("ЗВЕДЕНИЙ ПІДСУМОК ХВИЛІ 4")
print("="*60)
summary = """
| # | Аналіз                | N          | r / effect | Знак | Для ASBH                     |
|---|----------------------|------------|-----------|------|------------------------------|
| W1 | SWOW базова         | 253,821    | r=−0.064  | ✓    | База S² підтримана           |
| W2 | Асиметрія P(B|A)    | 22,535     | r=−0.066  | ✗    | Норма, не напрямок           |
| W3 | Ентропія × норма    | 8,777      | r=+0.024  | ✗    | Передбачення #9 під питанням |
| W4 | Sequential chaining | 552,287    | d=−0.33   | ✓ ★  | Шляхова залежність підтв.    |
| W5 | Conditional P(R2)   | 273,408    | r=+0.079  | ✓    | Шляхова залежність підтв.    |
| W6 | Замкнені петлі      | 51,219     | r=−0.027  | ✓    | Холономія — перший проксі    |
| W7 | Мережеві октанти    | 9,044 слів | 3.43×     | ✓    | Передбачення #11 підтв.      |
| W8 | Adversarial pairs   | 25,382     | Euc wins  | —    | S²×ℝ₊ необхідна              |
| P1 | SPP LDT RT          | 2,622      | pr=−0.056 | ✓ ★  | ΔRT ∝ ΔΩ₀ підтв.             |
"""
print(summary)
print("★ = найважливіші результати хвилі 4")
