"""
cti_sbi_toy.py  --  a DELIBERATELY SMALL toy illustrating the *idea* of
Bayesian inference for CTI (charge transfer inefficiency) trap-parameter
estimation and correction.

WHAT THIS IS NOT
----------------
This is NOT a CTI correction pipeline and makes no claim to be one. The real
problem -- ESA Euclid VIS radiation-damage monitoring and the ArCTIC code
(Massey 2010; Massey et al. 2014, MNRAS 439, 887; Skottfelt et al. 2024) -- is
a 2-D, multi-trap-species, volume- AND density-driven model, calibrated in orbit
with trap pumping and validated against the weak-lensing shape budget. That is
years of work by a motivated team and cannot be reproduced in an afternoon.

WHAT THIS IS
------------
A 1-D toy that reproduces the *statistical structure* the real problem shares
with other forward-model-and-subtract systematics (e.g. RFI removal):
  (1) a physical forward model of charge capture + delayed exponential release,
      with TWO trap species (two release times) -- so the trail is a SUM OF
      EXPONENTIALS, exactly the quantity Massey et al. (2014) flag as degenerate;
  (2) Bayesian recovery of the trap densities from a noisy readout;
  (3) that sum-of-exponentials DEGENERACY: at low signal the two species'
      densities trade off (only their sum is constrained);
  (4) how a brighter / more informative test charge BREAKS the degeneracy;
  (5) correction by inverting the forward model with the recovered parameters.
The point is to illustrate the inference idea honestly and modestly, not to
improve on anyone's code.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FULL_WELL = 1.0e5     # electrons; fixed, known
BETA      = 0.5       # volume-driven capture exponent; fixed, known
READ_NOISE = 4.0
# rho_i are EFFECTIVE capture strengths standing in for trap densities
# accumulated over many transfers, so the toy shows a visible few-percent loss.

# ----------------------------------------------------------------------
# 1. Two-species toy CTI forward model.
#    Each species i captures rho_i*(flux/w)**beta from each pixel and releases
#    it with its own exponential time constant tau_i (in pixels). Two species
#    => the trail is a sum of two exponentials.
# ----------------------------------------------------------------------
def cti_forward(signal, rho1, tau1, rho2, tau2):
    out = np.empty_like(signal, dtype=float)
    tr1 = tr2 = 0.0
    r1 = 1.0 - np.exp(-1.0 / tau1)
    r2 = 1.0 - np.exp(-1.0 / tau2)
    for i in range(signal.size):
        rel = tr1 * r1 + tr2 * r2
        tr1 -= tr1 * r1; tr2 -= tr2 * r2
        val = signal[i] + rel
        frac = (max(val, 0.0) / FULL_WELL) ** BETA
        c1 = min(rho1 * frac, val); val -= c1; tr1 += c1
        c2 = min(rho2 * frac, val); val -= c2; tr2 += c2
        out[i] = val
    return out

def cti_correct(image, rho1, tau1, rho2, tau2, niter=6):
    """Iterative readout-reversal correction (Bristow 2002 idea): model the
    trail of the current estimate, subtract the excess, repeat."""
    est = image.copy()
    for _ in range(niter):
        est = image - (cti_forward(est, rho1, tau1, rho2, tau2) - est)
    return est

# ----------------------------------------------------------------------
# 2. Noisy "warm-pixel / charge-injection" columns (test charges).
# ----------------------------------------------------------------------
def make_column(n=500, level=4000.0, n_spikes=25, sky=50.0, seed=0):
    r = np.random.default_rng(seed)
    s = np.full(n, float(sky))
    idx = np.sort(r.choice(np.arange(10, n - 20), size=n_spikes, replace=False))
    s[idx] = level
    return s, idx

TAU1, TAU2 = 2.0, 3.0            # release times: KNOWN (on-ground calibration)
RHO1_TRUE, RHO2_TRUE = 600.0, 600.0   # densities: the UNKNOWNS

def observe(level, seed, n_spikes=25):
    clean, idx = make_column(level=level, n_spikes=n_spikes, seed=seed)
    trailed = cti_forward(clean, RHO1_TRUE, TAU1, RHO2_TRUE, TAU2)
    noisy = trailed + np.random.default_rng(seed + 99).normal(0, READ_NOISE, trailed.size)
    return clean, trailed, noisy

cleanA, trailedA, dataA = observe(level=2500.0,  seed=1)   # faint test charge
cleanB, trailedB, dataB = observe(level=60000.0, seed=2)   # bright test charge

# ----------------------------------------------------------------------
# 3. Bayesian recovery on a (rho1, rho2) grid (tau1, tau2 known).
#    Flat priors in the box; Gaussian likelihood vs the known clean input.
# ----------------------------------------------------------------------
r1g = np.linspace(100.0, 1200.0, 120)
r2g = np.linspace(100.0, 1200.0, 120)
SIG = READ_NOISE

def log_post(data, clean):
    L = np.empty((r2g.size, r1g.size))
    for j, rb in enumerate(r2g):
        for i, ra in enumerate(r1g):
            model = cti_forward(clean, ra, TAU1, rb, TAU2)
            L[j, i] = -0.5 * np.sum((data - model) ** 2) / SIG ** 2
    return L - L.max()

postA = np.exp(log_post(dataA, cleanA)); postA /= postA.sum()
logB  = log_post(dataB, cleanB)
postJ = np.exp(logB + np.log(postA + 1e-300)); postJ /= postJ.sum()   # faint x bright

def summarise(post, name):
    p1 = post.sum(axis=0); p2 = post.sum(axis=1)
    m1 = (r1g * p1).sum(); m2 = (r2g * p2).sum()
    s1 = np.sqrt((p1 * (r1g - m1) ** 2).sum()); s2 = np.sqrt((p2 * (r2g - m2) ** 2).sum())
    print(f"{name:24s} rho1 = {m1:6.0f} +/- {s1:5.0f}   rho2 = {m2:6.0f} +/- {s2:5.0f}"
          f"   (truth {RHO1_TRUE:.0f}, {RHO2_TRUE:.0f})")
    return m1, m2

print("Recovered trap densities (two species, sum-of-exponentials):")
m1A, m2A = summarise(postA, "faint charge only")
m1J, m2J = summarise(postJ, "faint + bright (joint)")

# ----------------------------------------------------------------------
# 4. Correction with the joint-posterior-mean densities.
# ----------------------------------------------------------------------
corr = cti_correct(dataB, m1J, TAU1, m2J, TAU2, niter=8)
spk = np.where(cleanB > 1e3)[0]
fe = lambda a: np.mean(np.abs(a[spk] - cleanB[spk]))
print(f"\nBright-spike flux error vs truth:")
print(f"  uncorrected loss  : {np.mean(cleanB[spk]-trailedB[spk]):7.1f} e- per spike")
print(f"  after correction  : {fe(corr):7.1f} e-   "
      f"({100*(1-fe(corr)/np.mean(cleanB[spk]-trailedB[spk])):.1f}% removed)")

# ----------------------------------------------------------------------
# 5. Figures (large labels).
# ----------------------------------------------------------------------
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15})
fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))

# pick an isolated spike (room for its trail before the next spike)
gaps = np.diff(spk); iso = spk[np.argmax(gaps)]
sl = slice(iso - 2, iso + 16); xpix = np.arange(sl.start, sl.stop)
ax[0].plot(xpix, cleanB[sl], "o-", color="#444", label="true charge", lw=2)
ax[0].plot(xpix, dataB[sl],  "s-", color="#C53932", label="after CTI (trailed)", lw=2)
ax[0].plot(xpix, corr[sl],   "^--", color="#11395c", label="after correction", lw=2)
ax[0].set_ylim(0, 1600)   # clip the 60000 e- spike so the faint TRAIL is visible
ax[0].annotate("charge trailed\ninto later pixels", xy=(iso + 3, 600),
               xytext=(iso + 5.5, 1250), fontsize=12,
               arrowprops=dict(arrowstyle="->", color="#C53932"))
ax[0].set_title("(a) CTI trails charge into following\npixels; correction restores it")
ax[0].set_xlabel("pixel (readout direction)"); ax[0].set_ylabel("electrons (spike clipped)")
ax[0].legend(fontsize=12, frameon=False, loc="upper left")

for a, post, ttl in [(ax[1], postA, "(b) Faint test charge:\nspecies DEGENERATE (only sum known)"),
                     (ax[2], postJ, "(c) Add bright test charge:\ndegeneracy broken")]:
    a.contourf(r1g, r2g, post, levels=12, cmap="Blues")
    a.plot(RHO1_TRUE, RHO2_TRUE, "*", color="#E8A33D", ms=22, mec="k", label="truth")
    a.plot([100, 1200], [1100, 100], ":", color="#888", lw=1.5, label=r"$\rho_1+\rho_2$ const")
    a.set_xlim(100, 1200); a.set_ylim(100, 1200)
    a.set_title(ttl)
    a.set_xlabel(r"density species 1  $\rho_1$"); a.set_ylabel(r"density species 2  $\rho_2$")
    a.legend(fontsize=11, frameon=False, loc="upper right")

fig.tight_layout()
fig.savefig("cti_sbi_toy.png", dpi=130)
print("\nsaved cti_sbi_toy.png")
