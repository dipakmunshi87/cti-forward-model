"""Lectures 5 and 6: figures. Reads the trained-network results saved by train.py; trains only the tiny one-dimensional example itself."""
import glob as _glob, os, pathlib, json
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np, matplotlib.pyplot as plt, shutil
from matplotlib.patches import Circle
"""
cti_arctic_study.py
===================
Trap-parameter inference for CTI correction, with ArCTIC itself as the forward model.

Requires arcticpy (https://github.com/jkeger/arctic; built here from commit 6f51535, version 2.7), numpy, scipy, matplotlib.
Run:  python cti_arctic_study.py        (about 5 minutes on two CPU cores; writes figures and numbers.json to the current folder)

What it does
------------
The detector is ArCTIC's own preset for HST/ACS (CTI_model_for_HST_ACS) 2000 days after launch: three trap species with
release times 0.74, 7.7 and 37 pixels, well-fill power 0.478. The unknowns are the three trap densities.
  1. The effect of that CTI on a faint galaxy, and the standard correction (arcticpy.remove_cti).
  2. How accurately each species' density must be known for the shear.
  3. Calibration from warm-pixel trails by three methods:
       (a) a direct least-squares fit with ArCTIC in the loop (the conventional approach);
       (b) a neural network trained on ArCTIC simulations, returning estimates and error bars in one pass;
       (c) the network used as a proposal, its draws re-weighted by the ArCTIC likelihood (importance sampling).
  4. The residual shear error from each method over many calibration data sets.
  5. A stress test: the real detector has a different well-fill power from the one assumed.
Simplifications: parallel CTI only; release times and well-fill power held fixed in the fits; warm pixels of five fixed
brightnesses; Gaussian noise on averaged trails; no trap pumping, no charge injection, no serial register;
watermark pruning switched off (see PRUNE below).
"""
import json, time, shutil
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter
import arcticpy as ac

OUT = "."
RNG_SEED = 3
BLUE, RED, GREY, ORANGE, GREEN, PURPLE = "#1f5fa8", "#d62728", "#555555", "#e08a00", "#2a8f5b", "#6a3fb0"

# ----------------------------------------------------------------------------------------------------------------------
# The detector: ArCTIC's HST/ACS preset
# ----------------------------------------------------------------------------------------------------------------------
JD = 2452334.5 + 2000.0
ROE, CCD0, TRAPS0, *_ = ac.CTI_model_for_HST_ACS(JD)
RHO0 = np.array([t.density for t in TRAPS0])               # true trap densities (traps per pixel) of the three species
TAU = np.array([t.release_timescale for t in TRAPS0])       # release times in pixels (held fixed)
BETA0, FULL_WELL = 0.478, 84700.0
OFFSET, EXPRESS = 1500, 5                                  # transfers to the register; ArCTIC express level
PRUNE = 0                                                  # watermark pruning off: with the default (20) the corrected ellipticity was
                                                           # not a smooth function of trap density in this set-up, and the iteration
                                                           # stopped converging after ten passes
SKY, READ_NOISE = 30.0, 4.0
NAMES = ["Fast (0.74 px)", "Medium (7.7 px)", "Slow (37 px)"]

def detector(rho, beta=BETA0):
    traps = [ac.TrapInstantCapture(density=float(r), release_timescale=float(t)) for r, t in zip(rho, TAU)]
    return traps, ac.CCD(full_well_depth=FULL_WELL, well_notch_depth=0.0, well_fill_power=beta)

def add(image, rho, beta=BETA0, offset=OFFSET):
    traps, ccd = detector(rho, beta)
    return ac.add_cti(image, parallel_roe=ROE, parallel_ccd=ccd, parallel_traps=traps, parallel_express=EXPRESS,
                      parallel_window_offset=offset, parallel_prune_frequency=PRUNE, verbosity=0)

def remove(image, rho, beta=BETA0, offset=OFFSET, n_iter=10):
    traps, ccd = detector(rho, beta)
    return ac.remove_cti(image, n_iter, parallel_roe=ROE, parallel_ccd=ccd, parallel_traps=traps, parallel_express=EXPRESS,
                         parallel_window_offset=offset, parallel_prune_frequency=PRUNE, verbosity=0)

# ----------------------------------------------------------------------------------------------------------------------
# A galaxy, and its ellipticity
# ----------------------------------------------------------------------------------------------------------------------
NS, PAD = 32, 40
yy, xx = np.mgrid[:NS, :NS] - (NS - 1) / 2
WEIGHT = np.exp(-0.5 * (xx**2 + yy**2) / 3.0**2)

def galaxy(flux, sigma=1.8):
    g = np.exp(-0.5 * (xx**2 + yy**2) / sigma**2)
    return SKY + flux * g / g.sum()

def padded(stamp):
    """Sky rows ahead of the stamp, so that the traps meet the galaxy in equilibrium with the sky."""
    return np.concatenate([np.full((PAD, NS), SKY), stamp], axis=0)

def e1(stamp):
    """Ellipticity along the readout direction from weighted second moments (negative = stretched along readout)."""
    f = (stamp - SKY) * WEIGHT
    qxx, qyy = (f * xx**2).sum(), (f * yy**2).sum()
    return (qxx - qyy) / (qxx + qyy)

FAINT, BRIGHT = galaxy(2000.0), galaxy(20000.0)
def trailed(stamp, rho=RHO0, beta=BETA0, offset=OFFSET):
    return add(padded(stamp), rho, beta, offset - PAD)
def corrected(trailed_padded, rho, beta=BETA0, offset=OFFSET, n_iter=10):
    return remove(trailed_padded, rho, beta, offset - PAD, n_iter)[PAD:]

NUM = dict(arcticpy_commit="6f51535 (2026-11-10), version 2.7", model="CTI_model_for_HST_ACS, launch + 2000 days", rho_true=RHO0.tolist(),
           tau=TAU.tolist(), beta=BETA0, offset=OFFSET, express=EXPRESS)

# ---- 1. the effect, and the standard correction -------------------------------------------------------------------
T_FAINT = trailed(FAINT)
DE0 = e1(T_FAINT[PAD:]) - e1(FAINT)
offsets = np.arange(100, 2101, 250)
de_faint = np.array([e1(trailed(FAINT, offset=o)[PAD:]) - e1(FAINT) for o in offsets])
de_bright = np.array([e1(trailed(BRIGHT, offset=o)[PAD:]) - e1(BRIGHT) for o in offsets])
convergence = np.array([abs((e1(corrected(T_FAINT, RHO0, n_iter=k)) - e1(FAINT)) / DE0) for k in range(1, 16)])

def residual(rho, data=None, beta=BETA0):
    """Remaining ellipticity error, as a fraction of the uncorrected one, when the image is corrected with densities rho."""
    data = T_FAINT if data is None else data
    return (e1(corrected(data, rho, beta)) - e1(FAINT)) / DE0

# ---- 2. how well must each species be known? -----------------------------------------------------------------------
frac = np.linspace(-0.2, 0.2, 9)
sens = np.array([[residual(RHO0 * (1 + f * (np.arange(3) == i))) for f in frac] for i in range(3)])
slopes = np.array([np.polyfit(frac, s_, 1)[0] for s_ in sens])
slope_total = float(np.polyfit(frac, [residual(RHO0 * (1 + f)) for f in frac], 1)[0])
NUM["effect"] = dict(de_faint=float(DE0), de_bright=float(e1(trailed(BRIGHT)[PAD:]) - e1(BRIGHT)),
                     residual_after_iterations={int(k): float(c) for k, c in zip(range(1, 16), convergence)})
NUM["sensitivity"] = dict(residual_per_unit_fractional_error=slopes.tolist(), all_species_together=slope_total,
                          accuracy_needed_for_99pc=(0.01 / np.abs(slopes)).tolist())
print("effect:", NUM["effect"]["de_faint"], NUM["effect"]["de_bright"], "| sensitivity slopes:", slopes.round(3), slope_total)

# ---- 3. calibration data: warm-pixel trails ---------------------------------------------------------------------------
LEVELS = np.array([100.0, 300.0, 1000.0, 3000.0, 10000.0])   # warm-pixel brightness above sky (electrons)
NROW, ROW0, NTRAIL, NWARM = 60, 6, 40, 200                    # each trail is the average over NWARM warm pixels

def calib(rho, beta=BETA0):
    """Noise-free calibration data: for each brightness, the warm pixel and the 40 pixels behind it. Shape (5, 41)."""
    image = np.full((NROW, len(LEVELS)), SKY)
    image[ROW0, :] += LEVELS
    return add(image, rho, beta)[ROW0:ROW0 + 1 + NTRAIL, :].T

def sigma_of(x):
    return np.sqrt(np.clip(x, 1.0, None) + READ_NOISE**2) / np.sqrt(NWARM)

def observe(rho, rng, beta=BETA0):
    clean = calib(rho, beta)
    return clean + sigma_of(clean) * rng.standard_normal(clean.shape)

def loglike(theta, obs, sd):
    return -0.5 * np.sum(((obs - calib(np.exp(theta))) / sd) ** 2)

LOG0 = np.log(RHO0)
LO, HI = LOG0 - 1.0, LOG0 + 1.0                              # prior: each density within a factor e of nominal, flat in the log

def features(obs):
    f = np.array(obs, float)                                 # shape (..., 5, 41)
    f[..., 0] = (SKY + LEVELS - f[..., 0]) / np.sqrt(LEVELS)          # charge lost from the warm pixel
    f[..., 1:] = (f[..., 1:] - SKY) / np.sqrt(LEVELS)[:, None]         # the trail
    return f.reshape(f.shape[:-2] + (-1,))

rng = np.random.default_rng(RNG_SEED)
NTRAIN, NTEST = 60000, 1000
t0 = time.time()
TH = rng.uniform(LO, HI, (NTRAIN + NTEST, 3))
OBS = np.array([observe(np.exp(th), rng) for th in TH])
t_simulate = time.time() - t0
print("simulated %d calibration data sets with ArCTIC in %.0f s" % (len(TH), t_simulate))

# ---- 3b. the network (plain numpy: two hidden layers, Gaussian negative log-likelihood) ------------------------------
X = features(OBS); x_mean, x_std = X[:NTRAIN].mean(0), X[:NTRAIN].std(0) + 1e-9
X = (X - x_mean) / x_std
y_mean, y_std = TH[:NTRAIN].mean(0), TH[:NTRAIN].std(0)
Y = (TH - y_mean) / y_std
Xtr, Ytr, Xte, Yte, THte, OBSte = X[:NTRAIN], Y[:NTRAIN], X[NTRAIN:], Y[NTRAIN:], TH[NTRAIN:], OBS[NTRAIN:]
H, ND = 128, 3
r0 = np.random.default_rng(0)
P = [r0.standard_normal((X.shape[1], H)) * np.sqrt(2 / X.shape[1]), np.zeros(H), r0.standard_normal((H, H)) * np.sqrt(2 / H), np.zeros(H),
     r0.standard_normal((H, 2 * ND)) * np.sqrt(1 / H), np.zeros(2 * ND)]

def net(x, keep=False):
    h1 = np.maximum(x @ P[0] + P[1], 0)
    h2 = np.maximum(h1 @ P[2] + P[3], 0)
    o = h2 @ P[4] + P[5]
    o[:, ND:] = np.clip(o[:, ND:], -7, 3)
    return (o, h1, h2) if keep else o

def predict(obs):
    """Network estimate and error bar for log densities, for one or more calibration data sets."""
    o = net((features(np.atleast_3d(obs).reshape(-1, len(LEVELS), NTRAIL + 1)) - x_mean) / x_std)
    return o[:, :ND] * y_std + y_mean, np.exp(o[:, ND:]) * y_std

EPOCHS, BATCH, LR = 100, 256, 2e-3
m_ = [np.zeros_like(p) for p in P]; v_ = [np.zeros_like(p) for p in P]
n_steps, step = EPOCHS * (NTRAIN // BATCH), 0
t0 = time.time()
for epoch in range(EPOCHS):
    perm = r0.permutation(NTRAIN)
    for b in range(NTRAIN // BATCH):
        idx = perm[b * BATCH:(b + 1) * BATCH]
        x, y = Xtr[idx], Ytr[idx]
        o, h1, h2 = net(x, keep=True)
        inv_var = np.exp(-2 * o[:, ND:]); d = y - o[:, :ND]
        g = np.concatenate([-d * inv_var, 1 - d * d * inv_var], 1) / BATCH
        g[:, ND:] *= (o[:, ND:] > -7) & (o[:, ND:] < 3)
        gW3 = h2.T @ g; gb3 = g.sum(0); g2 = (g @ P[4].T) * (h2 > 0); gW2 = h1.T @ g2; gb2 = g2.sum(0)
        g1 = (g2 @ P[2].T) * (h1 > 0); gW1 = x.T @ g1; gb1 = g1.sum(0)
        step += 1; lr = LR * 0.5 * (1 + np.cos(np.pi * step / n_steps))
        for p, grad, m, v in zip(P, [gW1, gb1, gW2, gb2, gW3, gb3], m_, v_):
            m *= 0.9; m += 0.1 * grad; v *= 0.999; v += 0.001 * grad * grad
            p -= lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
t_train = time.time() - t0
mu_te, sd_te = predict(OBSte)
pull = (mu_te - THte) / sd_te
t0 = time.time(); predict(OBSte[0]); t_net = time.time() - t0
NUM["network"] = dict(n_train=NTRAIN, parameters=int(sum(p.size for p in P)), simulate_seconds=t_simulate, train_seconds=t_train,
                      rms_fractional_error=np.sqrt(np.mean((mu_te - THte) ** 2, 0)).tolist(),
                      truth_within_1_sigma=np.mean(np.abs(pull) < 1, 0).tolist(), truth_within_2_sigma=np.mean(np.abs(pull) < 2, 0).tolist(),
                      median_error_bar=np.median(sd_te, 0).tolist())
print("network:", {k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in NUM["network"].items()})

# ---- 3c. the direct fit, and the hybrid ---------------------------------------------------------------------------------
def direct_fit(obs, start=None):
    """Least squares with ArCTIC in the loop. Returns log densities, their covariance (from the Jacobian) and chi-squared."""
    sd = sigma_of(obs)
    fun = lambda th: ((obs - calib(np.exp(th))) / sd).ravel()
    fit = least_squares(fun, LOG0 if start is None else start, bounds=(LO - 1, HI + 1), x_scale=0.05, diff_step=1e-3)
    cov = np.linalg.inv(fit.jac.T @ fit.jac)
    return fit.x, cov, float(2 * fit.cost), fit.nfev

def hybrid(obs, n_draws=2000, widen=3.0, rng=rng):
    """Network posterior as a proposal; draws re-weighted by the ArCTIC likelihood. Returns mean, covariance, effective sample size, chi-squared."""
    mu, sd = predict(obs); mu, sd = mu[0], sd[0]
    sig = sigma_of(obs)
    draws = mu + widen * sd * rng.standard_normal((n_draws, 3))
    logq = -0.5 * np.sum(((draws - mu) / (widen * sd)) ** 2, 1)
    ll = np.array([loglike(th, obs, sig) for th in draws])
    lw = ll - logq
    w = np.exp(lw - lw.max()); w /= w.sum()
    mean = w @ draws
    cov = (w[:, None] * (draws - mean)).T @ (draws - mean)
    return mean, cov, float(1 / np.sum(w**2)), float(-2 * ll.max()), draws, w

# one showcase data set from the true detector
rng1 = np.random.default_rng(10)
obs1 = observe(RHO0, rng1)
t0 = time.time(); fit1, cov1, chi1, nfev1 = direct_fit(obs1); t_direct = time.time() - t0
mu1, sd1 = predict(obs1); mu1, sd1 = mu1[0], sd1[0]
t0 = time.time(); hyb1, hcov1, ess1, _, _, _ = hybrid(obs1, rng=rng1); t_hybrid = time.time() - t0 + t_net
# reference posterior for the showcase: importance sampling from a widened Gaussian around the direct fit, many draws
Lc = np.linalg.cholesky(cov1 * 2.0**2)
ref_draws = fit1 + rng1.standard_normal((20000, 3)) @ Lc.T
sig1 = sigma_of(obs1)
ref_ll = np.array([loglike(th, obs1, sig1) for th in ref_draws])
ref_lq = -0.5 * np.sum(np.linalg.solve(Lc, (ref_draws - fit1).T) ** 2, 0)
ref_w = np.exp(ref_ll - ref_lq - (ref_ll - ref_lq).max()); ref_w /= ref_w.sum()
ref_mean = ref_w @ ref_draws
ref_sd = np.sqrt(ref_w @ (ref_draws - ref_mean) ** 2)
ref_samples = ref_draws[rng1.choice(len(ref_draws), 6000, p=ref_w)]
ref_corr = np.corrcoef(ref_samples.T)
NUM["showcase"] = dict(direct=dict(estimate=np.exp(fit1).tolist(), frac_sd=np.sqrt(np.diag(cov1)).tolist(), chi2=chi1, dof=obs1.size - 3, model_calls=int(nfev1) * 4, seconds=t_direct),
                       network=dict(estimate=np.exp(mu1).tolist(), frac_sd=sd1.tolist(), seconds=t_net),
                       hybrid=dict(estimate=np.exp(hyb1).tolist(), frac_sd=np.sqrt(np.diag(hcov1)).tolist(), effective_samples=ess1, seconds=t_hybrid),
                       reference=dict(estimate=np.exp(ref_mean).tolist(), frac_sd=ref_sd.tolist(), effective_samples=float(1 / np.sum(ref_w**2)), correlations=[float(ref_corr[0, 1]), float(ref_corr[1, 2]), float(ref_corr[0, 2])]))
print("showcase:", json.dumps(NUM["showcase"])[:1500])

# ---- 4. residual shear over many calibration data sets ----------------------------------------------------------------------
NENS = 100
rng2 = np.random.default_rng(21)
ens = dict(direct=[], network=[], hybrid=[]); ess_all = []; predicted = []; chi_ok = []; z_direct = []; z_net = []
for _ in range(NENS):
    ob = observe(RHO0, rng2)
    th_d, cov_d, chi_d, _ = direct_fit(ob)
    th_n, sd_n = predict(ob); th_n, sd_n = th_n[0], sd_n[0]
    th_h, cov_h, ess_h, _, _, _ = hybrid(ob, rng=rng2)
    z_direct.append((th_d - LOG0) / np.sqrt(np.diag(cov_d))); z_net.append((th_n - LOG0) / sd_n)
    ens["direct"].append(residual(np.exp(th_d))); ens["network"].append(residual(np.exp(th_n))); ens["hybrid"].append(residual(np.exp(th_h)))
    ess_all.append(ess_h); chi_ok.append(chi_d / (ob.size - 3)); predicted.append(float(np.sqrt(slopes @ cov_h @ slopes)))
ens = {k: np.array(v) for k, v in ens.items()}
z_direct, z_net = np.array(z_direct), np.array(z_net)
NUM["ensemble"] = dict(n=NENS, direct_fit_truth_within_1_sigma=np.mean(np.abs(z_direct) < 1, 0).tolist(), direct_fit_truth_within_2_sigma=np.mean(np.abs(z_direct) < 2, 0).tolist(), network_truth_within_1_sigma=np.mean(np.abs(z_net) < 1, 0).tolist(), network_truth_within_2_sigma=np.mean(np.abs(z_net) < 2, 0).tolist(), median_effective_samples=float(np.median(ess_all)), predicted_sd_from_posterior=float(np.mean(predicted)),
                       **{k: dict(rms_residual=float(np.sqrt(np.mean(v**2))), mean=float(v.mean()), frac_within_1pc=float(np.mean(np.abs(v) < 0.01))) for k, v in ens.items()})
print("ensemble:", json.dumps(NUM["ensemble"]))

# ---- 5. stress test: the real detector differs from the assumed one ----------------------------------------------------------
BETA_REAL = 0.45                                             # real well-fill power; every analysis still assumes 0.478
NMIS = 60
T_REAL = trailed(FAINT, beta=BETA_REAL)
DE_REAL = e1(T_REAL[PAD:]) - e1(FAINT)
mis = dict(direct=[], network=[], hybrid=[]); chi_mis = []; ess_mis = []
for _ in range(NMIS):
    ob = observe(RHO0, rng2, beta=BETA_REAL)
    th_d, _, chi_d, _ = direct_fit(ob)
    th_n = predict(ob)[0][0]
    th_h, _, ess_h, _, _, _ = hybrid(ob, rng=rng2)
    for key, th in (("direct", th_d), ("network", th_n), ("hybrid", th_h)):
        mis[key].append((e1(corrected(T_REAL, np.exp(th))) - e1(FAINT)) / DE_REAL)
    chi_mis.append(chi_d / (ob.size - 3)); ess_mis.append(ess_h)
mis = {k: np.array(v) for k, v in mis.items()}
NUM["stress_test"] = dict(beta_real=BETA_REAL, beta_assumed=BETA0, n=NMIS, chi2_per_dof_correct_model=[float(np.median(chi_ok)), float(np.max(chi_ok))],
                          chi2_per_dof_wrong_model=[float(np.median(chi_mis)), float(np.min(chi_mis))], median_effective_samples=float(np.median(ess_mis)),
                          **{k: dict(mean_residual=float(v.mean()), sd=float(v.std()), frac_within_1pc=float(np.mean(np.abs(v) < 0.01))) for k, v in mis.items()})
print("stress test:", json.dumps(NUM["stress_test"]))
NUM["timing_seconds"] = dict(network=t_net, direct_fit=t_direct, hybrid=t_hybrid, training_once=t_train, simulations_once=t_simulate)
json.dump(NUM, open(OUT + "/numbers.json", "w"), indent=1)

# ======================================================================================================================
# Figures
# ======================================================================================================================
apply_figure_style(); plt.rcParams.update({"axes.titleweight": "bold"})
def finish(fig, name, width=6.3):
    fig.savefig(name)
    found = {a: b for a, b in render_check(fig, final_width_in=width, min_pt=7).items() if b}
    plt.close(fig); print("layout check", name, found or "nothing found")

# Methods: fig1_effect.png
# 1. Forward model: ArCTIC (arcticpy.add_cti) with its preset for HST/ACS 2000 days after launch (three trap species), parallel transfers only, express level 5.
# 2. Panel a: noise-free trails behind warm pixels of five brightnesses after 1500 transfers. Panel b: change in the image of a round galaxy of 2000 electrons after 1500 transfers (readout towards the bottom). Panel c: change in the ellipticity of a faint (2000 electrons) and a bright (20000) galaxy against the number of transfers. Panel d: remaining ellipticity error, as a fraction of the uncorrected one, after each iteration of arcticpy.remove_cti with the true trap parameters.
fig, ax = plt.subplots(1, 4, figsize=(6.3, 2.2), gridspec_kw=dict(wspace=0.62, left=0.075, right=0.99, top=0.84, bottom=0.22, width_ratios=[1.1, 0.8, 1.05, 1.05]))
a = ax[0]; clean0 = calib(RHO0); cmap_ = plt.get_cmap("viridis")
for i, L in enumerate(LEVELS): a.semilogy(np.arange(NTRAIL + 1), np.clip(clean0[i] - SKY, 0.05, None), color=cmap_(i / 4.6), lw=1.2, label="%d" % L)
a.set_xlabel("Pixels behind warm pixel"); a.set_ylabel("Electrons above sky"); a.set_title("Trails"); a.set_ylim(0.3, 3e4); a.set_yticks([1, 100, 10000]); a.set_yticklabels(["1", "100", "10k"]); a.minorticks_off()
a.legend(loc="upper right", fontsize=7, handlelength=0.8, borderaxespad=0.0, labelspacing=0.1, ncol=2, columnspacing=0.6); panel_letter(a, "a", dx=-0.3)
a = ax[1]; a.imshow(T_FAINT[PAD:] - FAINT, origin="lower", cmap="RdBu_r", vmin=-8, vmax=8, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title("Change", loc="left", x=0.16)
for s_ in a.spines.values(): s_.set_visible(True)
panel_letter(a, "b", dx=-0.02, dy=1.03)
a = ax[2]; a.plot(offsets, de_faint, "o-", color=RED, ms=2.5, lw=1.3, label="Faint"); a.plot(offsets, de_bright, "s-", color=BLUE, ms=2.5, lw=1.3, label="Bright"); a.axhline(0, color="0.6", lw=0.5)
a.set_xlabel("Transfers to register"); a.set_ylabel("Change in ellipticity", labelpad=1); a.set_title("Spurious shear"); a.set_xticks([0, 1000, 2000]); a.legend(loc="lower left", fontsize=7, handlelength=1.2, borderaxespad=0.2); panel_letter(a, "c", dx=-0.42)
a = ax[3]; a.semilogy(range(1, 16), np.maximum(convergence, 1e-10), "o-", color=BLUE, ms=3, lw=1.3); a.set_xlabel("Correction iterations"); a.set_ylabel("Remaining error", labelpad=1); a.set_title("Correction"); a.set_xticks([1, 5, 10, 15]); a.set_yticks([1, 1e-3, 1e-6, 1e-9]); a.minorticks_off(); panel_letter(a, "d", dx=-0.42)
finish(fig, "fig1_effect.png")

# Methods: fig2_sensitivity.png
# 1. The trailed galaxy is corrected with arcticpy.remove_cti (10 iterations) using trap densities that are wrong by a given fraction for one species at a time; the remaining ellipticity error is shown as a fraction of the uncorrected one. The band marks a correction good to 99%.
fig, a = plt.subplots(figsize=(5.2, 2.7), gridspec_kw=dict(left=0.14, right=0.7, top=0.9, bottom=0.18))
a.axhspan(-0.01, 0.01, color="0.88", lw=0)
for i, c_ in enumerate((BLUE, ORANGE, RED)): a.plot(100 * frac, sens[i], color=c_, lw=1.6, label=NAMES[i])
a.axhline(0, color="0.5", lw=0.5); a.set_xlabel("Error in that species' trap density (%)"); a.set_ylabel("Remaining ellipticity error (fraction)"); a.set_title("Which traps matter for the shear")
a.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.5, handlelength=1.4, title="Trap species", title_fontsize=7.5)
finish(fig, "fig2_sensitivity.png", width=5.2)

# Methods: fig3_network.png
# 1. Calibration data: trails behind warm pixels of five brightnesses (100 to 10000 electrons) after 1500 transfers, each the average of 200 warm pixels, with Poisson and read noise. A network (two hidden layers of 128 units) is trained on 60,000 such data sets simulated with ArCTIC, the three trap densities drawn from a prior flat in their logarithms within a factor e of nominal.
# 2. Panels a to c: the network's estimate against the truth for 1,000 fresh data sets. Panel d: the network's errors divided by its error bars, for the three densities, against a unit Gaussian.
fig, ax = plt.subplots(1, 4, figsize=(6.3, 2.2), gridspec_kw=dict(wspace=0.55, left=0.075, right=0.99, top=0.84, bottom=0.22))
for i in range(3):
    a = ax[i]; a.plot(np.exp(THte[:, i]), np.exp(mu_te[:, i]), ".", color=BLUE, ms=1.6, alpha=0.5); lim = [np.exp(LO[i]), np.exp(HI[i])]; a.plot(lim, lim, color="k", lw=0.7, ls="--"); a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("True density"); a.set_ylabel("Network estimate", labelpad=1); a.set_title(["Fast traps", "Medium traps", "Slow traps"][i]); a.minorticks_off()
    tk = [round(float(RHO0[i] * f_), 2) for f_ in (0.4, 1.0, 2.5)]; a.set_xticks(tk); a.set_xticklabels([str(t_) for t_ in tk]); a.set_yticks(tk); a.set_yticklabels([str(t_) for t_ in tk]); panel_letter(a, "abc"[i], dx=-0.4)
a = ax[3]; bins = np.linspace(-4, 4, 33)
for i, c_ in enumerate((BLUE, ORANGE, RED)): a.hist(pull[:, i], bins=bins, density=True, histtype="step", color=c_, lw=1.1)
gz = np.linspace(-4, 4, 200); a.plot(gz, np.exp(-0.5 * gz**2) / np.sqrt(2 * np.pi), color="k", lw=0.8, ls="--"); a.set_xlabel("Error / error bar"); a.set_yticks([]); a.set_title("Error bars"); panel_letter(a, "d", dx=-0.12)
finish(fig, "fig3_network.png")

# Methods: fig4_posterior.png
# 1. One calibration data set from the true detector. Reference posterior: importance sampling with 20,000 evaluations of the ArCTIC likelihood (68% and 95% contours). Red point: the direct least-squares fit. Blue: the network's estimate with two-sigma bars. Green: the network's posterior re-weighted by the ArCTIC likelihood (mean and two-sigma bars). Black cross: truth.
def contours(a, sx, sy):
    h, xe, ye = np.histogram2d(sx, sy, bins=45); h = gaussian_filter(h, 1.2); srt = np.sort(h.ravel())[::-1]; cs = np.cumsum(srt) / srt.sum()
    lv = sorted({float(srt[np.searchsorted(cs, 0.95)]), float(srt[np.searchsorted(cs, 0.68)])}); a.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), h.T, levels=lv, colors=[GREY, "k"][-len(lv):], linewidths=[0.9, 1.3][-len(lv):])
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.7), gridspec_kw=dict(wspace=0.3, left=0.1, right=0.98, top=0.88, bottom=0.18))
for a, (i, j), l in zip(ax, ((0, 1), (1, 2)), "ab"):
    contours(a, np.exp(ref_samples[:, i]), np.exp(ref_samples[:, j]))
    for est, err, c_, lab, mk in ((mu1, sd1, BLUE, "Network", "s"), (hyb1, np.sqrt(np.diag(hcov1)), GREEN, "Network + ArCTIC likelihood", "D")):
        a.errorbar(np.exp(est[i]), np.exp(est[j]), xerr=2 * err[i] * np.exp(est[i]), yerr=2 * err[j] * np.exp(est[j]), fmt=mk, color=c_, ms=3.5, lw=1.0, capsize=2, label=lab)
    a.plot(np.exp(fit1[i]), np.exp(fit1[j]), "o", color=RED, ms=7, mew=0, label="Direct fit (most probable)", zorder=5); a.plot(RHO0[i], RHO0[j], "k+", ms=9, mew=1.4, label="True", zorder=6)
    a.set_xlabel("Density, %s traps" % ["fast", "medium", "slow"][i]); a.set_ylabel("Density, %s traps" % ["fast", "medium", "slow"][j]); panel_letter(a, l, dx=-0.16)
ax[0].legend(loc="upper right", fontsize=7, handlelength=1.0, borderaxespad=0.1, labelspacing=0.2); yl = ax[0].get_ylim(); ax[0].set_ylim(yl[0], yl[1] + 0.45 * (yl[1] - yl[0]))
finish(fig, "fig4_posterior.png")

# Methods: fig5_shear.png
# 1. Panel a: for 100 independent calibration data sets from the true detector, the trailed galaxy is corrected with the trap densities estimated by each method; the remaining ellipticity error is a percentage of the uncorrected one. The band marks a correction good to 99%.
# 2. Panel b: the same when the real detector has a well-fill power of 0.45 while every analysis assumes 0.478 (60 data sets).
# 3. Panel c: chi-squared per degree of freedom of the direct ArCTIC fit, for the correct and the wrong detector model.
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.5), gridspec_kw=dict(wspace=0.42, left=0.08, right=0.99, top=0.86, bottom=0.2, width_ratios=[1.25, 1.25, 0.85]))
STY = (("direct", GREY, "Direct fit", dict(histtype="stepfilled", alpha=0.45, lw=0)), ("network", BLUE, "Network", dict(histtype="step", lw=1.4)), ("hybrid", GREEN, "Network + likelihood", dict(histtype="step", lw=1.4)))
for a, dat, tt, l in ((ax[0], ens, "Correct model", "a"), (ax[1], mis, "Wrong well-fill power", "b")):
    lim_ = 100 * max(np.abs(v).max() for v in dat.values()) * 1.1; bins = np.linspace(-lim_, lim_, 31); a.axvspan(-1, 1, color="0.88", lw=0)
    for key, c_, lab, kw in STY: a.hist(100 * dat[key], bins=bins, color=c_, label=lab, **kw)
    a.set_xlabel("Remaining error (% of uncorrected)"); a.set_title(tt); a.set_ylim(0, a.get_ylim()[1] * 1.45); panel_letter(a, l, dx=-0.14)
ax[0].set_ylabel("Calibration data sets"); ax[0].legend(loc="upper left", fontsize=7, handlelength=1.1, borderaxespad=0.2, labelspacing=0.2)
a = ax[2]; a.boxplot([chi_ok, chi_mis], widths=0.5, showfliers=False, medianprops=dict(color=RED)); a.set_xticks([1, 2]); a.set_xticklabels(["Correct", "Wrong"]); a.axhline(1, color="0.6", lw=0.5); a.set_ylabel("$\\chi^2$ per degree of freedom", labelpad=1); a.set_title("Misfit flag"); a.set_xlabel("Detector model"); panel_letter(a, "c", dx=-0.4)
finish(fig, "fig5_shear.png")
print("done")
