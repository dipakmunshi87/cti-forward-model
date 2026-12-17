"""Part 3. Messy calibration data. Warm pixels of scattered brightness are stacked in bins; individual trails are hit by cosmic rays,
overlap faint sources and carry a small error in the local sky. No simple likelihood describes such stacks. Compared:
conventional ArCTIC fits to a mean, a median and a sigma-clipped stack; neural simulation-based inference; and a non-neural
simulation-based method (approximate Bayesian computation with regression adjustment)."""
from cti_common import *
from scipy.optimize import least_squares
rng = np.random.default_rng(31)
NW, SCAT = 100, 0.30                                   # warm pixels per brightness bin; log-normal scatter of their brightness within a bin
GRID = np.geomspace(30.0, 60000.0, 16); LG = np.log(GRID)
MESS = dict(p_cr=0.15, cr_mean=300.0, p_src=0.20, src_mean=15.0, sky_err=0.5)
LOG0 = np.log(RHO0); HALF = 0.5; LO, HI = LOG0 - HALF, LOG0 + HALF
def simulate(theta, rng, mess=MESS, clean=False):
    """One calibration set: returns the mean, median and clipped-mean stacks (5 bins x 41 pixels) and the mean brightness of each bin."""
    m = np.maximum(calib(theta, levels=GRID), 1e-4)                                  # ArCTIC trails on a grid of brightness, (41, 16)
    b = np.clip(LEVELS[:, None] * np.exp(SCAT * rng.standard_normal((5, NW))), GRID[0], GRID[-1]); lb = np.log(b)
    i = np.clip(np.searchsorted(LG, lb) - 1, 0, 14); t = (lb - LG[i]) / (LG[i + 1] - LG[i])
    lm = np.log(m); tr = np.exp((1 - t)[..., None] * lm[:, i].transpose(1, 2, 0) + t[..., None] * lm[:, i + 1].transpose(1, 2, 0))   # (5, NW, 41), interpolated in log-log
    x = tr + np.sqrt(tr + SKY + READ_NOISE**2) * rng.standard_normal(tr.shape)
    if not clean:
        x += mess["sky_err"] * rng.standard_normal((5, NW, 1)); pix = np.arange(41)
        hit = rng.random((5, NW)) < mess["p_cr"]; start = rng.integers(1, 41, (5, NW)); length = rng.integers(1, 5, (5, NW))
        cr = (pix >= start[..., None]) & (pix < (start + length)[..., None]) & hit[..., None]; x += cr * rng.exponential(mess["cr_mean"], tr.shape)
        src = rng.random((5, NW)) < mess["p_src"]; c = rng.uniform(1, 40, (5, NW)); amp = rng.exponential(mess["src_mean"], (5, NW)) * src
        x += amp[..., None] * np.exp(-0.5 * ((pix - c[..., None]) / 1.5) ** 2)
    mean = x.mean(1); med = np.median(x, 1); mad = 1.4826 * np.median(np.abs(x - med[:, None]), 1)
    keep = np.abs(x - med[:, None]) < 3 * mad[:, None]
    for _ in range(2):
        cm = (x * keep).sum(1) / keep.sum(1); cs = np.sqrt(((x - cm[:, None]) ** 2 * keep).sum(1) / keep.sum(1)); keep = np.abs(x - cm[:, None]) < 3 * cs[:, None]
    clip = (x * keep).sum(1) / keep.sum(1)
    return dict(mean=mean, median=med, clipped=clip, sd_mean=x.std(1) / np.sqrt(NW), sd_median=1.2533 * mad / np.sqrt(NW), sd_clipped=cs / np.sqrt(keep.sum(1)), levels=b.mean(1))
def fit(stack, sd, levels):
    """Conventional fit: ArCTIC trail at the mean brightness of each bin against the stacked trail."""
    fun = lambda th: ((stack.T - calib(th, levels=levels)) / sd.T).ravel()
    f = least_squares(fun, LOG0, bounds=(LO - 1, HI + 1), x_scale=0.05, diff_step=1e-3); return f.x, np.linalg.inv(f.jac.T @ f.jac)
LEV0 = LEVELS * np.exp(0.5 * SCAT**2); M0 = calib(LOG0, levels=LEV0).T; S0 = sigma_of(M0, nwarm=NW)
feat = lambda d: np.concatenate([((d["median"] - M0) / S0).ravel(), ((d["clipped"] - M0) / S0).ravel()]).astype(np.float32)

# ---- training simulations (contamination included) ----------------------------------------------------------------------
t0 = time.time(); NSIM, NVAL = 40000, 2000
TH = LO + (HI - LO) * rng.random((NSIM, 3)); X = np.array([feat(simulate(t, rng)) for t in TH]); t_sim = time.time() - t0
Z = ((TH - LOG0) / (HALF / np.sqrt(3))).astype(np.float32); SCALE = HALF / np.sqrt(3); print("simulated", NSIM, "messy calibration sets in", round(t_sim), "s")
def init(n_in, n_h, n_out, rng):
    return [rng.standard_normal((n_in, n_h)).astype(np.float32) * np.sqrt(2 / n_in), np.zeros(n_h, np.float32), rng.standard_normal((n_h, n_h)).astype(np.float32) * np.sqrt(2 / n_h),
            np.zeros(n_h, np.float32), rng.standard_normal((n_h, n_out)).astype(np.float32) * 0.01, np.zeros(n_out, np.float32)]
def forward(P, x):
    h1 = np.maximum(x @ P[0] + P[1], 0); h2 = np.maximum(h1 @ P[2] + P[3], 0); o = h2 @ P[4] + P[5]; return h1, h2, o[:, :3], np.clip(o[:, 3:], -7, 2)
def nll(P, x, z):
    _, _, mu, s = forward(P, x); return float(np.mean(0.5 * ((z - mu) * np.exp(-s)) ** 2 + s))
t0 = time.time(); P = init(X.shape[1], 128, 6, rng); mom = [np.zeros_like(p) for p in P]; vel = [np.zeros_like(p) for p in P]; step = 0; best = (np.inf, None)
XT, ZT, XV, ZV = X[:-NVAL], Z[:-NVAL], X[-NVAL:], Z[-NVAL:]
for ep in range(60):
    lr = 1e-3 * 0.5 ** (ep / 12); order = rng.permutation(len(XT))
    for i in range(0, len(order), 256):
        idx = order[i:i + 256]; x = XT[idx]; z = ZT[idx]; h1, h2, mu, s = forward(P, x); d = (z - mu) * np.exp(-s)
        g_out = np.concatenate([-d * np.exp(-s), 1 - d**2], 1) / len(idx); g2 = (g_out @ P[4].T) * (h2 > 0); g1 = (g2 @ P[2].T) * (h1 > 0)
        grads = [x.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0), h2.T @ g_out, g_out.sum(0)]; step += 1
        for k in range(6):
            g = grads[k] + (1e-4 * P[k] if k % 2 == 0 else 0); mom[k] = 0.9 * mom[k] + 0.1 * g; vel[k] = 0.999 * vel[k] + 0.001 * g**2
            P[k] -= lr * (mom[k] / (1 - 0.9**step)) / (np.sqrt(vel[k] / (1 - 0.999**step)) + 1e-8)
    v = nll(P, XV, ZV)
    if v < best[0]: best = (v, [p.copy() for p in P])
P = best[1]; t_train = time.time() - t0
def npe(d):
    _, _, mu, s = forward(P, feat(d)[None]); return LOG0 + mu[0] * SCALE, np.exp(s[0]) * SCALE
# non-neural SBI: approximate Bayesian computation. Summary = linear (ridge) prediction of the parameters; keep the nearest simulations; regression adjustment.
A = np.c_[XT, np.ones(len(XT))]; RIDGE = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ TH[:-NVAL]); S_TR = A @ RIDGE; S_SD = S_TR.std(0)
def abc(d, k=400):
    s = np.r_[feat(d), 1.0] @ RIDGE; dist = np.sum(((S_TR - s) / S_SD) ** 2, 1); near = np.argpartition(dist, k)[:k]
    D = np.c_[S_TR[near] - s, np.ones(k)]; coef = np.linalg.lstsq(D, TH[:-NVAL][near], rcond=None)[0]; adj = TH[:-NVAL][near] - (S_TR[near] - s) @ coef[:3]
    return adj.mean(0), adj.std(0)
val = [simulate(t, rng) for t in TH[-300:]]
cov_prior = {"network": np.mean([np.abs(npe(d)[0] - t) < npe(d)[1] for d, t in zip(val, TH[-300:])], 0).tolist(), "abc": np.mean([np.abs(abc(d)[0] - t) < abc(d)[1] for d, t in zip(val, TH[-300:])], 0).tolist()}
print("train", round(t_train), "s; coverage over the prior (ideal 0.68):", cov_prior)
NUM = dict(settings=dict(warm_pixels_per_bin=NW, brightness_scatter=SCAT, **MESS), n_sim=NSIM, simulate_seconds=t_sim, train_seconds=t_train, coverage_over_prior=cov_prior)

# ---- test: many messy calibration sets from the true detector, then with twice the contamination assumed in training -----------
METHODS = ["mean", "median", "clipped", "network", "abc"]
def ensemble(n, seed, mess, clean=False):
    r = np.random.default_rng(seed); est = {k: [] for k in METHODS}; sd = {k: [] for k in METHODS}; tm = {k: 0.0 for k in METHODS}
    for _ in range(n):
        d = simulate(LOG0, r, mess, clean)
        for k in ("mean", "median", "clipped"):
            t = time.time(); th, cov = fit(d[k], np.maximum(d["sd_" + k], 1e-3), d["levels"]); tm[k] += time.time() - t; est[k].append(th); sd[k].append(np.sqrt(np.diag(cov)))
        t = time.time(); a, b = npe(d); tm["network"] += time.time() - t; est["network"].append(a); sd["network"].append(b)
        t = time.time(); a, b = abc(d); tm["abc"] += time.time() - t; est["abc"].append(a); sd["abc"].append(b)
    out = {}
    for k in METHODS:
        e = np.array(est[k]) - LOG0; s = np.array(sd[k]); res = np.array([residual(LOG0 + x) for x in e])
        out[k] = dict(bias=e.mean(0).tolist(), scatter=e.std(0).tolist(), within_1_sigma=(np.abs(e) < s).mean(0).tolist(), shear_mean=float(res.mean()), shear_sd=float(res.std()),
                      shear_rms=float(np.sqrt(np.mean(res**2))), within_1pc=float(np.mean(np.abs(res) < 0.01)), seconds=tm[k] / n, _err=e, _res=res)
    return out
t0 = time.time(); E_CLEAN = ensemble(60, 40, MESS, clean=True); E_MESS = ensemble(100, 41, MESS)
E_WORSE = ensemble(60, 42, dict(MESS, p_cr=0.30, p_src=0.40)); print("ensembles", round(time.time() - t0), "s")
for name, E in (("clean data", E_CLEAN), ("messy data", E_MESS), ("twice the contamination", E_WORSE)):
    print(name)
    for k in METHODS: print(f"   {k:8s} density bias {np.round(E[k]['bias'], 3)} scatter {np.round(E[k]['scatter'], 3)} cover {np.round(E[k]['within_1_sigma'], 2)} | shear: mean {E[k]['shear_mean']:+.4f} sd {E[k]['shear_sd']:.4f} rms {E[k]['shear_rms']:.4f} | {E[k]['seconds'] * 1e3:.2f} ms")
strip = lambda E: {k: {a: b for a, b in v.items() if not a.startswith("_")} for k, v in E.items()}
NUM.update(clean_data=strip(E_CLEAN), messy_data=strip(E_MESS), twice_the_contamination=strip(E_WORSE)); json.dump(NUM, open("numbers_part3.json", "w"), indent=1)

# ---- figure --------------------------------------------------------------------------------------------------------------
apply_figure_style(sizes=(12, 11, 10))
fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.2), gridspec_kw=dict(wspace=0.5, hspace=0.75)); ax = ax.ravel()
d = simulate(LOG0, np.random.default_rng(7)); clean = calib(LOG0, levels=d["levels"]).T; j = 2; px = np.arange(1, 41)
a = ax[0]; a.plot(px, d["mean"][j, 1:], color=ORANGE, lw=1, label="Mean"); a.plot(px, d["median"][j, 1:], color=BLUE, lw=1, label="Median"); a.plot(px, d["clipped"][j, 1:], color=PURPLE, lw=1, label="Clipped mean")
a.plot(px, clean[j, 1:], color="black", lw=1.4, label="Clean trail"); a.set_ylim(-2, 10); a.set_xlim(0, 41); a.set_xlabel("Pixels behind warm pixel"); a.set_ylabel("Electrons above sky"); a.set_title("Stacked trail", fontweight="bold"); fig.legend(*a.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.05, 0.0), ncol=4, fontsize=10)
LAB = ["Mean", "Median", "Clipped", "Network", "ABC"]; COL = [ORANGE, BLUE, PURPLE, GREEN, RED]
def boxes(a, E, key, scale=100.0):
    bp = a.boxplot([scale * (E[k][key] if key == "_res" else np.expm1(E[k][key][:, 2])) for k in METHODS], widths=0.6, showfliers=False, patch_artist=True, medianprops=dict(color="black", lw=1.2))
    for patch, c in zip(bp["boxes"], COL): patch.set_facecolor(c); patch.set_alpha(0.75)
    a.set_xticks(range(1, 6)); a.set_xticklabels(LAB, rotation=45, ha="right"); a.axhline(0, color="black", lw=0.7)
boxes(ax[1], E_MESS, "_err"); ax[1].set_ylabel("Slow-trap error (%)"); ax[1].set_title("Density", fontweight="bold")
boxes(ax[2], E_MESS, "_res"); ax[2].axhspan(-1, 1, color="0.88", zorder=0); ax[2].set_ylabel("Shear error left (%)"); ax[2].set_title("Messy data", fontweight="bold")
boxes(ax[3], E_WORSE, "_res"); ax[3].axhspan(-1, 1, color="0.88", zorder=0); ax[3].set_ylabel("Shear error left (%)"); ax[3].set_title("Twice as messy", fontweight="bold")
for a in ax[1:]:
    lo, hi = a.get_ylim(); a.set_ylim(max(lo, -60), min(hi, 60))
for a, l in zip(ax, "abcd"): panel_letter(a, l, dx=-0.3)
# Methods:
# 1. Detector: ArCTIC's HST/ACS preset; the three trap densities are unknown. Each calibration set has 100 warm pixels in each of five brightness bins,
#    with 30% scatter in brightness inside a bin; individual trails come from ArCTIC trails interpolated in brightness.
# 2. Contamination: 15% of trails carry a cosmic-ray hit, 20% overlap a faint source, and each has a 0.5-electron error in its local sky.
# 3. Conventional: an ArCTIC trail at the bin's mean brightness fitted to the mean, median or 3-sigma-clipped stack.
# 4. Network: trained on 38,000 simulated messy sets (median and clipped stacks as input). ABC: nearest 400 simulations in a linear summary, regression-adjusted.
# 5. Panels b, c: 100 test sets (boxes: quartiles; whiskers: 1.5 x interquartile range; outliers not drawn). Panel d: 60 sets with twice the cosmic-ray and source rates used in training.
savefig(fig, "fig_part3_messy.png")
