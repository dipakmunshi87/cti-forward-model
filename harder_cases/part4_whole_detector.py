"""Part 4. The whole detector over time. 144 detector regions (36 CCDs x 4 quadrants) are calibrated at 24 epochs, each from only
20 warm pixels per brightness. Trap densities grow linearly in time and differ from region to region. Compared: an independent
ArCTIC fit for every region and epoch; a network doing the same in one pass; a straight-line fit in time for each region; and a
hierarchical model that also shares information between regions."""
from cti_common import *
from scipy.optimize import least_squares
rng = np.random.default_rng(51)
NREG, NEP, NW = 144, 24, 20
LOG0 = np.log(RHO0); HALF = 0.5; LO, HI = LOG0 - HALF, LOG0 + HALF; SCALE = HALF / np.sqrt(3)
tt = np.linspace(-1, 1, NEP)                                             # time, scaled to [-1, 1]
level = 1 + 0.10 * rng.standard_normal(NREG); growth = 0.25 * (1 + 0.15 * rng.standard_normal(NREG))
shape = 1 + 0.04 * rng.standard_normal((NREG, 3))                       # small region-to-region differences in the mix of species
RHO_T = RHO0 * shape[:, None, :] * (level[:, None] + growth[:, None] * tt[None, :])[..., None]       # true densities, (region, epoch, species)
LN_T = np.log(RHO_T)
G = np.array([residual(LOG0 + 1e-2 * np.eye(3)[i]) - residual(LOG0 - 1e-2 * np.eye(3)[i]) for i in range(3)]) / 2e-2   # shear error per unit error in log density
t0 = time.time(); MODEL = np.array([[calib(LN_T[r, e]) for e in range(NEP)] for r in range(NREG)])
OBS = MODEL + sigma_of(MODEL, nwarm=NW) * rng.standard_normal(MODEL.shape); print("simulated", NREG * NEP, "calibration sets in", round(time.time() - t0, 1), "s")

# ---- A. independent direct fits -------------------------------------------------------------------------------------------
def direct_fit(obs):
    sd = sigma_of(obs, nwarm=NW); fun = lambda th: ((obs - calib(th)) / sd).ravel()
    f = least_squares(fun, LOG0, bounds=(LO - 1, HI + 1), x_scale=0.05, diff_step=1e-3); return f.x, np.linalg.inv(f.jac.T @ f.jac)
t0 = time.time(); FIT = [[direct_fit(OBS[r, e]) for e in range(NEP)] for r in range(NREG)]; t_direct = time.time() - t0
EST_D = np.array([[f[0] for f in row] for row in FIT]); COV_D = np.array([[f[1] for f in row] for row in FIT]); print("direct fits", round(t_direct, 1), "s")

# ---- B. network (amortised) -------------------------------------------------------------------------------------------------
M0 = calib(LOG0); S0 = sigma_of(M0, nwarm=NW); feat = lambda o: ((o - M0) / S0).reshape(-1, 205).astype(np.float32)
t0 = time.time(); NSIM = 60000; TH = LO + (HI - LO) * rng.random((NSIM, 3)); MOD = np.array([calib(t) for t in TH], dtype=np.float32); t_sim = time.time() - t0
Z = ((TH - LOG0) / SCALE).astype(np.float32)
P = [rng.standard_normal((205, 128)).astype(np.float32) * np.sqrt(2 / 205), np.zeros(128, np.float32), rng.standard_normal((128, 128)).astype(np.float32) * np.sqrt(2 / 128),
     np.zeros(128, np.float32), rng.standard_normal((128, 6)).astype(np.float32) * 0.01, np.zeros(6, np.float32)]
def forward(P, x):
    h1 = np.maximum(x @ P[0] + P[1], 0); h2 = np.maximum(h1 @ P[2] + P[3], 0); o = h2 @ P[4] + P[5]; return h1, h2, o[:, :3], np.clip(o[:, 3:], -7, 2)
t0 = time.time(); mom = [np.zeros_like(p) for p in P]; vel = [np.zeros_like(p) for p in P]; step = 0
for ep in range(60):
    lr = 1e-3 * 0.5 ** (ep / 12); order = rng.permutation(NSIM)
    for i in range(0, NSIM, 512):
        idx = order[i:i + 512]; m = MOD[idx]; x = feat(m + sigma_of(m, nwarm=NW) * rng.standard_normal(m.shape)); z = Z[idx]; h1, h2, mu, s = forward(P, x); d = (z - mu) * np.exp(-s)
        g_out = np.concatenate([-d * np.exp(-s), 1 - d**2], 1) / len(idx); g2 = (g_out @ P[4].T) * (h2 > 0); g1 = (g2 @ P[2].T) * (h1 > 0)
        grads = [x.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0), h2.T @ g_out, g_out.sum(0)]; step += 1
        for k in range(6):
            mom[k] = 0.9 * mom[k] + 0.1 * grads[k]; vel[k] = 0.999 * vel[k] + 0.001 * grads[k]**2; P[k] -= lr * (mom[k] / (1 - 0.9**step)) / (np.sqrt(vel[k] / (1 - 0.999**step)) + 1e-8)
t_train = time.time() - t0
t0 = time.time(); _, _, mu, s = forward(P, feat(OBS)); t_net = time.time() - t0
EST_N = (LOG0 + mu * SCALE).reshape(NREG, NEP, 3); SD_N = (np.exp(s) * SCALE).reshape(NREG, NEP, 3); COV_N = SD_N[..., :, None]**2 * np.eye(3)
print("network: simulate", round(t_sim), "s, train", round(t_train), "s, apply to all sets", round(t_net, 3), "s")

# ---- C, D. sharing information: straight line in time per region; then a hierarchical model across regions ---------------------
def pooled(est, cov):
    """Works in density (not log density), where growth is linear. Returns line fits per region, their covariances, and hierarchical versions."""
    rho = np.exp(est); J = rho[..., :, None] * cov * rho[..., None, :]                         # covariance of densities (delta method)
    X = np.array([np.hstack([np.eye(3), t * np.eye(3)]) for t in tt])                            # (epoch, 3, 6): intercepts and slopes of the three species
    Winv = np.linalg.inv(J); A = np.einsum("eai,reab,ebj->rij", X, Winv, X); b = np.einsum("eai,reab,reb->ri", X, Winv, rho)
    V = np.linalg.inv(A); beta = np.einsum("rij,rj->ri", V, b)
    mu = beta.mean(0); T = np.cov(beta.T) - V.mean(0); w, U = np.linalg.eigh(T); T = (U * np.maximum(w, 1e-10 * w.max())) @ U.T    # population mean and spread (empirical Bayes)
    Tinv = np.linalg.inv(T); post = np.linalg.inv(A + Tinv); beta_h = np.einsum("rij,rj->ri", post, b + Tinv @ mu)
    line = lambda bb: np.log(np.maximum(np.einsum("eai,ri->rea", X, bb), 1e-6))
    return line(beta), line(beta_h)
t0 = time.time(); LINE_D, HIER_D = pooled(EST_D, COV_D); t_pool = time.time() - t0; LINE_N, HIER_N = pooled(EST_N, COV_N)
shear = lambda est: (est - LN_T) @ G                                                              # remaining shear error (fraction), linear response
RES = {"Independent fits": shear(EST_D), "Network alone": shear(EST_N), "Line in time (fits)": shear(LINE_D), "Hierarchical (fits)": shear(HIER_D),
       "Line in time (network)": shear(LINE_N), "Hierarchical (network)": shear(HIER_N)}
# check of the linear response against the full ArCTIC correction, on 60 region-epochs
chk = rng.choice(NREG * NEP, 60, replace=False); full = []; lin = []
for c in chk:
    r, e = divmod(c, NEP); rho_t = RHO_T[r, e]; T_ = add(padded(FAINT), rho_t, offset=OFFSET - PAD); de = e1(T_[PAD:]) - e1(FAINT)
    full.append((e1(remove(T_, np.exp(EST_D[r, e]), offset=OFFSET - PAD)[PAD:]) - e1(FAINT)) / de); lin.append(RES["Independent fits"][r, e])
full, lin = np.array(full), np.array(lin)
pull = (EST_D - LN_T) / np.sqrt(np.einsum("reii->rei", COV_D)); pull_n = (EST_N - LN_T) / SD_N
NUM = dict(regions=NREG, epochs=NEP, warm_pixels_per_brightness=NW, sensitivity=G.tolist(),
           seconds=dict(direct_fits_all=t_direct, network_all=t_net, network_simulate_once=t_sim, network_train_once=t_train, pooling=t_pool),
           shear_rms={k: float(np.sqrt(np.mean(v**2))) for k, v in RES.items()}, within_1pc={k: float(np.mean(np.abs(v) < 0.01)) for k, v in RES.items()},
           shear_mean={k: float(np.mean(v)) for k, v in RES.items()},
           within_1_sigma=dict(direct=(np.abs(pull) < 1).mean((0, 1)).tolist(), network=(np.abs(pull_n) < 1).mean((0, 1)).tolist()),
           linear_check=dict(n=60, rms_difference=float(np.sqrt(np.mean((full - lin) ** 2))), correlation=float(np.corrcoef(full, lin)[0, 1]), rms_full=float(np.sqrt(np.mean(full**2)))))
json.dump(NUM, open("numbers_part4.json", "w"), indent=1)
for k in RES: print(f"{k:26s} shear rms {NUM['shear_rms'][k]:.4f}  mean {NUM['shear_mean'][k]:+.4f}  within 1%: {NUM['within_1pc'][k]:.2f}")
print("coverage direct", np.round(NUM["within_1_sigma"]["direct"], 2), "network", np.round(NUM["within_1_sigma"]["network"], 2), "| linear check", NUM["linear_check"])

# ---- figure --------------------------------------------------------------------------------------------------------------
apply_figure_style(sizes=(12, 11, 10))
fig, A = plt.subplot_mosaic([["a", "c"], ["m1", "m2"]], figsize=(7.2, 6.6), gridspec_kw=dict(wspace=0.75, hspace=0.45)); ax = [A["a"], A["m1"], A["m2"], A["c"]]
r = 5; a = ax[0]; ep = np.arange(1, NEP + 1)
a.errorbar(ep, np.exp(EST_D[r, :, 1]), yerr=np.exp(EST_D[r, :, 1]) * np.sqrt(COV_D[r, :, 1, 1]), fmt="o", color=GREY, ms=2.5, lw=0.7, label="Separate fits")
a.plot(ep, np.exp(HIER_D[r, :, 1]), color=GREEN, lw=1.6, label="Shared model"); a.plot(ep, RHO_T[r, :, 1], color="black", lw=1, ls="--", label="True")
a.set_xlabel("Epoch"); a.set_ylabel("Medium traps per pixel"); a.set_title("One region", fontweight="bold"); a.legend(fontsize=10, loc="lower right", handlelength=1.3); a.set_ylim(0.08, a.get_ylim()[1])
EPO = NEP - 1; vmax = 8
for a, key, ttl in ((ax[1], "Independent fits", "Separate"), (ax[2], "Hierarchical (fits)", "Shared")):
    im = a.imshow(100 * RES[key][:, EPO].reshape(12, 12), cmap="RdBu_r", vmin=-vmax, vmax=vmax); a.set_xticks([]); a.set_yticks([]); a.set_title(ttl, fontweight="bold")
cb = fig.colorbar(im, ax=ax[1:3], orientation="horizontal", fraction=0.06, pad=0.06, ticks=[-8, -4, 0, 4, 8]); cb.set_label("Shear error left (%), last epoch", fontsize=10)
a = ax[3]; keys = ["Independent fits", "Line in time (fits)", "Hierarchical (fits)", "Network alone", "Hierarchical (network)"]; cols = [GREY, BLUE, GREEN, ORANGE, PURPLE]
a.barh(range(len(keys)), [100 * NUM["shear_rms"][k] for k in keys], color=cols); a.set_yticks(range(len(keys))); a.set_yticklabels(["Separate fits", "Line in time", "Shared", "Network", "Network, shared"], fontsize=10)
a.invert_yaxis(); a.axvline(1, color="black", lw=0.7, ls=":"); a.set_xlabel("Shear error left, rms (%)"); a.set_title("All data", fontweight="bold")
panel_letter(ax[0], "a", dx=-0.3); panel_letter(ax[1], "b", dx=-0.1); panel_letter(ax[3], "c", dx=-0.6)
# Methods:
# 1. 144 detector regions at 24 epochs; trap densities grow linearly in time, with 10% scatter in level, 15% in growth rate and 4% in species mix between regions.
# 2. Each region and epoch is calibrated from 20 warm pixels at each of five brightnesses (ArCTIC trails with Poisson and read noise).
# 3. Independent: one ArCTIC least-squares fit per region and epoch. Network: one pass of a network trained on 60,000 ArCTIC simulations.
# 4. Line in time: weighted straight-line fit to each region's estimates. Hierarchical: the lines of all regions are also shrunk toward the population (empirical Bayes).
# 5. Remaining shear error uses the linear response of the faint galaxy's corrected ellipticity to errors in the three densities (checked against the full correction on 60 cases).
savefig(fig, "fig_part4_detector.png")
