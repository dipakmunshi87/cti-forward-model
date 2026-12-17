"""Part 2. Seven unknowns: three trap densities, three release times and the well-fill power, all inferred from warm-pixel trails.
Compares (a) a direct least-squares fit with ArCTIC in the loop, (b) a neural posterior estimate trained on ArCTIC simulations,
(c) the network's answer re-weighted by the ArCTIC likelihood, and the old three-parameter fit that assumes release times and well-fill power."""
from cti_common import *
import cti_common as C
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter
rng = np.random.default_rng(11)
HALF = np.array([0.5, 0.5, 0.5, 0.3, 0.3, 0.3, 0.10])                  # prior: uniform box of this half-width around the fiducial model
LO, HI = THETA0 - HALF, THETA0 + HALF
SCALE = HALF / np.sqrt(3)                                               # prior standard deviation, used to standardise the network's targets
M0 = calib(THETA0); S0 = sigma_of(M0)
feat = lambda obs: ((obs - M0) / S0).reshape(len(obs) if obs.ndim == 3 else 1, -1).astype(np.float32)
noisy = lambda m, rng=rng: m + sigma_of(m) * rng.standard_normal(m.shape)
NUM = {"prior_half_width": HALF.tolist(), "theta_true": THETA0.tolist()}

# ---- simulations and network ---------------------------------------------------------------------------------------
t0 = time.time(); NSIM = 60000
TH = LO + (HI - LO) * rng.random((NSIM, 7)); MOD = np.array([calib(t) for t in TH], dtype=np.float32); t_sim = time.time() - t0
Z = ((TH - THETA0) / SCALE).astype(np.float32); NVAL = 2000
def init(n_in, n_h, n_out, rng):
    return [rng.standard_normal((n_in, n_h)).astype(np.float32) * np.sqrt(2 / n_in), np.zeros(n_h, np.float32),
            rng.standard_normal((n_h, n_h)).astype(np.float32) * np.sqrt(2 / n_h), np.zeros(n_h, np.float32),
            rng.standard_normal((n_h, n_out)).astype(np.float32) * 0.01, np.zeros(n_out, np.float32)]
def forward(P, x):
    h1 = np.maximum(x @ P[0] + P[1], 0); h2 = np.maximum(h1 @ P[2] + P[3], 0); o = h2 @ P[4] + P[5]
    return h1, h2, o[:, :7], np.clip(o[:, 7:], -7, 2)
t0 = time.time(); P = init(205, 256, 14, rng); mom = [np.zeros_like(p) for p in P]; vel = [np.zeros_like(p) for p in P]; step = 0
EPOCHS, BATCH = 80, 512
for ep in range(EPOCHS):
    lr = 1e-3 * 0.5 ** (ep / 16); order = rng.permutation(NSIM - NVAL)
    for i in range(0, len(order), BATCH):
        idx = order[i:i + BATCH]; x = feat(noisy(MOD[idx])); z = Z[idx]
        h1, h2, mu, s = forward(P, x); d = (z - mu) * np.exp(-s)
        g_out = np.concatenate([-d * np.exp(-s), 1 - d**2], 1) / len(idx)
        gW3 = h2.T @ g_out; g2 = (g_out @ P[4].T) * (h2 > 0); gW2 = h1.T @ g2; g1 = (g2 @ P[2].T) * (h1 > 0); gW1 = x.T @ g1
        grads = [gW1, g1.sum(0), gW2, g2.sum(0), gW3, g_out.sum(0)]; step += 1
        for k in range(6):
            mom[k] = 0.9 * mom[k] + 0.1 * grads[k]; vel[k] = 0.999 * vel[k] + 0.001 * grads[k]**2
            P[k] -= lr * (mom[k] / (1 - 0.9**step)) / (np.sqrt(vel[k] / (1 - 0.999**step)) + 1e-8)
t_train = time.time() - t0
def predict(obs):
    _, _, mu, s = forward(P, feat(obs)); return THETA0 + mu * SCALE, np.exp(s) * SCALE
xv = noisy(MOD[-NVAL:]); mu_v, sd_v = predict(xv); pull = (TH[-NVAL:] - mu_v) / sd_v
CORR = np.corrcoef(pull.T)                                              # typical correlations between the network's errors, used to shape its proposal
NUM["network"] = dict(n_train=NSIM - NVAL, simulate_seconds=t_sim, train_seconds=t_train, prior_wide_within_1_sigma=(np.abs(pull) < 1).mean(0).tolist(),
                      error_over_prior_sd=((TH[-NVAL:] - mu_v).std(0) / SCALE).tolist())
print("sim", round(t_sim), "s; train", round(t_train), "s; network coverage over prior", (np.abs(pull) < 1).mean(0).round(2), "error/prior sd", ((TH[-NVAL:] - mu_v).std(0) / SCALE).round(2))

# ---- the three estimators --------------------------------------------------------------------------------------------
XS = np.array([0.05] * 6 + [0.01])
def direct_fit(obs, start=None, free=slice(0, 7)):
    """Least squares with ArCTIC in the loop; `free` selects the parameters that are fitted (the rest stay at the fiducial values)."""
    sd = sigma_of(obs); base = THETA0.copy()
    def fun(p):
        th = base.copy(); th[free] = p; return ((obs - calib(th)) / sd).ravel()
    t = time.time(); fit = least_squares(fun, (THETA0 if start is None else start)[free], bounds=((LO - 0.2)[free], (HI + 0.2)[free]), x_scale=XS[free], diff_step=1e-3)
    th = base.copy(); th[free] = fit.x
    return th, np.linalg.pinv(fit.jac.T @ fit.jac), float(2 * fit.cost), fit.nfev, time.time() - t
def loglike(th, obs, sd): return -0.5 * np.sum(((obs - calib(th)) / sd) ** 2)
def reweight(draws, logq, obs):
    sd = sigma_of(obs); inside = np.all((draws > LO) & (draws < HI), 1)
    ll = np.array([loglike(t, obs, sd) if ok else -np.inf for t, ok in zip(draws, inside)]); lw = ll - logq; w = np.exp(lw - lw.max()); w /= w.sum()
    mean = w @ draws; cov = (draws - mean).T @ ((draws - mean) * w[:, None])
    return mean, cov, 1 / np.sum(w**2), w
def hybrid(obs, n_draws=3000, widen=2.0):
    """Network posterior (with typical error correlations) as a proposal; draws re-weighted by the ArCTIC likelihood."""
    t = time.time(); mu, sd = predict(obs); mu, sd = mu[0], sd[0]; cov_q = widen**2 * (sd[:, None] * CORR * sd[None, :]); L = np.linalg.cholesky(cov_q)
    e = rng.standard_normal((n_draws, 7)); draws = mu + e @ L.T; mean, cov, ess, w = reweight(draws, -0.5 * np.sum(e**2, 1), obs)
    return mean, cov, ess, draws, w, time.time() - t

def make_residual(theta_real):
    """Returns a function giving the fraction of spurious ellipticity left on the faint galaxy when it is corrected with a model."""
    rho, tau, beta = unpack(theta_real); T = add(padded(FAINT), rho, tau, beta, OFFSET - PAD); de = e1(T[PAD:]) - e1(FAINT)
    def res(theta):
        r, t, b = unpack(theta); return (e1(remove(T, r, t, b, OFFSET - PAD)[PAD:]) - e1(FAINT)) / de
    return res
res_true = make_residual(THETA0)
grad = np.array([(res_true(THETA0 + 1e-3 * np.eye(7)[i]) - res_true(THETA0 - 1e-3 * np.eye(7)[i])) / 2e-3 for i in range(7)])
NUM["sensitivity"] = dict(zip(PNAMES, grad.tolist())); print("shear sensitivity per unit change:", grad.round(3))

# ---- one calibration set in detail -------------------------------------------------------------------------------------
obs0 = noisy(M0, np.random.default_rng(5)); th_d, cov_d, chi_d, nfev_d, sec_d = direct_fit(obs0)
t = time.time(); mu_n, sd_n = predict(obs0); sec_n = time.time() - t
mean_h, cov_h, ess_h, draws_h, w_h, sec_h = hybrid(obs0)
t = time.time(); NREF = 30000; Lr = np.linalg.cholesky(1.5**2 * cov_d + 1e-12 * np.eye(7)); e = rng.standard_normal((NREF, 7)); u = rng.chisquare(5, NREF) / 5
draws_r = th_d + (e / np.sqrt(u)[:, None]) @ Lr.T; logq = -0.5 * (5 + 7) * np.log1p(np.sum(e**2, 1) / u / 5)      # Student-t proposal, 5 degrees of freedom
mean_r, cov_r, ess_r, w_r = reweight(draws_r, logq, obs0); sec_r = time.time() - t
starts = [LO + (HI - LO) * rng.random(7) for _ in range(12)]; chis = np.array([direct_fit(obs0, s)[2] for s in starts])
NUM["showcase"] = dict(direct=dict(estimate=th_d.tolist(), sd=np.sqrt(np.diag(cov_d)).tolist(), chi2=chi_d, model_calls=nfev_d * 8, seconds=sec_d),
                       network=dict(estimate=mu_n[0].tolist(), sd=sd_n[0].tolist(), seconds=sec_n),
                       hybrid=dict(estimate=mean_h.tolist(), sd=np.sqrt(np.diag(cov_h)).tolist(), effective_samples=ess_h, seconds=sec_h),
                       reference=dict(estimate=mean_r.tolist(), sd=np.sqrt(np.diag(cov_r)).tolist(), effective_samples=ess_r, seconds=sec_r, draws=NREF,
                                      correlation=(cov_r / np.sqrt(np.outer(np.diag(cov_r), np.diag(cov_r)))).round(3).tolist()),
                       random_starts=dict(n=len(starts), chi2=chis.tolist(), reach_best=float(np.mean(chis < chis.min() + 1.0))))
print("showcase sd direct", np.sqrt(np.diag(cov_d)).round(3), "\n   reference", np.sqrt(np.diag(cov_r)).round(3), "ESS", round(ess_r), "\n   hybrid", np.sqrt(np.diag(cov_h)).round(3), "ESS", round(ess_h),
      "\n   network", sd_n[0].round(3), "| random starts reaching best:", np.mean(chis < chis.min() + 1.0), "| times", round(sec_d, 3), round(sec_n, 5), round(sec_h, 2), round(sec_r, 1))

# ---- many calibration sets: correct detector, then a detector whose well-fill power differs from the fiducial ----------------
def ensemble(theta_real, n, seed):
    r = np.random.default_rng(seed); res = make_residual(theta_real); m_real = calib(theta_real); out = {k: [] for k in ("three", "direct", "network", "hybrid")}
    cover = {k: [] for k in ("direct", "network", "hybrid")}; ess = []; pred = []; chi = {"three": [], "direct": []}
    for _ in range(n):
        ob = noisy(m_real, r)
        t3, c3, x3, *_ = direct_fit(ob, free=slice(0, 3)); t7, c7, x7, *_ = direct_fit(ob); mn, sn = predict(ob); mh, ch, es, *_ = hybrid(ob, n_draws=2000)
        for k, est in (("three", t3), ("direct", t7), ("network", mn[0]), ("hybrid", mh)): out[k].append(res(est))
        cover["direct"].append(np.abs(t7 - theta_real) / np.sqrt(np.diag(c7))); cover["network"].append(np.abs(mn[0] - theta_real) / sn[0]); cover["hybrid"].append(np.abs(mh - theta_real) / np.sqrt(np.diag(ch)))
        ess.append(es); pred.append(float(np.sqrt(grad @ ch @ grad))); chi["three"].append(x3 / (205 - 3)); chi["direct"].append(x7 / (205 - 7))
    summ = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), rms=float(np.sqrt(np.mean(np.square(v)))), within_1pc=float(np.mean(np.abs(v) < 0.01))) for k, v in out.items()}
    summ["within_1_sigma"] = {k: (np.array(v) < 1).mean(0).tolist() for k, v in cover.items()}; summ["within_2_sigma"] = {k: (np.array(v) < 2).mean(0).tolist() for k, v in cover.items()}
    summ["median_effective_samples"] = float(np.median(ess)); summ["predicted_sd_from_posterior"] = float(np.median(pred)); summ["chi2_per_dof_median"] = {k: float(np.median(v)) for k, v in chi.items()}; summ["n"] = n
    return summ, out
t0 = time.time(); E_OK, R_OK = ensemble(THETA0, 100, 21); TH_BAD = THETA0.copy(); TH_BAD[6] = 0.45; E_BAD, R_BAD = ensemble(TH_BAD, 60, 22)
NUM["correct_detector"] = E_OK; NUM["detector_with_other_well_fill_power"] = dict(beta_real=0.45, **E_BAD); NUM["ensemble_seconds"] = time.time() - t0
for name, E in (("correct", E_OK), ("beta 0.45", E_BAD)):
    print(name, {k: (round(E[k]["mean"], 4), round(E[k]["sd"], 4)) for k in ("three", "direct", "network", "hybrid")}, "ESS", round(E["median_effective_samples"]), "pred", round(E["predicted_sd_from_posterior"], 4))
    print("   1-sigma coverage", {k: np.round(v, 2).tolist() for k, v in E["within_1_sigma"].items()})
json.dump(NUM, open("numbers_part2.json", "w"), indent=1)
np.savez("part2_plot.npz", draws_r=draws_r, w_r=w_r, draws_h=draws_h, w_h=w_h, th_d=th_d, cov_d=cov_d, mu_n=mu_n[0], sd_n=sd_n[0], **{f"ok_{k}": v for k, v in R_OK.items()}, **{f"bad_{k}": v for k, v in R_BAD.items()})

# ---- figure: drawn by part2_plot.py from the saved numbers ----
exec(open(os.path.join(os.path.dirname(os.path.abspath(C.__file__)), "part2_plot.py")).read())
