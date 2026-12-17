"""Part 5. The hierarchical model, completed. As Part 4 (144 detector regions, 24 epochs, 20 warm pixels per brightness), with
(i) a sudden step in the damage at one epoch, as seen by Gaia after solar events; (ii) a check that the model's error bars are
honest; (iii) a forecast of later epochs from earlier ones. Every region and epoch is first fitted with ArCTIC; the models
compared differ only in how those fits are combined."""
from cti_common import *
import cti_common as C
from scipy.optimize import least_squares
NREG, NEP, NW, STEP_EP = 144, 24, 20, 15
LOG0 = np.log(RHO0); LO, HI = LOG0 - 0.5, LOG0 + 0.5
tt = np.linspace(-1, 1, NEP)
G = np.array([residual(LOG0 + 1e-2 * np.eye(3)[i]) - residual(LOG0 - 1e-2 * np.eye(3)[i]) for i in range(3)]) / 2e-2
def truth(with_step, rng):
    level = 1 + 0.10 * rng.standard_normal(NREG); growth = 0.25 * (1 + 0.15 * rng.standard_normal(NREG)); shape = 1 + 0.04 * rng.standard_normal((NREG, 3))
    step = 0.06 * (1 + 0.3 * rng.standard_normal(NREG)) * with_step
    return RHO0 * shape[:, None, :] * (level[:, None] + growth[:, None] * tt[None, :] + step[:, None] * (np.arange(NEP) >= STEP_EP)[None, :])[..., None]
def direct_fit(obs):
    sd = sigma_of(obs, nwarm=NW); fun = lambda th: ((obs - calib(th)) / sd).ravel()
    f = least_squares(fun, LOG0, bounds=(LO - 1, HI + 1), x_scale=0.05, diff_step=1e-3); return f.x, np.linalg.inv(f.jac.T @ f.jac)
def calibrate(rho_t, rng):
    model = np.array([[calib(np.log(rho_t[r, e])) for e in range(NEP)] for r in range(NREG)]); obs = model + sigma_of(model, nwarm=NW) * rng.standard_normal(model.shape)
    fits = [[direct_fit(obs[r, e]) for e in range(NEP)] for r in range(NREG)]
    est = np.array([[f[0] for f in row] for row in fits]); cov = np.array([[f[1] for f in row] for row in fits]); rho = np.exp(est)
    return rho, rho[..., :, None] * cov * rho[..., None, :]                              # density estimates and their covariances (delta method)
def design(step_ep=None):
    cols = [np.ones(NEP), tt] + ([(np.arange(NEP) >= step_ep).astype(float)] if step_ep is not None else [])
    return np.array([np.hstack([c[e] * np.eye(3) for c in cols]) for e in range(NEP)])   # (epoch, 3, 3 x number of terms)
def combine(rho, J, X, use=slice(None)):
    """Weighted fit of each region's time model; then empirical-Bayes shrinkage of the regions toward their population.
    Returns chi-squared, and for both versions the predicted densities at all epochs with their covariances."""
    Winv = np.linalg.inv(J[:, use]); Xu = X[use]
    A = np.einsum("eai,reab,ebj->rij", Xu, Winv, Xu); b = np.einsum("eai,reab,reb->ri", Xu, Winv, rho[:, use]); V = np.linalg.inv(A); beta = np.einsum("rij,rj->ri", V, b)
    r_ = rho[:, use] - np.einsum("eai,ri->rea", Xu, beta); chi2 = float(np.einsum("rea,reab,reb->", r_, Winv, r_))
    mu = beta.mean(0); T = np.cov(beta.T) - V.mean(0); w, U = np.linalg.eigh(T); T = (U * np.maximum(w, 1e-8 * w.max())) @ U.T
    Tinv = np.linalg.inv(T); P = np.linalg.inv(A + Tinv); beta_h = np.einsum("rij,rj->ri", P, b + Tinv @ mu)
    pred = lambda bb, C: (np.einsum("eai,ri->rea", X, bb), np.einsum("eai,rij,ebj->reab", X, C, X))
    return chi2, pred(beta, V), pred(beta_h, P)
def find_step(rho, J, use=slice(None)):
    last = NEP if use == slice(None) else use.stop
    cands = list(range(3, last - 2)); chis = [combine(rho, J, design(c), use)[0] for c in cands]; return cands[int(np.argmin(chis))], float(min(chis))
def shear(pred, rho_t): return (np.log(np.maximum(pred, 1e-6)) - np.log(rho_t)) @ G
def shear_sd(pred, cov): g = G / pred; return np.sqrt(np.einsum("rea,reab,reb->re", g, cov, g))

NUM = dict(regions=NREG, epochs=NEP, warm_pixels_per_brightness=NW, step_epoch_true=STEP_EP + 1, step_size=0.06); PLOT = {}
t0 = time.time()
for name, with_step, seed in (("with_step", 1, 61), ("no_step", 0, 62)):
    rng = np.random.default_rng(seed); rho_t = truth(with_step, rng); rho, J = calibrate(rho_t, rng)
    chi_line, line, hier_line = combine(rho, J, design()); c_best, chi_step = find_step(rho, J); _, step_fit, hier_step = combine(rho, J, design(c_best))
    R = {"Separate fits": shear(rho, rho_t), "Line in time": shear(line[0], rho_t), "Hierarchical, line": shear(hier_line[0], rho_t),
         "Step per region": shear(step_fit[0], rho_t), "Hierarchical, with step": shear(hier_step[0], rho_t)}
    chosen = "Hierarchical, with step" if chi_line - chi_step > 432 + 5 * 29.4 else "Hierarchical, line"          # keep the step only if the fit improves far beyond chance
    R["Hierarchical, chosen automatically"] = R[chosen]
    pulls = {"Separate fits": R["Separate fits"] / shear_sd(rho, J), "Hierarchical, line": R["Hierarchical, line"] / shear_sd(*hier_line),
             "Hierarchical, with step": R["Hierarchical, with step"] / shear_sd(*hier_step)}
    NUM[name] = dict(shear_rms={k: float(np.sqrt(np.mean(v**2))) for k, v in R.items()}, within_1pc={k: float(np.mean(np.abs(v) < 0.01)) for k, v in R.items()},
                     shear_rms_around_step={k: float(np.sqrt(np.mean(v[:, STEP_EP - 3:STEP_EP + 3] ** 2))) for k, v in R.items()},
                     within_1_sigma={k: float(np.mean(np.abs(v) < 1)) for k, v in pulls.items()}, within_2_sigma={k: float(np.mean(np.abs(v) < 2)) for k, v in pulls.items()},
                     step_epoch_found=c_best + 1, chi2_improvement_from_step=chi_line - chi_step, expected_by_chance=[432.0, 29.4], model_chosen=chosen)
    print(name, "| step found at epoch", c_best + 1, "| chi2 gain", round(chi_line - chi_step), "(chance: 432 +/- 29) | chosen:", chosen)
    for k in R: print(f"   {k:36s} rms {NUM[name]['shear_rms'][k]:.4f}  near step {NUM[name]['shear_rms_around_step'][k]:.4f}  within 1%: {NUM[name]['within_1pc'][k]:.2f}")
    print("   error bars: truth within 1 sigma", {k: round(v, 3) for k, v in NUM[name]["within_1_sigma"].items()})
    if with_step:
        # forecast: fit epochs 1-18, predict 19-24
        use = slice(0, 18); c_f, _ = find_step(rho, J, use); _, line_f, _ = combine(rho, J, design(), use); _, step_f, hier_f = combine(rho, J, design(c_f), use)
        F = {"Line in time": shear(line_f[0], rho_t)[:, 18:], "Step per region": shear(step_f[0], rho_t)[:, 18:], "Hierarchical, with step": shear(hier_f[0], rho_t)[:, 18:]}
        fp = F["Hierarchical, with step"] / shear_sd(*hier_f)[:, 18:]
        NUM["forecast"] = dict(fitted_epochs=18, step_epoch_found=c_f + 1, shear_rms_by_epoch_ahead={k: np.sqrt(np.mean(v**2, 0)).tolist() for k, v in F.items()},
                               shear_rms={k: float(np.sqrt(np.mean(v**2))) for k, v in F.items()}, hierarchical_within_1_sigma=float(np.mean(np.abs(fp) < 1)), hierarchical_within_2_sigma=float(np.mean(np.abs(fp) < 2)))
        print("   forecast rms", {k: round(v, 4) for k, v in NUM["forecast"]["shear_rms"].items()}, "| coverage", round(NUM["forecast"]["hierarchical_within_1_sigma"], 3))
        r = 5; PLOT = dict(ep=np.arange(1, NEP + 1), truth=rho_t[r, :, 1], est=rho[r, :, 1], err=np.sqrt(J[r, :, 1, 1]), line=line[0][r, :, 1], hier=hier_step[0][r, :, 1],
                           hier_sd=np.sqrt(hier_step[1][r, :, 1, 1]), pull_sep=pulls["Separate fits"].ravel(), pull_hier=pulls["Hierarchical, with step"].ravel(),
                           **{"fc_" + k.split(",")[0].split()[0]: np.sqrt(np.mean(v**2, 0)) for k, v in F.items()})
NUM["seconds_total"] = time.time() - t0; json.dump(NUM, open("numbers_part5.json", "w"), indent=1); np.savez("part5_plot.npz", **PLOT)

# figure: drawn by part5_plot.py from the saved numbers
exec(open(os.path.join(os.path.dirname(os.path.abspath(C.__file__)), "part5_plot.py")).read())
