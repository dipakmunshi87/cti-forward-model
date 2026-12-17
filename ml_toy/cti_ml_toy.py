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
cti_ml_toy.py -- a small toy for the Durham proposal: how machine learning could sit on top of a physical CTI model.

NOT a CTI pipeline. The forward model below is a deliberately simple one-species 'bucket' model of charge capture and
delayed release (volume-driven capture, exponential release), in the spirit of, but far simpler than, ArCTIC.
It shows four things: (1) the effect on a galaxy image and its ellipticity; (2) the standard iterative correction and how
accurately the trap parameters must be known; (3) a small neural network that infers the trap parameters, with error bars,
from charge-injection trails, checked against the exact posterior; (4) the propagation of that uncertainty to the shear.
"""
import numpy as np, json, time, shutil, matplotlib.pyplot as plt
OUT = "/home/claude/work/durham/toy"; BETA, WELL, SKY, RN = 0.5, 2.0e5, 50.0, 4.0
BLUE, RED, GREY, ORANGE, GREEN, PURPLE = "#1f5fa8", "#d62728", "#555555", "#e08a00", "#2a8f5b", "#6a3fb0"

def readout(img, rho, tau, y0):
    """Clock an image towards the register. Rows are axis -2 (row 0 is read first, after y0 transfers); rho = traps per pixel, tau = release time in pixels."""
    img = np.asarray(img, float); out = np.empty_like(img); occ = np.zeros_like(img[..., 0, :]); keep = 1.0 - np.exp(-1.0 / tau)
    for i in range(img.shape[-2]):
        rel = occ * keep; occ = occ - rel; p = img[..., i, :] + rel                       # trapped charge is released into the passing packet
        cap = rho * (y0 + i) * (np.clip(p, 0, None) / WELL) ** BETA                         # traps that a packet of this size can reach on its way to the register
        c = np.clip(np.minimum(cap - occ, p), 0, None); out[..., i, :] = p - c; occ = occ + c
    return out
def read_stamp(img, rho, tau, y0, pad=40):
    """Read out a small image that sits y0 transfers from the register, with sky rows ahead of it so that the traps start in equilibrium with the sky."""
    sky = np.full(img.shape[:-2] + (pad, img.shape[-1]), SKY); return readout(np.concatenate([sky, img], -2), rho, tau, y0 - pad if y0 >= pad else 0)[..., pad:, :]
def correct(data, rho, tau, y0, n_iter=5):
    """The standard iterative correction: find the image that, pushed through the forward model, gives the data."""
    est = data.copy()
    for _ in range(n_iter): est = est + data - read_stamp(est, rho, tau, y0)
    return est
NS = 32; yy, xx = np.mgrid[:NS, :NS] - (NS - 1) / 2
def galaxy(flux, sig=1.8): g = np.exp(-0.5 * (xx**2 + yy**2) / sig**2); return SKY + flux * g / g.sum()
WGT = np.exp(-0.5 * (xx**2 + yy**2) / 3.0**2)
def e1(img):
    """Ellipticity component along the readout direction, from weighted second moments about the true centre (negative = stretched along readout)."""
    f = (img - SKY) * WGT; qxx = (f * xx**2).sum((-2, -1)); qyy = (f * yy**2).sum((-2, -1)); return (qxx - qyy) / (qxx + qyy)
RHO0, TAU0, Y0 = 0.3, 3.0, 2000                                                          # the 'true' detector of this toy
NUM = dict(rho_true=RHO0, tau_true=TAU0, y0=Y0, beta=BETA)

# ---------- 1. the effect ----------
faint, bright = galaxy(2000.0), galaxy(20000.0); dist = np.arange(0, 4001, 250)
de_f = np.array([e1(read_stamp(faint, RHO0, TAU0, d)) - e1(faint) for d in dist]); de_b = np.array([e1(read_stamp(bright, RHO0, TAU0, d)) - e1(bright) for d in dist])
trailed = read_stamp(faint, RHO0, TAU0, Y0); col = np.full((40, 1), SKY); col[8] = 3000.0; tr_a = readout(col, RHO0, TAU0, 500)[:, 0]; tr_b = readout(col, RHO0, TAU0, Y0)[:, 0]
NUM["effect"] = dict(de_faint_at_y0=float(e1(trailed) - e1(faint)), de_bright_at_y0=float(e1(read_stamp(bright, RHO0, TAU0, Y0)) - e1(bright)), flux_lost_faint=float(1 - (trailed - SKY)[WGT > 0.3].sum() / (faint - SKY)[WGT > 0.3].sum()))

# ---------- 2. correction, and how well the traps must be known ----------
de0 = e1(trailed) - e1(faint); frac = np.linspace(-0.3, 0.3, 25)
res_rho = np.array([(e1(correct(trailed, RHO0 * (1 + f), TAU0, Y0)) - e1(faint)) / de0 for f in frac]); res_tau = np.array([(e1(correct(trailed, RHO0, TAU0 * (1 + f), Y0)) - e1(faint)) / de0 for f in frac])
conv = np.array([abs((e1(correct(trailed, RHO0, TAU0, Y0, n_iter=k)) - e1(faint)) / de0) for k in range(0, 8)])
slope_rho = float(np.polyfit(frac, res_rho, 1)[0]); slope_tau = float(np.polyfit(frac, res_tau, 1)[0])
NUM["correction"] = dict(residual_after_5_iterations=float(conv[5]), residual_per_unit_error_rho=slope_rho, residual_per_unit_error_tau=slope_tau, rho_accuracy_for_99pc=float(0.01 / abs(slope_rho)), tau_accuracy_for_99pc=float(0.01 / abs(slope_tau)), convergence=conv.tolist())

# ---------- 3. calibration data, the exact posterior, and a neural network ----------
LEVELS = np.array([300.0, 3000.0, 30000.0]); NCOL = 500; NTR = 12
def calib(rho, tau):
    """Noise-free charge-injection data: for three injection levels, the injected row and the 12 rows behind it. rho, tau: arrays of shape (B,)."""
    B = len(rho); img = np.full((B, len(LEVELS), 24, 1), SKY); img[:, :, 6, 0] = LEVELS[None, :]
    return readout(img, rho[:, None, None], tau[:, None, None], Y0)[:, :, 6:7 + NTR, 0]                 # shape (B, 3, 13)
def noise_sd(clean): return np.sqrt(np.clip(clean, 1, None) + RN**2) / np.sqrt(NCOL)                    # Poisson plus read noise, averaged over 500 columns
def features(obs): f = obs.copy(); f[:, :, 0] = (LEVELS[None, :] - f[:, :, 0]) / np.sqrt(LEVELS)[None, :]; f[:, :, 1:] = (f[:, :, 1:] - SKY) / np.sqrt(LEVELS)[None, :, None]; return f.reshape(len(obs), -1)
LO, HI = np.log(np.array([0.05, 0.5])), np.log(np.array([1.0, 10.0]))                                    # prior: flat in log rho and log tau
def simulate(n, rng): th = rng.uniform(LO, HI, (n, 2)); c = calib(np.exp(th[:, 0]), np.exp(th[:, 1])); return th, c + noise_sd(c) * rng.standard_normal(c.shape)
rng = np.random.default_rng(2); t0 = time.time(); TH, OBS = simulate(80000, rng); THt, OBSt = simulate(2000, rng); t_sim = time.time() - t0
X, Xt = features(OBS), features(OBSt); xm, xs = X.mean(0), X.std(0) + 1e-9; X, Xt = (X - xm) / xs, (Xt - xm) / xs; ym, ys = TH.mean(0), TH.std(0); Y, Yt = (TH - ym) / ys, (THt - ym) / ys
H = 128; r = np.random.default_rng(0); P = [r.standard_normal((X.shape[1], H)) * np.sqrt(2 / X.shape[1]), np.zeros(H), r.standard_normal((H, H)) * np.sqrt(2 / H), np.zeros(H), r.standard_normal((H, 4)) * np.sqrt(1 / H), np.zeros(4)]
def net(x, keep=False):
    h1 = np.maximum(x @ P[0] + P[1], 0); h2 = np.maximum(h1 @ P[2] + P[3], 0); o = h2 @ P[4] + P[5]; o[:, 2:] = np.clip(o[:, 2:], -7, 3); return (o, h1, h2) if keep else o
def nll(o, y): return float(np.mean(o[:, 2:] + 0.5 * ((y - o[:, :2]) / np.exp(o[:, 2:])) ** 2))
M_ = [np.zeros_like(p) for p in P]; V_ = [np.zeros_like(p) for p in P]; EPOCHS, BS = 160, 256; steps = EPOCHS * (len(X) // BS); step = 0; hist = []; t0 = time.time()
for ep in range(EPOCHS):
    perm = r.permutation(len(X))
    for b in range(len(X) // BS):
        ix = perm[b * BS:(b + 1) * BS]; x, y = X[ix], Y[ix]; o, h1, h2 = net(x, keep=True); iv = np.exp(-2 * o[:, 2:]); d = y - o[:, :2]
        g = np.concatenate([-d * iv, 1 - d * d * iv], 1) / BS; g[:, 2:] *= ((o[:, 2:] > -7) & (o[:, 2:] < 3))               # gradient of the Gaussian negative log-likelihood
        gW3 = h2.T @ g; gb3 = g.sum(0); g2 = (g @ P[4].T) * (h2 > 0); gW2 = h1.T @ g2; gb2 = g2.sum(0); g1 = (g2 @ P[2].T) * (h1 > 0); gW1 = x.T @ g1; gb1 = g1.sum(0)
        step += 1; lr = 2e-3 * 0.5 * (1 + np.cos(np.pi * step / steps))
        for p, gr, m, v in zip(P, [gW1, gb1, gW2, gb2, gW3, gb3], M_, V_): m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr; p -= lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    if ep % 10 == 9 or ep == 0: hist.append((ep + 1, nll(net(X[:4000]), Y[:4000]), nll(net(Xt), Yt)))
t_train = time.time() - t0; ot = net(Xt); mu = ot[:, :2] * ys + ym; sd = np.exp(ot[:, 2:]) * ys; z = (mu - THt) / sd
t0 = time.time(); _ = net(Xt[:1]); t_net = (time.time() - t0)
GL = [np.linspace(LO[0], HI[0], 140), np.linspace(LO[1], HI[1], 140)]; G0, G1 = np.meshgrid(GL[0], GL[1], indexing="ij"); t0 = time.time(); GRID = calib(np.exp(G0.ravel()), np.exp(G1.ravel())); t_gridmodel = time.time() - t0
def loglike(obs, model): sdm = noise_sd(model); return -0.5 * (((obs[None] - model) / sdm) ** 2).sum((1, 2)) - np.log(sdm).sum((1, 2))
def exact(obs, half=(0.06, 0.09), nf=91):
    """Exact posterior (the noise model is known): a coarse grid over the prior locates the peak, then a fine grid around it. Returns the fine grid, the normalised posterior, and the mean and standard deviation of each parameter."""
    i0 = int(np.argmax(loglike(obs, GRID))); c = np.array([G0.ravel()[i0], G1.ravel()[i0]])
    for _ in range(3):
        a0, a1 = np.meshgrid(np.linspace(c[0] - half[0], c[0] + half[0], nf), np.linspace(c[1] - half[1], c[1] + half[1], nf), indexing="ij"); lp = loglike(obs, calib(np.exp(a0.ravel()), np.exp(a1.ravel())))
        p = np.exp(lp - lp.max()).reshape(a0.shape); p /= p.sum(); m = np.array([(p * a0).sum(), (p * a1).sum()]); sd_ = np.sqrt(np.array([(p * (a0 - m[0]) ** 2).sum(), (p * (a1 - m[1]) ** 2).sum()]))
        if np.all(np.abs(m - c) < 0.25 * np.array(half)) and np.all(sd_ < 0.3 * np.array(half)): break
        c = m; half = (max(half[0], 5 * sd_[0]), max(half[1], 5 * sd_[1]))
    return (a0, a1), p, m, sd_
ex = [exact(OBSt[i]) for i in range(200)]; ex_mu = np.array([e[2] for e in ex]); ex_sd = np.array([e[3] for e in ex]); t0 = time.time(); _ = exact(OBSt[0]); t_exact = time.time() - t0 + t_gridmodel
NUM["network"] = dict(n_train=len(X), parameters=int(sum(p.size for p in P)), train_seconds=t_train, simulate_seconds=t_sim, nll_train=hist[-1][1], nll_test=hist[-1][2], rms_frac_err_rho=float(np.sqrt(np.mean((mu[:, 0] - THt[:, 0]) ** 2))), rms_frac_err_tau=float(np.sqrt(np.mean((mu[:, 1] - THt[:, 1]) ** 2))),
    cover_rho=[float(np.mean(np.abs(z[:, 0]) < 1)), float(np.mean(np.abs(z[:, 0]) < 2))], cover_tau=[float(np.mean(np.abs(z[:, 1]) < 1)), float(np.mean(np.abs(z[:, 1]) < 2))], pull_rms=[float(z[:, 0].std()), float(z[:, 1].std())],
    exact_sd_median=[float(np.median(ex_sd[:, 0])), float(np.median(ex_sd[:, 1]))], net_sd_median=[float(np.median(sd[:200, 0])), float(np.median(sd[:200, 1]))], sd_ratio_net_over_exact=[float(np.median(sd[:200, 0] / ex_sd[:, 0])), float(np.median(sd[:200, 1] / ex_sd[:, 1]))],
    mean_diff_in_exact_sd=[float(np.sqrt(np.mean(((mu[:200, 0] - ex_mu[:, 0]) / ex_sd[:, 0]) ** 2))), float(np.sqrt(np.mean(((mu[:200, 1] - ex_mu[:, 1]) / ex_sd[:, 1]) ** 2)))], seconds_network=t_net, seconds_exact=t_exact)

# ---------- 4. from the trap posterior to the shear ----------
rng = np.random.default_rng(5); c0 = calib(np.array([RHO0]), np.array([TAU0])); obs0 = c0 + noise_sd(c0) * rng.standard_normal(c0.shape); o0 = net((features(obs0) - xm) / xs); mu0 = o0[0, :2] * ys + ym; sd0 = np.exp(o0[0, 2:]) * ys
(F0, F1), p0, em0, es0 = exact(obs0[0]); imap = np.unravel_index(p0.argmax(), p0.shape); th_map = np.array([F0[imap], F1[imap]])
# hybrid: use the network as a fast proposal, then weight its draws by the physical likelihood (importance sampling)
t0 = time.time(); NPROP = 2000; prop = mu0 + 4 * sd0 * rng.standard_normal((NPROP, 2)); lq = -0.5 * (((prop - mu0) / (4 * sd0)) ** 2).sum(1); lw = loglike(obs0[0], calib(np.exp(prop[:, 0]), np.exp(prop[:, 1]))) - lq
lw[np.any((prop < LO) | (prop > HI), 1)] = -np.inf; wts = np.exp(lw - lw.max()); wts /= wts.sum(); ess = float(1 / np.sum(wts**2)); samp_hyb = prop[rng.choice(NPROP, 300, p=wts)]; t_hybrid = time.time() - t0 + t_net
hy_m = (wts[:, None] * prop).sum(0); hy_s = np.sqrt((wts[:, None] * (prop - hy_m) ** 2).sum(0))
samp_net = mu0 + sd0 * rng.standard_normal((300, 2)); flat = rng.choice(p0.size, 300, p=p0.ravel()); samp_ex = np.stack([F0.ravel()[flat], F1.ravel()[flat]], 1)
resid = lambda th: (e1(correct(trailed, np.exp(th[0]), np.exp(th[1]), Y0)) - e1(faint)) / de0
r_net = np.array([resid(t_) for t_ in samp_net]); r_ex = np.array([resid(t_) for t_ in samp_ex]); r_hyb = np.array([resid(t_) for t_ in samp_hyb]); r_point = float(resid(mu0)); r_true = float(resid(np.log([RHO0, TAU0])))
NUM["shear"] = dict(net_estimate=dict(rho=float(np.exp(mu0[0])), tau=float(np.exp(mu0[1])), frac_sd_rho=float(sd0[0]), frac_sd_tau=float(sd0[1])), exact=dict(rho=float(np.exp(em0[0])), tau=float(np.exp(em0[1])), frac_sd_rho=float(es0[0]), frac_sd_tau=float(es0[1])),
    residual_point=r_point, residual_true_params=r_true, residual_net_mean=float(r_net.mean()), residual_net_sd=float(r_net.std()), residual_exact_mean=float(r_ex.mean()), residual_exact_sd=float(r_ex.std()), frac_within_1pc_net=float(np.mean(np.abs(r_net) < 0.01)), frac_within_1pc_exact=float(np.mean(np.abs(r_ex) < 0.01)), hybrid=dict(rho=float(np.exp(hy_m[0])), tau=float(np.exp(hy_m[1])), frac_sd_rho=float(hy_s[0]), frac_sd_tau=float(hy_s[1]), effective_samples=ess, proposals=NPROP, seconds=t_hybrid, residual_mean=float(r_hyb.mean()), residual_sd=float(r_hyb.std()), frac_within_1pc=float(np.mean(np.abs(r_hyb) < 0.01))), pull_net=[float((mu0[0] - np.log(RHO0)) / sd0[0]), float((mu0[1] - np.log(TAU0)) / sd0[1])])
# the same comparison over 200 independent calibration data sets from the true detector: correct with each method's best estimate
ens = dict(exact=[], net=[], hybrid=[]); pred_sd = []; rr = np.random.default_rng(11)
for _ in range(200):
    ob = c0 + noise_sd(c0) * rr.standard_normal(c0.shape); (_, _), _, em_, es_ = exact(ob[0]); oo = net((features(ob) - xm) / xs); mu_ = oo[0, :2] * ys + ym; sd_ = np.exp(oo[0, 2:]) * ys
    pr = mu_ + 4 * sd_ * rr.standard_normal((NPROP, 2)); lw_ = loglike(ob[0], calib(np.exp(pr[:, 0]), np.exp(pr[:, 1]))) + 0.5 * (((pr - mu_) / (4 * sd_)) ** 2).sum(1); w_ = np.exp(lw_ - lw_.max()); w_ /= w_.sum(); hm_ = (w_[:, None] * pr).sum(0)
    ens["exact"].append(resid(em_)); ens["net"].append(resid(mu_)); ens["hybrid"].append(resid(hm_)); pred_sd.append(abs(slope_rho) * es_[0])
ens = {k: np.array(v) for k, v in ens.items()}
NUM["ensemble"] = {k: dict(rms_residual=float(np.sqrt(np.mean(v**2))), mean=float(v.mean()), frac_within_1pc=float(np.mean(np.abs(v) < 0.01))) for k, v in ens.items()}; NUM["ensemble"]["predicted_sd_from_posterior"] = float(np.mean(pred_sd)); NUM["ensemble"]["n"] = 200
json.dump(NUM, open(OUT + "/numbers.json", "w"), indent=1); print(json.dumps({k: NUM[k] for k in ("network", "shear", "ensemble")}, indent=1))

# ================= figures =================
apply_figure_style(); plt.rcParams.update({"axes.titleweight": "bold"})
def finish(fig, name, w=6.3):
    fig.savefig(name); fnd = {a: b for a, b in render_check(fig, final_width_in=w, min_pt=7).items() if b}; plt.close(fig); shutil.copy(name, OUT + "/" + name); print("layout check", name, fnd or "nothing found")
def im(a, img, title, letter, v, cmap="magma", vmin=0):
    h = a.imshow(img, origin="lower", cmap=cmap, vmin=vmin, vmax=v, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title(title, loc="left", x=0.14); panel_letter(a, letter, dx=-0.02, dy=1.03)
    for s_ in a.spines.values(): s_.set_visible(True); s_.set_linewidth(0.6)
    return h

# Methods: fig1_effect.png
# 1. A simple one-species model of charge transfer inefficiency: at each transfer a packet loses charge to traps (capture proportional to the trap density, the number of transfers and the square root of the packet size) and trapped charge is released exponentially into the following pixels. Trap density 0.3 per pixel, release time 3 pixels.
# 2. Panels a, b: a round galaxy (2000 electrons, on a sky of 50 per pixel) before readout, and the change after 2000 transfers (readout is towards the bottom). Panel c: the profile along a column of a row of 3000 injected electrons after 500 and 2000 transfers. Panel d: the change in the galaxy's ellipticity against the number of transfers, for a faint and a bright galaxy (noise-free).
fig, ax = plt.subplots(1, 4, figsize=(6.3, 2.15), gridspec_kw=dict(wspace=0.5, left=0.01, right=0.99, top=0.84, bottom=0.21, width_ratios=[0.8, 0.8, 1.05, 1.05]))
im(ax[0], faint - SKY, "Galaxy", "a", 80); h = im(ax[1], trailed - faint, "Change", "b", 6, cmap="RdBu_r", vmin=-6)
a = ax[2]; rows = np.arange(40) - 8; a.semilogy(rows, np.clip(tr_b - SKY, 0.3, None), color=RED, lw=1.5, label="2000 transfers"); a.semilogy(rows, np.clip(tr_a - SKY, 0.3, None), color=BLUE, lw=1.5, label="500"); a.set_xlim(-2, 12); a.set_ylim(0.5, 2e4); a.set_xlabel("Pixels behind the injected row"); a.set_ylabel("Electrons above sky", labelpad=1); a.set_title("The trail"); a.set_yticks([1, 10, 100, 1000, 10000]); a.set_yticklabels(["1", "10", "100", "1k", "10k"]); a.minorticks_off(); a.legend(loc="upper right", fontsize=7, handlelength=1.1, borderaxespad=0.1); panel_letter(a, "c", dx=-0.34)
a = ax[3]; a.plot(dist, de_f, "o-", color=RED, ms=2.5, lw=1.4, label="Faint"); a.plot(dist, de_b, "s-", color=BLUE, ms=2.5, lw=1.4, label="Bright"); a.axhline(0, color="0.6", lw=0.5); a.set_xlabel("Transfers to the register"); a.set_ylabel("Change in ellipticity", labelpad=1); a.set_title("Spurious shear"); a.set_xticks([0, 2000, 4000]); a.legend(loc="lower left", fontsize=7, handlelength=1.3, borderaxespad=0.2); panel_letter(a, "d", dx=-0.4)
finish(fig, "fig1_effect.png")

# Methods: fig2_correction.png
# 1. The trailed, noise-free galaxy image is corrected by the standard iteration (add back the difference between the data and the forward model of the current estimate).
# 2. Panel a: the remaining ellipticity error, as a fraction of the uncorrected one, after each iteration with the true trap parameters. Panel b: the remaining fraction after five iterations when the trap density, or the release time, used for the correction is wrong by the fraction shown. The band marks a correction good to 99%.
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw=dict(wspace=0.3, left=0.1, right=0.98, top=0.86, bottom=0.2))
a = ax[0]; a.semilogy(range(8), np.maximum(conv, 1e-7), "o-", color=BLUE, ms=3.5, lw=1.4); a.set_xlabel("Iterations of the correction"); a.set_ylabel("Remaining error (fraction)"); a.set_title("Correction with the true traps"); a.set_yticks([1, 1e-2, 1e-4, 1e-6]); a.minorticks_off(); panel_letter(a, "a", dx=-0.2)
a = ax[1]; a.axhspan(-0.01, 0.01, color="0.88", lw=0); a.plot(100 * frac, res_rho, color=RED, lw=1.6, label="Trap density wrong"); a.plot(100 * frac, res_tau, color=BLUE, lw=1.6, label="Release time wrong"); a.axhline(0, color="0.5", lw=0.5); a.set_xlabel("Error in the trap parameter (%)"); a.set_ylabel("Remaining error (fraction)"); a.set_title("Correction with wrong traps"); a.legend(loc="upper right", fontsize=7, handlelength=1.4, borderaxespad=0.2); a.text(-29, -0.02, "band: 99% corrected", fontsize=7, color=GREY, ha="left", va="top"); panel_letter(a, "b", dx=-0.2)
finish(fig, "fig2_correction.png")

# Methods: fig3_inference.png
# 1. Calibration data: rows of 300, 3000 and 30000 injected electrons, each read through 2000 transfers and averaged over 500 columns, with Poisson and read noise; the data are the charge lost from the injected row and the 12 pixels of trail behind it.
# 2. A small network (two hidden layers of 96 units) is trained on 40,000 simulated data sets, with trap density and release time drawn from a prior flat in their logarithms, to return an estimate and an error bar for each parameter (Gaussian negative log-likelihood loss).
# 3. Panels a, b: the network's estimate against the truth for 2,000 fresh data sets. Panel c: for the toy's true detector, the exact posterior computed on a grid (68% and 95% contours, most probable point in red) and the network's two-sigma error bars. Panel d: the network's errors divided by its error bars, against a unit Gaussian.
fig, ax = plt.subplots(1, 4, figsize=(6.3, 2.2), gridspec_kw=dict(wspace=0.55, left=0.075, right=0.99, top=0.84, bottom=0.22))
for a, j, nm, l in ((ax[0], 0, "Trap density", "a"), (ax[1], 1, "Release time", "b")):
    a.plot(np.exp(THt[:, j]), np.exp(mu[:, j]), ".", color=BLUE, ms=1.5, alpha=0.5); lim = [np.exp(LO[j]), np.exp(HI[j])]; a.plot(lim, lim, color="k", lw=0.7, ls="--"); a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("True"); a.set_ylabel("Network estimate", labelpad=1); a.set_title(nm); panel_letter(a, l, dx=-0.36)
    tk = [0.05, 0.2, 1] if j == 0 else [0.5, 2, 10]; a.set_xticks(tk); a.set_xticklabels([str(q) for q in tk]); a.set_yticks(tk); a.set_yticklabels([str(q) for q in tk]); a.minorticks_off()
a = ax[2]; ps = np.sort(p0.ravel())[::-1]; cs = np.cumsum(ps); lv = sorted({float(ps[np.searchsorted(cs, 0.95)]), float(ps[np.searchsorted(cs, 0.68)])}); a.contour(np.exp(F0), np.exp(F1), p0, levels=lv, colors=[GREY, "k"][-len(lv):], linewidths=[0.9, 1.3][-len(lv):])
a.errorbar(np.exp(mu0[0]), np.exp(mu0[1]), xerr=[[np.exp(mu0[0]) - np.exp(mu0[0] - 2 * sd0[0])], [np.exp(mu0[0] + 2 * sd0[0]) - np.exp(mu0[0])]], yerr=[[np.exp(mu0[1]) - np.exp(mu0[1] - 2 * sd0[1])], [np.exp(mu0[1] + 2 * sd0[1]) - np.exp(mu0[1])]], fmt="s", color=BLUE, ms=3, lw=1.0, capsize=2, label="Network")
a.plot(np.exp(th_map[0]), np.exp(th_map[1]), "o", color=RED, ms=6, mew=0, label="Most probable"); a.plot(RHO0, TAU0, "k+", ms=8, mew=1.3, label="True")
w0 = max(5 * max(es0[0], sd0[0]), 1.3 * abs(mu0[0] - np.log(RHO0)) + 3 * sd0[0]); w1 = max(5 * max(es0[1], sd0[1]), 1.3 * abs(mu0[1] - np.log(TAU0)) + 3 * sd0[1]); a.set_xlim(RHO0 * np.exp(-w0), RHO0 * np.exp(w0)); a.set_ylim(TAU0 * np.exp(-w1), TAU0 * np.exp(2.2 * w1)); a.set_xlabel("Trap density"); a.set_ylabel("Release time", labelpad=1); a.set_title("One data set"); a.legend(loc="upper right", fontsize=7, handlelength=0.9, borderaxespad=0.1, labelspacing=0.15); a.tick_params(axis="x", labelrotation=30); panel_letter(a, "c", dx=-0.4)
a = ax[3]; b_ = np.linspace(-4, 4, 33); a.hist(z[:, 0], bins=b_, density=True, histtype="step", color=RED, lw=1.2, label="Density"); a.hist(z[:, 1], bins=b_, density=True, histtype="step", color=BLUE, lw=1.2, label="Time"); gz = np.linspace(-4, 4, 200); a.plot(gz, np.exp(-0.5 * gz**2) / np.sqrt(2 * np.pi), color="k", lw=0.8, ls="--"); a.set_xlabel("Error / error bar"); a.set_yticks([]); a.set_ylim(0, 0.62); a.set_title("Honest?"); a.legend(loc="upper right", fontsize=7, handlelength=0.9, borderaxespad=0.1, ncol=2, columnspacing=0.6); panel_letter(a, "d", dx=-0.12)
finish(fig, "fig3_inference.png")

# Methods: fig4_shear.png
# 1. 200 independent calibration data sets are simulated for the toy's true detector. For each, the trap parameters are estimated in three ways, the trailed galaxy is corrected with that estimate, and the remaining ellipticity error is expressed as a percentage of the uncorrected error.
# 2. Panel a: the distribution of that remaining error over the 200 data sets, using the mean of the exact posterior, the network's estimate alone, and the network used as a proposal whose 2,000 draws are weighted by the physical likelihood (importance sampling). The band marks a correction good to 99%. Panel b: the time to obtain the trap posterior from one calibration data set, by the grid calculation, by the trained network, and by the network followed by the likelihood weighting (the network's training time is shown for reference).
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw=dict(wspace=0.32, left=0.09, right=0.98, top=0.86, bottom=0.2, width_ratios=[1.5, 1]))
a = ax[0]; lim_ = 100 * max(np.abs(v).max() for v in ens.values()) * 1.1; b_ = np.linspace(-lim_, lim_, 41); a.axvspan(-1, 1, color="0.88", lw=0); a.hist(100 * ens["exact"], bins=b_, histtype="stepfilled", color=GREY, alpha=0.45, lw=0, label="Exact posterior"); a.hist(100 * ens["net"], bins=b_, histtype="step", color=BLUE, lw=1.5, label="Network alone"); a.hist(100 * ens["hybrid"], bins=b_, histtype="step", color=GREEN, lw=1.5, label="Network + physical likelihood")
a.set_xlabel("Remaining ellipticity error (% of uncorrected)"); a.set_ylabel("Calibration data sets"); a.set_title("Residual shear error, 200 calibrations"); a.set_ylim(0, a.get_ylim()[1] * 1.35); a.legend(loc="upper left", fontsize=7, handlelength=1.3, borderaxespad=0.2, ncol=1, labelspacing=0.2); panel_letter(a, "a", dx=-0.12)
a = ax[1]; vals = [t_exact, t_net, t_hybrid, t_train]; a.bar([0, 1, 2, 3], vals, color=[GREY, BLUE, GREEN, ORANGE], width=0.6); a.set_yscale("log"); a.set_xticks([0, 1, 2, 3]); a.set_xticklabels(["Grid", "Net", "Net +\nphysics", "Training\n(once)"], fontsize=7); a.set_ylabel("Seconds"); a.set_title("Cost per data set"); a.set_ylim(min(vals) / 3, max(vals) * 4); a.minorticks_off(); panel_letter(a, "b", dx=-0.26)
finish(fig, "fig4_shear.png")
from PIL import Image
ims = [Image.open(f) for f in ("fig1_effect.png", "fig2_correction.png", "fig3_inference.png", "fig4_shear.png")]; W = 1300; ims = [i_.resize((W, round(i_.height * W / i_.width))) for i_ in ims]; S = Image.new("RGB", (W, sum(i_.height for i_ in ims) + 40), "white"); y = 0
for i_ in ims: S.paste(i_, (0, y)); y += i_.height + 10
S.save(OUT + "/sheet.png")
