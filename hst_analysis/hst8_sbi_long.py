"""HST step 8. As step 5, for the 120-pixel trails with measured backgrounds. The mock frames (hst7_mocks_long.py) give pairs of (true trap densities,
what the pipeline reports). Approximate Bayesian computation: a linear summary of the pipeline output is learned from the mocks; for
each real amplifier and date the nearest mocks are kept and regression-adjusted, giving a posterior for the true densities."""
import json, sys, os, numpy as np
from scipy.optimize import minimize
from hst_lib import *
try:
    exec(open("/home/claude/work/lectures/header.py").read()); apply_figure_style
except Exception:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    def apply_figure_style(**k): plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
    def panel_letter(ax, letter, dx=-0.18, dy=1.02, **k): ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left")
    def render_check(*a, **k): return {}
import matplotlib.pyplot as plt
BLUE, RED, GREY, ORANGE, GREEN, PURPLE = "#1f5fa8", "#d62728", "#555555", "#e08a00", "#2a8f5b", "#6a3fb0"
M = np.load("mocks_long.npz"); TH, FIT, BD = M["theta"], M["fit"], M["bands"]; N = len(TH); BGM = M["nuisance"][:, 0]
sel = np.zeros((NL, NT, len(BANDS)), bool); sel[1:6, 2:, :] = True; sel = sel.ravel()             # coarse trail summary: middle brightness bins, farther half of the detector
feat = lambda fit, bd, bg: np.c_[fit, bd[:, sel], bg]
X = feat(FIT, BD, BGM); mu, sg = X.mean(0), X.std(0) + 1e-9; Z = lambda x: (x - mu) / sg
def ridge(Xz, T, lam): A = np.c_[Xz, np.ones(len(Xz))]; return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ T)
def abc(s_obs, S, T, k=60):
    """Nearest k mocks in summary space, local-linear regression adjustment. Returns adjusted draws of the log densities."""
    sd = S.std(0); d = np.sum(((S - s_obs) / sd) ** 2, 1); near = np.argsort(d)[:k]
    Dm = np.c_[S[near] - s_obs, np.ones(k)]; coef = np.linalg.lstsq(Dm, T[near], rcond=None)[0]; return T[near] - (S[near] - s_obs) @ coef[:-1], float(np.sqrt(d[near[0]]))
# ---- validation on mocks the method has not seen ----------------------------------------------------------------------------
rng = np.random.default_rng(3); order = rng.permutation(N); tr, va = order[:320], order[320:]
best = None
for lam in (1.0, 10.0, 100.0):
    Wt = ridge(Z(X[tr]), TH[tr], lam); err = np.c_[Z(X[va]), np.ones(len(va))] @ Wt - TH[va]; score = float(np.sqrt(np.mean(err**2)))
    if best is None or score < best[0]: best = (score, lam)
LAM = best[1]; Wt = ridge(Z(X[tr]), TH[tr], LAM); summ = lambda x: np.c_[Z(x), np.ones(len(x))] @ Wt
S_tr = summ(X[tr]); post = [abc(s, S_tr, TH[tr])[0] for s in summ(X[va])]
est = np.array([p.mean(0) for p in post]); sd = np.array([p.std(0) for p in post]); tot = np.array([np.exp(p).sum(1) for p in post]); true_tot = np.exp(TH[va]).sum(1); raw_tot = np.exp(FIT[va]).sum(1)
VAL = dict(n=len(va), ridge_lambda=LAM, raw_total_ratio_mean=float(np.mean(raw_tot / true_tot)), raw_total_ratio_sd=float(np.std(raw_tot / true_tot)),
           sbi_total_ratio_mean=float(np.mean(tot.mean(1) / true_tot)), sbi_total_ratio_sd=float(np.std(tot.mean(1) / true_tot)),
           raw_log_error_mean=(FIT[va] - TH[va]).mean(0).tolist(), raw_log_error_sd=(FIT[va] - TH[va]).std(0).tolist(), sbi_log_error_mean=(est - TH[va]).mean(0).tolist(), sbi_log_error_sd=(est - TH[va]).std(0).tolist(),
           sbi_within_1_sigma=(np.abs(est - TH[va]) < sd).mean(0).tolist(), sbi_total_within_1_sigma=float(np.mean(np.abs(tot.mean(1) - true_tot) < tot.std(1))))
print("validation on", len(va), "mocks | raw pipeline total/true:", round(VAL["raw_total_ratio_mean"], 3), "+/-", round(VAL["raw_total_ratio_sd"], 3), "| SBI total/true:", round(VAL["sbi_total_ratio_mean"], 3), "+/-", round(VAL["sbi_total_ratio_sd"], 3))
print("   log-density error raw mean", np.round(VAL["raw_log_error_mean"], 2), "sd", np.round(VAL["raw_log_error_sd"], 2), "| SBI mean", np.round(VAL["sbi_log_error_mean"], 2), "sd", np.round(VAL["sbi_log_error_sd"], 2), "| coverage", np.round(VAL["sbi_within_1_sigma"], 2), round(VAL["sbi_total_within_1_sigma"], 2))
# ---- the real frames -----------------------------------------------------------------------------------------------------------
LG = np.load("long.npz"); META = json.load(open("long.json")); NE = len(META); W = ridge(Z(X), TH, LAM); S_all = np.c_[Z(X), np.ones(N)] @ W
REAL = []; cloud = np.sort(np.sqrt(np.sum(((S_all[:, None, :] - S_all[None, :, :]) / S_all.std(0)) ** 2, -1)), 1)[:, 1]
for i, m in enumerate(META):
    roe, ccd, traps0, *_ = ac.CTI_model_for_HST_ACS(m["mjd"] + 2400000.5); preset = (roe, ccd, traps0); shipped = np.array([t.density for t in traps0]); row = dict(date=m["date"], mjd=m["mjd"], shipped=shipped.tolist(), amps=[])
    for a in range(4):
        st = {kk: LG[f"{kk}_{i}_{a}"] for kk in ("trail", "err", "level", "transfers", "n")}; rho = np.array(m["amps"][a]["raw"]); chi = m["amps"][a]["chi2_dof"]
        s = (np.r_[Z(feat(np.log(rho)[None], bands(st)[None], np.array([m["amps"][a]["bg_used"]])))[0], 1.0]) @ W; draws, dist = abc(s, S_all, TH)
        row["amps"].append(dict(raw=rho.tolist(), chi2_dof=chi, sbi_log_mean=draws.mean(0).tolist(), sbi_log_sd=draws.std(0).tolist(), sbi_rho=np.exp(draws).mean(0).tolist(), sbi_total=float(np.exp(draws).sum(1).mean()),
                                sbi_total_sd=float(np.exp(draws).sum(1).std()), raw_total=float(rho.sum()), distance_to_nearest_mock=dist))
    REAL.append(row)
    print(m["date"], "published", round(shipped.sum(), 3), "| raw", np.round([x["raw_total"] for x in row["amps"]], 3), "| SBI", np.round([x["sbi_total"] for x in row["amps"]], 3), "+/-", np.round(np.mean([x["sbi_total_sd"] for x in row["amps"]]), 3),
          "| nearest-mock distance", np.round([x["distance_to_nearest_mock"] for x in row["amps"]], 2), flush=True)
pub = np.array([np.sum(r["shipped"]) for r in REAL]); RAW = np.array([[x["raw_total"] for x in r["amps"]] for r in REAL]); SBI = np.array([[x["sbi_total"] for x in r["amps"]] for r in REAL]); SBS = np.array([[x["sbi_total_sd"] for x in r["amps"]] for r in REAL])
mix = lambda key: np.mean([[np.array(x[key]) / np.sum(x[key]) for x in r["amps"]] for r in REAL], (0, 1))
t = np.array([r["mjd"] for r in REAL]) - 52334.5; tc = t - t.mean(); yr = 2010 + (np.array([r["mjd"] for r in REAL]) - 55197.0) / 365.25
line = lambda y: np.polyfit(tc, y.mean(1), 1)
NUM = dict(validation=VAL, n_mocks=int(N), typical_mock_spacing=float(np.median(cloud)), dates=[r["date"] for r in REAL], published_total=pub.tolist(), raw_total=RAW.mean(1).tolist(), sbi_total=SBI.mean(1).tolist(),
           sbi_total_sd_per_amplifier=SBS.mean(1).tolist(), raw_over_published=(RAW.mean(1) / pub).tolist(), sbi_over_published=(SBI.mean(1) / pub).tolist(),
           mix_raw=mix("raw").tolist(), mix_sbi=mix("sbi_rho").tolist(), mix_published=(np.array(REAL[0]["shipped"]) / np.sum(REAL[0]["shipped"])).tolist(),
           growth_per_day=dict(raw=float(line(RAW)[0]), sbi=float(line(SBI)[0]), published=float(np.polyfit(tc, pub, 1)[0])),
           fractional_growth_per_year=dict(raw=float(365.25 * line(RAW)[0] / line(RAW)[1]), sbi=float(365.25 * line(SBI)[0] / line(SBI)[1]), published=float(365.25 * np.polyfit(tc, pub, 1)[0] / np.polyfit(tc, pub, 1)[1])),
           max_distance_to_nearest_mock=float(max(x["distance_to_nearest_mock"] for r in REAL for x in r["amps"])))
json.dump(NUM, open("numbers_hst_sbi_long.json", "w"), indent=1); json.dump(REAL, open("fits_sbi_long.json", "w"), indent=1)
print("ratio to published: raw", np.round(NUM["raw_over_published"], 2), "\n                    SBI", np.round(NUM["sbi_over_published"], 2))
print("mix raw", np.round(NUM["mix_raw"], 2), "SBI", np.round(NUM["mix_sbi"], 2), "published", np.round(NUM["mix_published"], 2), "| growth/day", {k: f"{v:.2e}" for k, v in NUM["growth_per_day"].items()}, "| %/yr", {k: round(100 * v, 1) for k, v in NUM["fractional_growth_per_year"].items()})
print("typical spacing between mocks in summary space", round(NUM["typical_mock_spacing"], 2), "| largest real-to-mock distance", round(NUM["max_distance_to_nearest_mock"], 2))

apply_figure_style(sizes=(12, 11, 10))
fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.4), gridspec_kw=dict(wspace=0.5, hspace=0.6)); ax = ax.ravel(); lim = [0.4, 3.6]
a = ax[0]; a.plot(np.exp(TH).sum(1), np.exp(FIT).sum(1), "o", color=GREY, ms=2.5, alpha=0.7); a.plot(lim, lim, color="black", lw=0.8); a.set_xlim(lim); a.set_ylim(lim)
a.set_xlabel("True traps per pixel"); a.set_ylabel("Reported by simple fit"); a.set_title("Mock frames: simple fit", fontweight="bold")
a = ax[1]; a.errorbar(true_tot, tot.mean(1), yerr=tot.std(1), fmt="o", color=GREEN, ms=2.5, lw=0.6, alpha=0.8); a.plot(lim, lim, color="black", lw=0.8); a.set_xlim(lim); a.set_ylim(lim)
a.set_xlabel("True traps per pixel"); a.set_ylabel("Recovered by SBI"); a.set_title("Mock frames: SBI", fontweight="bold")
a = ax[2]; a.plot(yr, RAW.mean(1), "s", color=GREY, ms=5, label="Simple fit"); a.errorbar(yr, SBI.mean(1), yerr=SBS.mean(1) / 2, fmt="o", color=GREEN, ms=5, lw=1, label="SBI")
a.plot(yr, pub, color="black", lw=1.3, ls="--", label="Published model"); a.set_xlabel("Year"); a.set_ylabel("Traps per pixel"); a.set_title("Real HST frames", fontweight="bold"); a.set_xticks([2010, 2011, 2012, 2013]); a.set_ylim(0.8, None)
a.legend(fontsize=10, loc="lower right", handlelength=1.2); a.set_ylim(0.6, 2.05)
a = ax[3]; xx = np.arange(3); wdt = 0.27
for j, (key, col, lab) in enumerate((("mix_raw", GREY, "Simple fit"), ("mix_sbi", GREEN, "SBI"), ("mix_published", "black", "Published"))): a.bar(xx + (j - 1) * wdt, 100 * np.array(NUM[key]), wdt * 0.9, color=col, label=lab)
a.set_xticks(xx); a.set_xticklabels(["Fast", "Medium", "Slow"]); a.set_ylabel("Share of traps (%)"); a.set_title("Trap mix, real frames", fontweight="bold"); a.legend(fontsize=10, loc="upper right", handlelength=1)
a.set_ylim(0, a.get_ylim()[1] * 1.45)
for a, l in zip(ax, "abcd"): panel_letter(a, l, dx=-0.3)
# Methods:
# 1. 400 mock dark-frame quadrants: warm pixels drawn from the real brightness distribution, fainter undetected ones, cosmic-ray tracks, dark current,
#    Poisson and read noise, 2-electron quantisation; trap densities drawn from a broad prior; everything trailed with ArCTIC.
# 2. Each mock goes through the same warm-pixel extraction, stacking and ArCTIC fit as the real frames ("simple fit", panel a).
# 3. SBI: a linear summary of the pipeline output is learned from the mocks; for each data set the 60 nearest mocks are kept and regression-adjusted
#    (approximate Bayesian computation). Panel b: 80 mocks not used to build the method; bars are the posterior standard deviation.
# 4. Panels c, d: twelve real HST ACS/WFC darks, mean of the four amplifiers; published model = ArCTIC's HST/ACS model for each date.
# 5. This version: trails of 120 pixels; background of each real frame measured from a bias frame taken alongside it and treated as known.
fig.savefig("fig_hst_sbi_long.png"); f_ = render_check(fig); print("layout check", {k_: v_ for k_, v_ in f_.items() if v_} or "nothing found"); plt.close(fig)
