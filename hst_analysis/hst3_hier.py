"""HST step 3. Hierarchical model for the growth of trap density, from the per-date, per-amplifier ArCTIC fits (fits.json).
Each amplifier has its own level and growth rate, drawn from a common population; every date has a common offset (frame-to-frame
effects shared by the four amplifiers). Variance components by maximum marginal likelihood; the rest is linear and Gaussian."""
import json, sys, os, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, "/home/claude/work/durham/harder")
try:
    exec(open("/home/claude/work/lectures/header.py").read()); apply_figure_style
except Exception:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    def apply_figure_style(**k): plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
    def panel_letter(ax, letter, dx=-0.18, dy=1.02, **k): ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="left")
    def render_check(*a, **k): return {}
import matplotlib.pyplot as plt
BLUE, RED, GREY, ORANGE, GREEN, PURPLE = "#1f5fa8", "#d62728", "#555555", "#e08a00", "#2a8f5b", "#6a3fb0"
F = json.load(open("fits.json")); FR = F["frames"]; NE = len(FR); S = np.load("stacks.npz")
t = np.array([f["days_since_launch"] for f in FR]); tc = t - t.mean(); yr = 2010 + (np.array([f["mjd"] for f in FR]) - 55197.0) / 365.25
Y = np.array([[a["total"] for a in f["amps"]] for f in FR]); SD = np.array([[a["total_sd"] for a in f["amps"]] for f in FR])      # (date, amplifier)
shipped = np.array([np.sum(f["shipped_model"]) for f in FR]); pooled = np.array([f["all"]["total"] for f in FR]); pooled_low = np.array([f["all_low_background"]["total"] for f in FR])

def hier(Y, SD, tc, use=None):
    """Returns population level and growth with covariance, variance components, and predictions for every date and amplifier."""
    use = np.ones(len(tc), bool) if use is None else use; ne, na = use.sum(), Y.shape[1]
    y = Y[use].ravel(); s = SD[use].ravel(); tt = np.repeat(tc[use], na); amp = np.tile(np.arange(na), ne); ep = np.repeat(np.arange(ne), na)
    X = np.c_[np.ones_like(tt), tt]; Za = np.eye(na)[amp]; Zb = Za * tt[:, None]; Ze = np.eye(ne)[ep]
    def cov(phi): sa, sb, se = np.exp(phi); return np.diag(s**2) + sa**2 * Za @ Za.T + sb**2 * Zb @ Zb.T + se**2 * Ze @ Ze.T
    def nll(phi):
        C = cov(phi); Ci = np.linalg.inv(C); A = X.T @ Ci @ X; th = np.linalg.solve(A, X.T @ Ci @ y); r = y - X @ th
        return 0.5 * (np.linalg.slogdet(C)[1] + np.linalg.slogdet(A)[1] + r @ Ci @ r)            # restricted likelihood
    best = min((minimize(nll, p0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=4000)) for p0 in ([-3, -9, -3], [-4, -8, -4], [-2, -10, -5])), key=lambda o: o.fun)
    sa, sb, se = np.exp(best.x); C = cov(best.x); Ci = np.linalg.inv(C); A = X.T @ Ci @ X; th = np.linalg.solve(A, X.T @ Ci @ y); r = y - X @ th
    a_hat = sa**2 * Za.T @ Ci @ r; b_hat = sb**2 * Zb.T @ Ci @ r                                  # best predictions of each amplifier's departure from the population
    pred = (th[0] + a_hat)[None, :] + (th[1] + b_hat)[None, :] * tc[:, None]
    return dict(theta=th, cov=np.linalg.inv(A), sd_level=sa, sd_growth=sb, sd_date=se, level=th[0] + a_hat, growth=th[1] + b_hat, pred=pred)
H = hier(Y, SD, tc)
sep = np.array([np.polyfit(tc, Y[:, a], 1, w=1 / SD[:, a]) for a in range(4)])                   # separate straight line per amplifier: (growth, level)
ship_fit = np.polyfit(tc, shipped, 1)
# forecast test on real data: fit the first 8 dates, predict the last 4
use = np.arange(NE) < 8; Hf = hier(Y, SD, tc, use); sep_f = np.array([np.polyfit(tc[use], Y[use, a], 1, w=1 / SD[use, a]) for a in range(4)])
pred_sep = sep_f[:, 1][None, :] + sep_f[:, 0][None, :] * tc[:, None]; err_h = (Hf["pred"] - Y)[~use]; err_s = (pred_sep - Y)[~use]
NUM = dict(dates=[f["date"] for f in FR], pooled_total=pooled.tolist(), pooled_total_low_background=pooled_low.tolist(), shipped_total=shipped.tolist(), ratio_to_shipped=(pooled / shipped).tolist(),
           chi2_dof=[f["all"]["chi2_dof"] for f in FR], species_fraction_fitted=np.mean([np.array(f["all"]["rho"]) / f["all"]["total"] for f in FR], 0).tolist(),
           species_fraction_shipped=(np.array(FR[0]["shipped_model"]) / np.sum(FR[0]["shipped_model"])).tolist(),
           hierarchical=dict(level_at_mid_date=float(H["theta"][0]), growth_per_day=float(H["theta"][1]), growth_per_day_sd=float(np.sqrt(H["cov"][1, 1])), level_sd=float(np.sqrt(H["cov"][0, 0])),
                             scatter_between_amplifiers_level=float(H["sd_level"]), scatter_between_amplifiers_growth=float(H["sd_growth"]), scatter_between_dates=float(H["sd_date"]),
                             amplifier_levels=H["level"].tolist(), amplifier_growth=H["growth"].tolist(), fractional_growth_per_year=float(365.25 * H["theta"][1] / H["theta"][0])),
           separate_lines=dict(growth_per_day=sep[:, 0].tolist(), level=sep[:, 1].tolist()),
           shipped_model=dict(level_at_mid_date=float(ship_fit[1]), growth_per_day=float(ship_fit[0]), fractional_growth_per_year=float(365.25 * ship_fit[0] / ship_fit[1])),
           massey_2014=dict(growth_per_day=5.65e-4, growth_per_day_sd=0.24e-4, level_at_3374_days=1.66),
           forecast=dict(fitted_dates=8, predicted_dates=4, rms_hierarchical=float(np.sqrt(np.mean(err_h**2))), rms_separate_lines=float(np.sqrt(np.mean(err_s**2))), mean_hierarchical=float(err_h.mean()), mean_separate=float(err_s.mean())))
json.dump(NUM, open("numbers_hst.json", "w"), indent=1)
h = NUM["hierarchical"]; print("pooled/shipped ratio", np.round(pooled / shipped, 3), "\nspecies fractions fitted", np.round(NUM["species_fraction_fitted"], 2), "shipped", np.round(NUM["species_fraction_shipped"], 2))
print(f"hierarchical: level {h['level_at_mid_date']:.3f} +/- {h['level_sd']:.3f}, growth {h['growth_per_day']:.2e} +/- {h['growth_per_day_sd']:.1e} /day, fractional {100 * h['fractional_growth_per_year']:.1f} %/yr; scatter amps level {h['scatter_between_amplifiers_level']:.3f} growth {h['scatter_between_amplifiers_growth']:.1e}, dates {h['scatter_between_dates']:.3f}")
print("amp levels", np.round(H["level"], 3), "amp growth", np.round(H["growth"] * 1e4, 2), "| separate growth", np.round(sep[:, 0] * 1e4, 2))
print(f"shipped model: level {ship_fit[1]:.3f}, growth {ship_fit[0]:.2e} /day, fractional {100 * 365.25 * ship_fit[0] / ship_fit[1]:.1f} %/yr | forecast rms hier {NUM['forecast']['rms_hierarchical']:.3f} separate {NUM['forecast']['rms_separate_lines']:.3f}")

apply_figure_style(sizes=(12, 11, 10))
fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.4), gridspec_kw=dict(wspace=0.5, hspace=0.6)); ax = ax.ravel()
i = NE - 1; k = np.arange(1, 41); a = ax[0]
for lv, col in ((1, BLUE), (3, GREEN), (5, RED)):
    lev = S[f"level_{i}"][lv, 3]; a.plot(k, S[f"trail_{i}"][lv, 3], "o", color=col, ms=2.5, label=f"{lev:.0f} electrons"); a.plot(k, S[f"model_{i}"][lv, 3] * lev, color=col, lw=1.2)
a.set_yscale("log"); a.set_ylim(0.05, 20000); a.set_xlabel("Pixels behind warm pixel"); a.set_ylabel("Electrons in trail"); a.set_title("Trails, 31 Dec 2012", fontweight="bold"); a.legend(fontsize=10, loc="upper right", handlelength=0.8, title="Warm pixel", title_fontsize=10, labelspacing=0.2, borderaxespad=0)
a = ax[1]; tm = S[f"transfers_{i}"].mean(0)
for j, (d, col) in enumerate(((0, BLUE), (NE - 1, RED))):
    obs = (S[f"trail_{d}"][3, :, :10].sum(1) / S[f"level_{d}"][3]); mod = S[f"model_{d}"][3, :, :10].sum(1)
    a.plot(tm, 100 * obs, "o", color=col, ms=5, label=FR[d]["date"][:4]); a.plot(tm, 100 * mod, color=col, lw=1.2)
a.set_xlabel("Transfers to readout"); a.set_ylabel("Charge in first 10 trail pixels (%)"); a.set_title("Growth with distance", fontweight="bold"); a.legend(fontsize=10, loc="upper left"); a.set_xlim(0, 2048); a.set_ylim(0, None)
a = ax[2]; cols = [BLUE, GREEN, ORANGE, PURPLE]
for q in range(4): a.plot(yr, Y[:, q], "o", color=cols[q], ms=3.5, label="Amplifier " + "ABCD"[q]); a.plot(yr, H["pred"][:, q], color=cols[q], lw=1)
a.plot(yr, shipped, color="black", lw=1.3, ls="--", label="ArCTIC's HST model"); a.set_xlabel("Year"); a.set_ylabel("Traps per pixel"); a.set_title("Damage over time", fontweight="bold"); a.set_xticks([2010, 2011, 2012, 2013])
a = ax[3]; a.plot(Y[~use].ravel(), pred_sep[~use].ravel(), "s", color=GREY, ms=4.5, mfc="none", label="Separate lines"); a.plot(Y[~use].ravel(), Hf["pred"][~use].ravel(), "o", color=GREEN, ms=4.5, label="Hierarchical")
lim = [Y[~use].min() - 0.05, Y[~use].max() + 0.05]; a.plot(lim, lim, color="black", lw=0.8); a.set_xlabel("Measured (traps per pixel)"); a.set_ylabel("Predicted from 2010-11"); a.set_title("Forecast of 2012", fontweight="bold"); a.legend(fontsize=10, loc="lower right")
fig.legend(*ax[2].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.05, 0.02), ncol=3, fontsize=10)
for a, l in zip(ax, "abcd"): panel_letter(a, l, dx=-0.3)
# Methods:
# 1. Twelve raw HST ACS/WFC dark frames (1040 s, one about every 100 days, January 2010 to December 2012) from the public archive.
# 2. Warm pixels: isolated pixels more than 60 electrons above background; trails are column profiles behind them minus the row-by-row level of neighbouring columns.
# 3. Trails are stacked (3-sigma-clipped mean) in seven brightness and four distance bins; three trap densities are fitted with ArCTIC, release times and well-fill power fixed to ArCTIC's HST model.
# 4. Panel a: stack for the farthest quarter of the detector, points data, lines fit. Panel b: charge in the first ten trail pixels as a fraction of the warm pixel (800-1600 electrons), points data, lines fit.
# 5. Panel c: total fitted density per amplifier; lines: hierarchical model (amplifier levels and growth drawn from a population, common offset per date). Panel d: models fitted to the first 8 dates predicting the last 4.
fig.savefig("fig_hst.png"); f_ = render_check(fig); print("layout check", {k_: v for k_, v in f_.items() if v} or "nothing found"); plt.close(fig)
