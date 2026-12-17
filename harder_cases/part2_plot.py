"""Figure for Part 2, drawn from part2_plot.npz and numbers_part2.json (written by part2_seven_unknowns.py)."""
from cti_common import *
from scipy.ndimage import gaussian_filter
D = np.load("part2_plot.npz"); N2 = json.load(open("numbers_part2.json")); E_OK = N2["correct_detector"]
draws_r, w_r, draws_h, w_h, th_d, mu_n, sd_n = (D[k] for k in ("draws_r", "w_r", "draws_h", "w_h", "th_d", "mu_n", "sd_n"))
apply_figure_style(sizes=(12, 11, 10))
fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.2), gridspec_kw=dict(wspace=0.5, hspace=0.6)); ax = ax.ravel()
m_r = w_r @ draws_r; s_r = np.sqrt(w_r @ (draws_r - m_r) ** 2)
def contour(a, i, j, x, w, color, ls="-"):
    rg = [[m_r[i] - 4 * s_r[i], m_r[i] + 4 * s_r[i]], [m_r[j] - 4 * s_r[j], m_r[j] + 4 * s_r[j]]]
    H, xe, ye = np.histogram2d(x[:, i], x[:, j], bins=40, range=rg, weights=w); H = gaussian_filter(H, 1.5); s = np.sort(H.ravel())[::-1]; c = np.cumsum(s) / s.sum()
    a.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), H.T, levels=[s[np.searchsorted(c, 0.95)], s[np.searchsorted(c, 0.68)]], colors=color, linewidths=[0.7, 1.3], linestyles=ls)
    a.set_xlim(rg[0]); a.set_ylim(rg[1])
for a, (i, j, xl, yl) in zip(ax[:2], ((6, 1, "Well-fill power", "Medium density (log)"), (5, 2, "Slow release time (log)", "Slow density (log)"))):
    contour(a, i, j, draws_r, w_r, "black")
    a.errorbar(mu_n[i], mu_n[j], xerr=sd_n[i], yerr=sd_n[j], color=BLUE, marker="s", ms=3, lw=0.9, zorder=3)
    a.plot(THETA0[i], THETA0[j], "+", color="black", ms=9, mew=1.6, zorder=4); a.plot(th_d[i], th_d[j], "o", color=RED, ms=6, zorder=5)
    a.set_xlabel(xl); a.set_ylabel(yl); a.locator_params(nbins=3)
ax[0].set_title("One data set", fontweight="bold")
handles = [plt.Line2D([], [], color="black", lw=1.3), plt.Line2D([], [], color=RED, marker="o", ms=6, lw=0), plt.Line2D([], [], color=BLUE, marker="s", ms=3, lw=0.9), plt.Line2D([], [], color="black", marker="+", ms=8, mew=1.5, lw=0)]
fig.legend(handles, ["Posterior (68%, 95%)", "Direct fit (most probable)", "Network alone", "True"], loc="upper left", bbox_to_anchor=(0.05, 0.02), ncol=1, fontsize=10)
a = ax[2]; x = np.arange(7); wd = 0.27
for k, (name, col, lab) in enumerate((("direct", GREY, "Direct fit"), ("network", BLUE, "Network"), ("hybrid", GREEN, "Network + likelihood"))):
    a.bar(x + (k - 1) * wd, 100 * np.array(E_OK["within_1_sigma"][name]), wd * 0.9, color=col, label=lab)
a.axhline(68, color="black", lw=0.8); a.set_xticks(x); a.set_xticklabels(["d1", "d2", "d3", "r1", "r2", "r3", "w"]); a.set_ylabel("Within 1 sigma (%)"); a.set_ylim(0, 100)
a.set_xlabel("Parameter"); a.set_title("Error bars", fontweight="bold")
a = ax[3]; bins = np.linspace(-8, 10, 28)
a.hist(100 * D["bad_three"], bins, color=ORANGE, alpha=0.85, label="3 unknowns"); a.hist(100 * D["bad_direct"], bins, color=GREY, alpha=0.75, label="7 unknowns")
a.axvspan(-1, 1, color="0.88", zorder=0); a.set_xlabel("Remaining shear error (%)"); a.set_ylabel("Calibration sets"); a.set_title("Unexpected detector", fontweight="bold")
h1, l1 = ax[2].get_legend_handles_labels(); h2, l2 = a.get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.52, 0.02), ncol=1, fontsize=10)
for a, l in zip(ax, "abcd"): panel_letter(a, l, dx=-0.3)
# Methods:
# 1. Detector: ArCTIC's HST/ACS preset. Unknowns: three trap densities (d1-d3), three release times (r1-r3) and the well-fill power (w), with a broad uniform prior.
# 2. Data: simulated trails behind warm pixels of five brightnesses, each the mean of 200 trails with Poisson and read noise.
# 3. Direct fit: least squares with ArCTIC as the model. Network: trained on 58,000 ArCTIC simulations. Network + likelihood: 2000 draws from the
#    network's answer re-weighted by the ArCTIC likelihood. Posterior in panels a, b: 30,000 re-weighted draws around the direct fit.
# 4. Panel c: 100 calibration sets from the true detector; the line marks the ideal 68%.
# 5. Panel d: 60 sets from a detector with well-fill power 0.45 instead of the assumed 0.478; the faint galaxy is corrected with each estimate
#    (fitting three densities only, or all seven unknowns directly) and the fraction of its spurious ellipticity that remains is recorded.
savefig(fig, "fig_part2_seven.png")
