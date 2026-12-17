"""Figure for Part 5, drawn from part5_plot.npz and numbers_part5.json (written by part5_hierarchical.py)."""
from cti_common import *
PLOT = dict(np.load("part5_plot.npz")); NUM = json.load(open("numbers_part5.json")); NEP = NUM["epochs"]
apply_figure_style(sizes=(12, 11, 10))
fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.2), gridspec_kw=dict(wspace=0.5, hspace=0.6)); ax = ax.ravel()
a = ax[0]; a.errorbar(PLOT["ep"], PLOT["est"], yerr=PLOT["err"], fmt="o", color=GREY, ms=2.5, lw=0.7, label="Separate fits")
a.plot(PLOT["ep"], PLOT["line"], color=BLUE, lw=1.2, label="Line in time"); a.fill_between(PLOT["ep"], PLOT["hier"] - PLOT["hier_sd"], PLOT["hier"] + PLOT["hier_sd"], color=GREEN, alpha=0.3, lw=0)
a.plot(PLOT["ep"], PLOT["hier"], color=GREEN, lw=1.6, label="Hierarchical"); a.plot(PLOT["ep"], PLOT["truth"], color="black", lw=1, ls="--", label="True")
a.set_xlabel("Epoch"); a.set_ylabel("Traps per pixel"); a.set_title("One region", fontweight="bold")
ha = a.get_legend_handles_labels()
a = ax[1]; keys = ["Separate fits", "Line in time", "Hierarchical, line", "Hierarchical, with step"]; labs = ["Separate", "Line", "Hier., line", "Hier., step"]; y = np.arange(4)
a.barh(y - 0.2, [100 * NUM["with_step"]["shear_rms"][k] for k in keys], 0.38, color=RED, label="Damage has a step"); a.barh(y + 0.2, [100 * NUM["no_step"]["shear_rms"][k] for k in keys], 0.38, color=GREY, label="No step")
a.set_yticks(y); a.set_yticklabels(labs, fontsize=10); a.invert_yaxis(); a.axvline(1, color="black", lw=0.7, ls=":"); a.set_xlabel("Shear error left, rms (%)"); a.set_title("All data", fontweight="bold")
hb = a.get_legend_handles_labels()
a = ax[2]; bins = np.linspace(-4, 4, 41); xs = np.linspace(-4, 4, 200)
a.hist(PLOT["pull_hier"], bins, density=True, color=GREEN, alpha=0.7); a.plot(xs, np.exp(-0.5 * xs**2) / np.sqrt(2 * np.pi), color="black", lw=1)
a.set_xlabel("Error / error bar"); a.set_ylabel("Density"); a.set_title("Error bars", fontweight="bold")
a = ax[3]; ahead = np.arange(1, 7)
a.plot(ahead, 100 * PLOT["fc_Line"], "o-", color=BLUE, ms=3, label="Line"); a.plot(ahead, 100 * PLOT["fc_Step"], "s-", color=ORANGE, ms=3, label="Line + step, per region"); a.plot(ahead, 100 * PLOT["fc_Hierarchical"], "o-", color=GREEN, ms=3, label="Hierarchical")
a.set_xlabel("Epochs ahead"); a.set_ylabel("Shear error left, rms (%)"); a.set_title("Forecast", fontweight="bold"); a.set_ylim(0, a.get_ylim()[1] * 1.08); a.set_xticks([1, 3, 5])
fig.legend(hb[0], hb[1], loc="upper left", bbox_to_anchor=(0.05, -0.1), ncol=2, fontsize=10)
hd = ax[3].get_legend_handles_labels()
fig.legend(ha[0] + [hd[0][1]], ha[1] + [hd[1][1]], loc="upper left", bbox_to_anchor=(0.05, 0.02), ncol=3, fontsize=10)
for a, l, dx in zip(ax, "abcd", (-0.3, -0.42, -0.3, -0.3)): panel_letter(a, l, dx=dx)
# Methods:
# 1. 144 detector regions at 24 epochs; trap densities grow linearly, with a step of about 6% of the level at epoch 16 (red) or no step (grey); regions differ in level, growth, step size and species mix.
# 2. Each region and epoch is calibrated from 20 warm pixels at each of five brightnesses with an ArCTIC least-squares fit.
# 3. Line: weighted straight line in time per region. Hierarchical: the regions' time models are shrunk toward their population (empirical Bayes); the step epoch is the one that fits best.
# 4. Shear error left: linear response of a faint galaxy's corrected ellipticity to errors in the three trap densities. Panel c: that error divided by the model's own error bar, with a unit Gaussian.
# 5. Panel d: models fitted to epochs 1-18 and used to predict epochs 19-24.
savefig(fig, "fig_part5_hierarchical.png")
