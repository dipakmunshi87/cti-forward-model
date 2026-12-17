"""Part 1. Cross-check against Israel, Massey et al. (2015, MNRAS 453, 561): their Euclid baseline trap model run through ArCTIC.
Published tolerances (fractional error in each parameter that changes the corrected ellipticity by the Euclid limit 1.1e-4)
are compared with the same quantities computed here, noise-free."""
from cti_common import *
import cti_common as C
RHO_E, TAU_E, BETA_E = np.array([0.02, 0.03, 0.95]), np.array([0.8, 3.5, 20.0]), 0.58        # Israel et al. 2015, Table 2
SKY_E, FLUX_E, NTRANS, LIMIT = 105.0, 1300.0, 2048, 1.1e-4
PUBLISHED = {"density 1": 0.84e-2, "density 2": 0.39e-2, "density 3": 0.0303e-2, "all densities": 0.0272e-2,
             "release 1": 1.93e-2, "release 2": 2.85e-2, "release 3": 0.0400e-2, "well-fill power (absolute)": 6.31e-5}
W_E = np.exp(-0.5 * (xx**2 + yy**2) / 3.4**2)                                                 # their weight: sigma 0.34 arcsec = 3.4 pixels
def galaxy_e(dy):
    """Exponential disc convolved with a Gaussian PSF, drawn 5x oversampled; chosen so that the image FWHM is close to 1.8 pixels."""
    o = 5; n = NS * o; y, x = (np.mgrid[:n, :n] - (n - 1) / 2) / o
    r = np.hypot(x, y - dy); prof = np.exp(-r / 0.25)
    from scipy.ndimage import gaussian_filter
    img = gaussian_filter(prof, PSF_SIGMA * o).reshape(NS, o, NS, o).sum((1, 3))
    return SKY_E + FLUX_E * img / img.sum()
def fwhm(stamp):
    c = (stamp - SKY_E)[:, NS // 2 - 1: NS // 2 + 1].sum(1); c = c / c.max(); xs = np.arange(NS)
    fine = np.linspace(0, NS - 1, 3201); cf = np.interp(fine, xs, c); above = fine[cf >= 0.5]; return above.max() - above.min()
PSF_SIGMA = 0.68
for PSF_SIGMA in np.arange(0.30, 0.70, 0.02):                                                # tune the PSF so the image FWHM is 1.8 pixels, as published
    if fwhm(galaxy_e(0.0)) >= 1.8: break
OUTN = {"psf_sigma_pixels": float(PSF_SIGMA)}
CASES = [("as tabulated, full well 84.7k", 1.0, 84700.0), ("as tabulated, full well 200k", 1.0, 200000.0),
         ("densities x 4.155 (2017 erratum), full well 84.7k", 4.155, 84700.0), ("densities x 4.155 (2017 erratum), full well 200k", 4.155, 200000.0)]
RHO_TAB = RHO_E.copy()
for label, scale, full_well in CASES:
    RHO_E = RHO_TAB * scale
    stamps = [galaxy_e(dy) for dy in (0.0, 0.25, 0.5, 0.75)]
    trailed = [add(padded(s, SKY_E), RHO_E, TAU_E, BETA_E, NTRANS - PAD, full_well=full_well) for s in stamps]
    e_true = np.mean([e1(s, SKY_E, W_E) for s in stamps]); e_trail = np.mean([e1(t[PAD:], SKY_E, W_E) for t in trailed])
    def de(rho, tau, beta, n_iter=12):
        return np.mean([e1(remove(t, rho, tau, beta, NTRANS - PAD, n_iter=n_iter, full_well=full_well)[PAD:], SKY_E, W_E) for t in trailed]) - e_true
    conv = [abs(de(RHO_E, TAU_E, BETA_E, n_iter=k)) for k in (4, 8, 12, 16)]
    base = de(RHO_E, TAU_E, BETA_E)
    steps = np.array([-0.01, -0.005, 0.005, 0.01])
    rows = {}
    def tol(fn, steps=steps):
        d = np.array([fn(s) - base for s in steps]); slope = np.polyfit(steps, d, 1)[0]; quad = np.polyfit(steps, d, 2)[0]
        return dict(slope=float(slope), curvature=float(quad), tolerance=float(LIMIT / abs(slope)))
    for i in range(3):
        rows[f"density {i+1}"] = tol(lambda s: de(RHO_E * (1 + s * (np.arange(3) == i)), TAU_E, BETA_E))
        rows[f"release {i+1}"] = tol(lambda s: de(RHO_E, TAU_E * (1 + s * (np.arange(3) == i)), BETA_E))
    rows["all densities"] = tol(lambda s: de(RHO_E * (1 + s), TAU_E, BETA_E))
    rows["well-fill power (absolute)"] = tol(lambda s: de(RHO_E, TAU_E, BETA_E + s), steps=steps * 0.2)
    OUTN[label] = dict(fwhm_pixels=float(fwhm(stamps[0])), de_uncorrected=float(e_trail - e_true), zero_point_after_correction=float(base),
                                              convergence_4_8_12_16=[float(c) for c in conv], rows=rows)
    print(label, "FWHM", round(fwhm(stamps[0]), 2), "uncorrected de", round(e_trail - e_true, 4), "after correction", f"{base:.2e}", "conv", [f"{c:.1e}" for c in conv])
    for k in PUBLISHED: print(f"   {k:28s} published {PUBLISHED[k]:.3e}   here {rows[k]['tolerance']:.3e}   ratio {rows[k]['tolerance'] / PUBLISHED[k]:.2f}   slope {rows[k]['slope']:+.4f}")
OUTN["published"] = PUBLISHED
# ACS preset as shipped with ArCTIC, for comparison with Massey et al. 2014
OUTN["acs_preset"] = dict(release_times=TAU0.tolist(), densities=RHO0.tolist(), relative=(RHO0 / RHO0.sum()).tolist(), total=float(RHO0.sum()), days_since_launch=2000,
                          ccd=str({a: getattr(C._CCD0, a) for a in dir(C._CCD0) if not a.startswith("_") and not callable(getattr(C._CCD0, a))})[:600])
print("ACS preset:", OUTN["acs_preset"])
json.dump(OUTN, open("numbers_part1.json", "w"), indent=1)

apply_figure_style(sizes=(12, 11, 10))
fig, ax = plt.subplots(figsize=(6.4, 4.6))
keys = list(PUBLISHED); pub = np.array([PUBLISHED[k] for k in keys])
for (label, scale, fw), col, mk in zip((CASES[0], CASES[3]), (BLUE, RED), ("o", "s")):
    here = np.array([OUTN[label]["rows"][k]["tolerance"] for k in keys])
    ax.loglog(pub, here, mk, color=col, ms=5, mfc="none" if scale == 1 else col, label="As tabulated, full well 84.7k" if scale == 1 else "Densities x 4.155, full well 200k")
lim = [2e-5, 0.2]; ax.plot(lim, lim, color=GREY, lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Published tolerance (Israel et al. 2015)"); ax.set_ylabel("This work, with ArCTIC"); ax.set_title("Cross-check of parameter tolerances", fontweight="bold")
ax.legend(loc="upper left")
# Methods:
# 1. The Euclid baseline trap model of Israel et al. (2015, Table 2) is put into ArCTIC: three species, well-fill power 0.58, 2048 transfers.
# 2. A faint, PSF-sized galaxy (1300 electrons on a sky of 105) is trailed, then corrected with one model parameter changed by up to 1%.
# 3. The tolerance is the parameter change that moves the corrected ellipticity by 1.1e-4, from a straight-line fit; no noise is added.
# 4. Each point is one parameter (three densities, all densities together, three release times, well-fill power); the line is equality.
savefig(fig, "fig_part1_crosscheck.png")
