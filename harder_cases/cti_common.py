"""Shared set-up for the harder CTI cases: ArCTIC (arcticpy) as the forward model, galaxy, ellipticity, warm-pixel trails."""
import os, sys, json, time, ctypes
_gsl = "/home/claude/work/arctic_src/gsl/lib/"
if os.path.exists(_gsl):                                    # only on the machine where this was first run
    for _l in ("libgslcblas.so", "libgsl.so"): ctypes.CDLL(_gsl + _l, mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, "/home/claude/work/arctic_src/arctic/python")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    exec(open("/home/claude/work/lectures/header.py").read())
    apply_figure_style
except Exception:
    def apply_figure_style(**k): plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
    def panel_letter(ax, letter, dx=-0.18, dy=1.02, **k): ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    def render_check(*a, **k): return {}
import arcticpy as ac
BLUE, RED, GREY, ORANGE, GREEN, PURPLE = "#1f5fa8", "#d62728", "#555555", "#e08a00", "#2a8f5b", "#6a3fb0"
JD = 2452334.5 + 2000.0
ROE, _CCD0, _TRAPS0, *_ = ac.CTI_model_for_HST_ACS(JD)
RHO0 = np.array([t.density for t in _TRAPS0]); TAU0 = np.array([t.release_timescale for t in _TRAPS0])
BETA0, FULL_WELL = 0.478, 84700.0
OFFSET, EXPRESS, PRUNE = 1500, 5, 0
SKY, READ_NOISE = 30.0, 4.0
THETA0 = np.concatenate([np.log(RHO0), np.log(TAU0), [BETA0]])      # the seven unknowns: log densities, log release times, well-fill power
PNAMES = ["density, fast", "density, medium", "density, slow", "release, fast", "release, medium", "release, slow", "well-fill power"]

def unpack(theta):
    theta = np.asarray(theta, float)
    if theta.size == 3: return np.exp(theta), TAU0, BETA0
    return np.exp(theta[:3]), np.exp(theta[3:6]), float(theta[6])

def _kw(rho, tau, beta, offset, full_well=FULL_WELL, roe=ROE):
    traps = [ac.TrapInstantCapture(density=float(r), release_timescale=float(t)) for r, t in zip(rho, tau)]
    ccd = ac.CCD(full_well_depth=full_well, well_notch_depth=0.0, well_fill_power=float(beta))
    return dict(parallel_roe=roe, parallel_ccd=ccd, parallel_traps=traps, parallel_express=EXPRESS, parallel_window_offset=int(offset),
                parallel_prune_frequency=PRUNE, verbosity=0)
def add(image, rho, tau=TAU0, beta=BETA0, offset=OFFSET, **k): return ac.add_cti(image, **_kw(rho, tau, beta, offset, **k))
def remove(image, rho, tau=TAU0, beta=BETA0, offset=OFFSET, n_iter=10, **k): return ac.remove_cti(image, n_iter, **_kw(rho, tau, beta, offset, **k))

# galaxy and ellipticity
NS, PAD = 32, 40
yy, xx = np.mgrid[:NS, :NS] - (NS - 1) / 2
WEIGHT = np.exp(-0.5 * (xx**2 + yy**2) / 3.0**2)
def galaxy(flux, sigma=1.8, sky=SKY):
    g = np.exp(-0.5 * (xx**2 + yy**2) / sigma**2); return sky + flux * g / g.sum()
def padded(stamp, sky=SKY): return np.concatenate([np.full((PAD, stamp.shape[1]), sky), stamp], axis=0)
def e1(stamp, sky=SKY, weight=None):
    f = (stamp - sky) * (WEIGHT if weight is None else weight)
    qxx, qyy = (f * xx**2).sum(), (f * yy**2).sum(); return (qxx - qyy) / (qxx + qyy)
FAINT = galaxy(2000.0)
T_FAINT = add(padded(FAINT), RHO0, offset=OFFSET - PAD)
DE0 = e1(T_FAINT[PAD:]) - e1(FAINT)
def residual(theta):
    """Fraction of the faint galaxy's spurious ellipticity left when the image is corrected with model theta (3 or 7 numbers)."""
    rho, tau, beta = unpack(theta)
    return (e1(remove(T_FAINT, rho, tau, beta, OFFSET - PAD)[PAD:]) - e1(FAINT)) / DE0

# calibration: trails behind warm pixels
LEVELS = np.array([100.0, 300.0, 1000.0, 3000.0, 10000.0]); NTRAIL, LEAD, NWARM = 40, 40, 200
def trail_image(levels=LEVELS, sky=SKY):
    im = np.full((LEAD + 1 + NTRAIL, len(levels)), sky); im[LEAD] += levels; return im
def calib(theta, levels=LEVELS, sky=SKY):
    """Noise-free warm-pixel-and-trail profiles (41 pixels from the warm pixel on), one column per brightness."""
    rho, tau, beta = unpack(theta)
    return add(trail_image(levels, sky), rho, tau, beta, OFFSET - LEAD)[LEAD:] - sky
def sigma_of(model, nwarm=NWARM, sky=SKY): return np.sqrt((np.maximum(model, 0) + sky + READ_NOISE**2) / nwarm)
def savefig(fig, name):
    fig.savefig(name); f = render_check(fig); print("layout check", name, {k: v for k, v in f.items() if v} or "nothing found"); plt.close(fig)
