"""Shared functions for the HST analysis: warm-pixel extraction from an image, stacking, ArCTIC fit, and a mock-frame simulator."""
import sys, os, ctypes, numpy as np
_gsl = "/home/claude/work/arctic_src/gsl/lib/"
if os.path.exists(_gsl):
    for _l in ("libgslcblas.so", "libgsl.so"): ctypes.CDLL(_gsl + _l, mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, "/home/claude/work/arctic_src/arctic/python")
import arcticpy as ac
from scipy.optimize import least_squares
AHEAD, BEHIND, THRESH, LEAD = 5, 120, 60.0, 80
LEV = np.array([100, 200, 400, 800, 1600, 3200, 6400, 12800.0]); TB = np.array([1, 513, 1025, 1537, 2049]); NL, NT, NK = len(LEV) - 1, len(TB) - 1, 120

def extract(img):
    """Isolated warm pixels in an image whose readout register is at row 0. Returns profiles (n, 46), transfers, background, noise."""
    bg = float(np.median(img)); sd = 1.4826 * float(np.median(np.abs(img - bg))); v = img - bg; lim = np.maximum(4 * sd, 0.05 * v)
    core = (v > THRESH)[2:-1, 1:-1].copy(); centre = v[2:-1, 1:-1]; l = lim[2:-1, 1:-1]
    for dy, dx in ((0, -1), (0, 1), (-1, -1), (-1, 0), (-1, 1), (-2, 0)): core &= v[2 + dy: v.shape[0] - 1 + dy, 1 + dx: v.shape[1] - 1 + dx] < l
    core &= v[3:, 1:-1] < centre
    ys, xs = np.nonzero(core); ys += 2; xs += 1
    ok = (ys >= AHEAD) & (ys < img.shape[0] - BEHIND) & (xs >= 2) & (xs < img.shape[1] - 2); ys, xs = ys[ok], xs[ok]
    rows = ys[:, None] + np.arange(-AHEAD, BEHIND + 1)[None, :]
    col = img[rows, xs[:, None]]; nb = np.stack([img[rows, (xs + d)[:, None]] for d in (-2, -1, 1, 2)]); nb.sort(0)
    return (col - 0.5 * (nb[1] + nb[2])).astype(np.float32), (ys + 1).astype(np.int32), bg, sd

def cmean(x):
    m = np.median(x, 0); s = 1.4826 * np.median(np.abs(x - m), 0) + 1e-6
    for _ in range(3):
        keep = np.abs(x - m) < 3 * s; n = keep.sum(0); m = (x * keep).sum(0) / n; s = np.sqrt((((x - m) ** 2) * keep).sum(0) / n) + 1e-6
    return m, s / np.sqrt(n)

def stack(P, TR, min_n=50):
    V = P[:, 5]; out = dict(trail=np.zeros((NL, NT, NK)), err=np.full((NL, NT, NK), np.inf), level=np.zeros((NL, NT)), transfers=np.zeros((NL, NT)), n=np.zeros((NL, NT), int))
    il = np.digitize(V, LEV) - 1; it = np.digitize(TR, TB) - 1
    for a in range(NL):
        for b in range(NT):
            k = np.nonzero((il == a) & (it == b))[0]
            if len(k) < min_n: continue
            m, e = cmean(P[k]); zero = m[:4].mean()
            out["trail"][a, b] = m[6:6 + NK] - zero; out["err"][a, b] = np.hypot(e[6:6 + NK], e[:4].mean() / 2); out["level"][a, b] = V[k].mean(); out["transfers"][a, b] = TR[k].mean(); out["n"][a, b] = len(k)
    return out

def model(rho, st, bg, preset):
    roe, ccd, traps0 = preset; traps = [ac.TrapInstantCapture(density=float(r), release_timescale=t.release_timescale) for r, t in zip(rho, traps0)]; out = np.zeros((NL, NT, NK))
    for b in range(NT):
        ok = st["n"][:, b] > 0
        if not ok.any(): continue
        lev = st["level"][ok, b] + 1.05 * st["trail"][ok, b].sum(1); im = np.full((LEAD + 1 + NK, ok.sum()), bg); im[LEAD] += lev
        o = ac.add_cti(im, parallel_roe=roe, parallel_ccd=ccd, parallel_traps=traps, parallel_express=5, parallel_window_offset=int(max(st["transfers"][ok, b].mean() - LEAD, 0)), parallel_prune_frequency=0, verbosity=0) - bg
        out[ok, b] = (o[LEAD + 1:] / o[LEAD]).T
    return out

def fit(st, bg, preset, start):
    obs = st["trail"] / np.maximum(st["level"], 1)[..., None]; err = st["err"] / np.maximum(st["level"], 1)[..., None]; good = np.isfinite(err)
    fun = lambda th: ((obs - model(np.exp(th), st, bg, preset)) / err)[good]
    f = least_squares(fun, np.log(start), x_scale=0.05, diff_step=2e-3, bounds=(np.log(1e-3), np.log(5.0))); chi2 = 2 * f.cost; dof = good.sum() - 3
    return np.exp(f.x), np.linalg.inv(f.jac.T @ f.jac) * max(chi2 / dof, 1.0), chi2 / dof

def mock_frame(rho, preset, rng, v_pool, warm_fraction, ncol=1024, nrow=2048, dark=10.0, measured_bg=20.0, read_noise=4.0, cr_fraction=0.025, faint_factor=3.0, gain=2.0):
    """One simulated quadrant of a dark frame. Warm pixels are drawn from the brightness distribution of the real ones (v_pool), with
    extra fainter ones below the detection threshold; cosmic rays are short straight tracks. Everything is trailed by ArCTIC, then read out."""
    roe, ccd, traps0 = preset; traps = [ac.TrapInstantCapture(density=float(r), release_timescale=t.release_timescale) for r, t in zip(rho, traps0)]
    img = np.full((nrow, ncol), dark); npix = nrow * ncol
    n = rng.poisson(warm_fraction * npix); img.ravel()[rng.integers(0, npix, n)] += 1.12 * rng.choice(v_pool, n)                    # detectable warm pixels
    nf = rng.poisson(faint_factor * warm_fraction * npix); img.ravel()[rng.integers(0, npix, nf)] += np.exp(rng.uniform(np.log(8), np.log(60), nf))   # fainter ones
    nev = rng.poisson(cr_fraction * npix / 4.0); y0 = rng.integers(0, nrow, nev); x0 = rng.integers(0, ncol, nev); ang = rng.uniform(0, np.pi, nev); length = 1 + rng.geometric(1 / 3.0, nev)
    for step in range(int(length.max())):
        on = length > step; yy = np.clip(np.rint(y0 + step * np.sin(ang)).astype(int), 0, nrow - 1)[on]; xx = np.clip(np.rint(x0 + step * np.cos(ang)).astype(int), 0, ncol - 1)[on]
        img[yy, xx] += rng.lognormal(np.log(300.0), 1.0, on.sum())
    img = rng.poisson(np.clip(np.nan_to_num(img), 0, 2e5)).astype(float)
    img = ac.add_cti(img, parallel_roe=roe, parallel_ccd=ccd, parallel_traps=traps, parallel_express=5, parallel_prune_frequency=0, verbosity=0)
    img = img + read_noise * rng.standard_normal(img.shape) + (measured_bg - dark)
    return np.round(img / gain) * gain

BANDS = ((0, 1), (1, 5), (5, 15), (15, 40), (40, 120))
def bands(st):
    """Coarse summary of a stack: charge in four ranges of the trail, as a fraction of the warm pixel, for every brightness and distance bin (112 numbers)."""
    f = st["trail"] / np.maximum(st["level"], 1)[..., None]; return np.stack([f[..., a:b].sum(-1) for a, b in BANDS], -1).ravel()
def pipeline(img, preset, start, bg_known=None):
    """The same steps as for the real frames: extract, stack, fit. Returns fitted densities, chi2/dof, the coarse summary and diagnostics."""
    P, TR, bg, sd = extract(img); st = stack(P, TR); rho, cov, chi = fit(st, bg if bg_known is None else bg_known, preset, start)
    return rho, chi, bands(st), dict(n=len(P), bg=bg, noise=sd, filled=int((st["n"] > 0).sum()))

def quadrants(f, gain=2.0):
    """Yields (amplifier, imaging area in electrons with the readout register at row 0) for the four amplifiers of a raw ACS/WFC frame."""
    from astropy.io import fits
    with fits.open(f) as h:
        for ext, amps, flip in ((4, "AB", True), (1, "CD", False)):
            raw = h[ext].data.astype(np.float32)
            for amp, cols, pre in ((amps[0], slice(24, 2072), slice(2, 22)), (amps[1], slice(2072, 4120), slice(4122, 4142))):
                img = (raw[:, cols] - np.median(raw[:, pre])) * gain; img = img[::-1] if flip else img
                yield amp, img[:2048]
