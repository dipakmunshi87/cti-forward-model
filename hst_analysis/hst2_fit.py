"""HST step 2. Stack the warm-pixel trails and fit trap densities with ArCTIC, for each date and each amplifier.
The release times, well-fill power and readout settings are those of ArCTIC's own HST/ACS model for the date; only the three
trap densities are fitted. Output: stacks.npz, fits.json."""
import sys, os, json, time, ctypes, numpy as np
_gsl = "/home/claude/work/arctic_src/gsl/lib/"
if os.path.exists(_gsl):
    for _l in ("libgslcblas.so", "libgsl.so"): ctypes.CDLL(_gsl + _l, mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, "/home/claude/work/arctic_src/arctic/python")
import arcticpy as ac
from scipy.optimize import least_squares
D = np.load("warm_pixels.npz"); META = json.load(open("frames.json")); NF = len(META)
P = D["profile"]; V = P[:, 5]; FR, AMP, TR = D["frame"], D["amp"], D["transfers"]
LEV = np.array([100, 200, 400, 800, 1600, 3200, 6400, 12800.0]); TB = np.array([1, 513, 1025, 1537, 2049]); NL, NT, NK = len(LEV) - 1, len(TB) - 1, 40
def cmean(x):
    """Sigma-clipped mean of each column and its standard error."""
    m = np.median(x, 0); s = 1.4826 * np.median(np.abs(x - m), 0) + 1e-6
    for _ in range(3):
        keep = np.abs(x - m) < 3 * s; n = keep.sum(0); m = (x * keep).sum(0) / n; s = np.sqrt((((x - m) ** 2) * keep).sum(0) / n) + 1e-6
    return m, s / np.sqrt(n)
def stack(sel):
    """Stacked trails for the selected warm pixels: arrays over (brightness bin, distance bin)."""
    out = dict(trail=np.zeros((NL, NT, NK)), err=np.full((NL, NT, NK), np.inf), level=np.zeros((NL, NT)), transfers=np.zeros((NL, NT)), n=np.zeros((NL, NT), int))
    idx = np.nonzero(sel)[0]; v = V[idx]; t = TR[idx]; il = np.digitize(v, LEV) - 1; it = np.digitize(t, TB) - 1
    for a in range(NL):
        for b in range(NT):
            k = idx[(il == a) & (it == b)]
            if len(k) < 50: continue
            m, e = cmean(P[k]); zero = m[:4].mean()                       # the same statistic on the pixels ahead of the warm pixel sets the zero point
            out["trail"][a, b] = m[6:6 + NK] - zero; out["err"][a, b] = np.hypot(e[6:6 + NK], e[:4].mean() / 2); out["level"][a, b] = V[k].mean(); out["transfers"][a, b] = TR[k].mean(); out["n"][a, b] = len(k)
    return out
LEAD = 80
def model(rho, st, bg, preset):
    """ArCTIC trails (as a fraction of the trailed warm pixel) for every brightness and distance bin of a stack."""
    roe, ccd, traps0 = preset; traps = [ac.TrapInstantCapture(density=float(r), release_timescale=t.release_timescale) for r, t in zip(rho, traps0)]
    out = np.zeros((NL, NT, NK))
    for b in range(NT):
        ok = st["n"][:, b] > 0
        if not ok.any(): continue
        lev = st["level"][ok, b] + 1.3 * st["trail"][ok, b].sum(1)       # charge before readout: warm pixel plus its trail (with an allowance for the part beyond 40 pixels)
        im = np.full((LEAD + 1 + NK, ok.sum()), bg); im[LEAD] += lev
        o = ac.add_cti(im, parallel_roe=roe, parallel_ccd=ccd, parallel_traps=traps, parallel_express=5, parallel_window_offset=int(max(st["transfers"][ok, b].mean() - LEAD, 0)),
                       parallel_prune_frequency=0, verbosity=0) - bg
        out[ok, b] = (o[LEAD + 1:] / o[LEAD]).T
    return out
def fit(st, bg, preset, start):
    obs = st["trail"] / np.maximum(st["level"], 1)[..., None]; err = st["err"] / np.maximum(st["level"], 1)[..., None]; good = np.isfinite(err)
    fun = lambda th: ((obs - model(np.exp(th), st, bg, preset)) / err)[good]
    f = least_squares(fun, np.log(start), x_scale=0.05, diff_step=2e-3); chi2 = 2 * f.cost; dof = good.sum() - 3
    cov = np.linalg.inv(f.jac.T @ f.jac) * max(chi2 / dof, 1.0)           # errors inflated when the model does not fit to within the noise
    return np.exp(f.x), cov, chi2 / dof, model(np.exp(f.x), st, bg, preset)
LAUNCH_MJD = 52334.5
OUT = dict(frames=[], amplifiers="ABCD"); STACKS = {}; t0 = time.time()
for i, m in enumerate(META):
    jd = m["mjd"] + 2400000.5; roe, ccd, traps0, *_ = ac.CTI_model_for_HST_ACS(jd); preset = (roe, ccd, traps0); shipped = np.array([t.density for t in traps0])
    bg_img = float(np.mean(m["background"])); bg_low = float(np.mean(np.array(m["background"]) - np.array(m["overscan"])))
    st = stack(FR == i); rho, cov, chi, mod = fit(st, bg_img, preset, shipped); rho_low, cov_low, chi_low, _ = fit(st, max(bg_low, 0.5), preset, shipped)
    rec = dict(date=m["date"], mjd=m["mjd"], days_since_launch=m["mjd"] - LAUNCH_MJD, shipped_model=shipped.tolist(), background=bg_img, background_low=bg_low,
               all=dict(rho=rho.tolist(), cov=cov.tolist(), chi2_dof=chi, total=float(rho.sum()), total_sd=float(np.sqrt(cov.sum() * 0 + (rho @ cov @ rho)))),
               all_low_background=dict(rho=rho_low.tolist(), chi2_dof=chi_low, total=float(rho_low.sum())), amps=[])
    STACKS[f"trail_{i}"] = st["trail"]; STACKS[f"err_{i}"] = st["err"]; STACKS[f"level_{i}"] = st["level"]; STACKS[f"transfers_{i}"] = st["transfers"]; STACKS[f"model_{i}"] = mod; STACKS[f"n_{i}"] = st["n"]
    for a in range(4):
        sa = stack((FR == i) & (AMP == a)); ra, ca, xa, _ = fit(sa, float(m["background"][a]), preset, rho)
        rec["amps"].append(dict(rho=ra.tolist(), cov=ca.tolist(), chi2_dof=xa, total=float(ra.sum()), total_sd=float(np.sqrt(ra @ ca @ ra))))
    OUT["frames"].append(rec)
    print(m["date"], "shipped total", round(shipped.sum(), 3), "| fit", np.round(rho, 3), "total", round(rho.sum(), 3), "+/-", round(rec["all"]["total_sd"], 3), "chi2/dof", round(chi, 1),
          "| low-bg total", round(rho_low.sum(), 3), "chi2/dof", round(chi_low, 1), "| amps", [round(x["total"], 3) for x in rec["amps"]], f"[{time.time() - t0:.0f} s]", flush=True)
json.dump(OUT, open("fits.json", "w"), indent=1); np.savez_compressed("stacks.npz", **STACKS)
