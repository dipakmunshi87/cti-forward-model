"""HST step 1. Find warm pixels and their trails in raw ACS/WFC dark frames.
Input: *_raw.fits (full-frame WFC darks). Output: warm_pixels.npz with, for every isolated warm pixel, its frame, amplifier,
number of parallel transfers to the readout register, and the column profile from 5 pixels ahead to 40 pixels behind it
(electrons above the local background, which is taken row by row from the neighbouring columns)."""
import glob, os, json, sys, numpy as np
from astropy.io import fits
DATA = sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else "/mnt/user-data/uploads/Job_applications_2026/Durham_Euclid_Massey_2026-12/cti_toy/hst_data/mastDownload/HST"
FILES = sorted(glob.glob(DATA + "/*/*_raw.fits"), key=lambda f: fits.getval(f, "EXPSTART"))
AHEAD, BEHIND, GAIN, THRESH = 5, 40, 2.0, 60.0
def quadrants(f):
    """Yields (amplifier, image in electrons with the readout register at row 0, bias-subtracted) for the four amplifiers."""
    with fits.open(f) as h:
        for ext, amps, flip in ((4, "AB", True), (1, "CD", False)):          # WFC1 (amps A, B) is read out toward the top of the raw array, WFC2 (C, D) toward the bottom
            raw = h[ext].data.astype(np.float32)
            for amp, cols, pre in ((amps[0], slice(24, 2072), slice(2, 22)), (amps[1], slice(2072, 4120), slice(4122, 4142))):
                img = (raw[:, cols] - np.median(raw[:, pre])) * GAIN
                img = img[::-1] if flip else img
                yield amp, img[:2048], img[2048:]                           # imaging rows, virtual overscan rows
out = {k: [] for k in ("frame", "amp", "transfers", "column", "profile", "side")}; META = []
for i, f in enumerate(FILES):
    hd = fits.getheader(f); n_frame = 0; bgs = []; overscan = []; noise = []
    for a, (amp, img, osc) in enumerate(quadrants(f)):
        bg = float(np.median(img)); sd = 1.4826 * float(np.median(np.abs(img - bg))); bgs.append(bg); noise.append(sd); overscan.append(float(np.median(osc)))
        v = img - bg; lim = np.maximum(4 * sd, 0.05 * v)
        c = v > THRESH
        # isolated: brighter than every neighbour in the 3x3 box, with the two side neighbours and the three pixels on the register side at background
        core = c[2:-1, 1:-1].copy(); y0, x0 = 2, 1
        centre = v[2:-1, 1:-1]; l = lim[2:-1, 1:-1]
        for dy, dx in ((0, -1), (0, 1), (-1, -1), (-1, 0), (-1, 1), (-2, 0)):
            core &= v[2 + dy: v.shape[0] - 1 + dy, 1 + dx: v.shape[1] - 1 + dx] < l
        core &= v[3:, 1:-1] < centre
        ys, xs = np.nonzero(core); ys += y0; xs += x0
        ok = (ys >= AHEAD) & (ys < 2048 - BEHIND) & (xs >= 2) & (xs < img.shape[1] - 2); ys, xs = ys[ok], xs[ok]
        rows = ys[:, None] + np.arange(-AHEAD, BEHIND + 1)[None, :]
        col = img[rows, xs[:, None]]; nb = np.stack([img[rows, (xs + d)[:, None]] for d in (-2, -1, 1, 2)]); nb.sort(0)
        out["profile"].append((col - 0.5 * (nb[1] + nb[2])).astype(np.float32)); out["side"].append((nb[3] - nb[0]).max(1).astype(np.float32))
        out["frame"].append(np.full(len(ys), i, np.int16)); out["amp"].append(np.full(len(ys), a, np.int8)); out["transfers"].append((ys + 1).astype(np.int16)); out["column"].append(xs.astype(np.int16)); n_frame += len(ys)
    META.append(dict(file=os.path.basename(f), date=hd["DATE-OBS"], mjd=float(hd["EXPSTART"]), exptime=float(hd["EXPTIME"]), background=bgs, noise=noise, overscan=overscan, warm_pixels=n_frame))
    print(META[-1]["file"][:9], META[-1]["date"], "bg", np.round(bgs, 1), "noise", np.round(noise, 1), "overscan", np.round(overscan, 1), "warm pixels", n_frame)
np.savez_compressed("warm_pixels.npz", **{k: np.concatenate(v) for k, v in out.items()}); json.dump(META, open("frames.json", "w"), indent=1)
print("total", sum(m["warm_pixels"] for m in META))
