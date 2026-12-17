"""HST step 6. As steps 1-2 with trails of 120 pixels (instead of 40): extract and stack per date and amplifier, frame by frame,
then fit with ArCTIC. Backgrounds from the calibrated (FLT) frames are used if flt_backgrounds.json is present. Output: long.npz, long.json."""
import glob, os, json, time, numpy as np
from astropy.io import fits
from hst_lib import *
DATA = "/mnt/user-data/uploads/Job_applications_2026/Durham_Euclid_Massey_2026-12/cti_toy/hst_data/mastDownload/HST"
FILES = sorted(glob.glob(DATA + "/*/*_raw.fits"), key=lambda f: fits.getval(f, "EXPSTART")); FLT = json.load(open("flt_backgrounds.json")) if os.path.exists("flt_backgrounds.json") else None
OUT = []; SAVE = {}; t0 = time.time(); vpool = []
for i, f in enumerate(FILES):
    hd = fits.getheader(f); name = os.path.basename(f)[:9]; roe, ccd, traps0, *_ = ac.CTI_model_for_HST_ACS(hd["EXPSTART"] + 2400000.5); preset = (roe, ccd, traps0); shipped = np.array([t.density for t in traps0])
    row = dict(file=name, date=hd["DATE-OBS"], mjd=float(hd["EXPSTART"]), shipped=shipped.tolist(), amps=[])
    for a, (amp, img) in enumerate(quadrants(f)):
        P, TR, bg, sd = extract(img); st = stack(P, TR); bg_use = FLT[name][amp]["median"] if FLT else bg
        rho, cov, chi = fit(st, max(bg_use, 0.5), preset, shipped)
        row["amps"].append(dict(amp=amp, n=int(len(P)), bg_raw=bg, bg_used=float(bg_use), noise=sd, raw=rho.tolist(), chi2_dof=float(chi), total=float(rho.sum())))
        for k in ("trail", "err", "level", "transfers", "n"): SAVE[f"{k}_{i}_{a}"] = st[k]
        if i == len(FILES) - 1: vpool.append(P[:, 5])
    OUT.append(row)
    print(row["date"], "published", round(shipped.sum(), 3), "| fit totals", [round(x["total"], 3) for x in row["amps"]], "| slow", [round(x["raw"][2], 3) for x in row["amps"]], "| chi2/dof", [round(x["chi2_dof"], 1) for x in row["amps"]],
          "| bg used", [round(x["bg_used"], 1) for x in row["amps"]], f"[{time.time() - t0:.0f} s]", flush=True)
v = np.concatenate(vpool); SAVE["v_pool"] = v[(v > 60) & (v < 60000)]
np.savez_compressed("long.npz", **SAVE); json.dump(OUT, open("long.json", "w"), indent=1)
tot = np.array([[x["total"] for x in r["amps"]] for r in OUT]); pub = np.array([np.sum(r["shipped"]) for r in OUT]); mix = np.mean([[np.array(x["raw"]) / x["total"] for x in r["amps"]] for r in OUT], (0, 1))
print("ratio to published", np.round(tot.mean(1) / pub, 3), "| mix", np.round(mix, 2), "| flt backgrounds used:", FLT is not None)
