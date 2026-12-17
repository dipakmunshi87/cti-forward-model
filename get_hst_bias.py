from astroquery.mast import Observations
from astropy.io import fits
import numpy as np, glob, json, os

def levels(f):
    """Median of the imaging area minus median of the prescan, in electrons, for the four amplifiers (and four row bands)."""
    out = {}
    with fits.open(f) as h:
        gain = float(h[0].header.get("CCDGAIN", 2.0))
        for ext, amps in ((4, "AB"), (1, "CD")):
            raw = h[ext].data.astype(float)
            if raw.shape != (2068, 4144): return None
            rows = slice(20, 2068) if ext == 4 else slice(0, 2048)
            for amp, cols, pre in ((amps[0], slice(24, 2072), slice(2, 22)), (amps[1], slice(2072, 4120), slice(4122, 4142))):
                img = (raw[rows, cols] - np.median(raw[:, pre])) * gain
                out[amp] = {"median": float(np.median(img)), "mean_clipped": float(img[np.abs(img - np.median(img)) < 30].mean()),
                            "bands": [float(np.median(img[i:i + 512])) for i in range(0, 2048, 512)]}
        out["gain"] = gain; out["exptime"] = float(h[0].header["EXPTIME"]); out["mjd"] = float(h[0].header["EXPSTART"])
    return out

res = {}
for f in sorted(glob.glob("hst_data/mastDownload/HST/*/*_raw.fits")):
    name = os.path.basename(f)[:9]; hd = fits.getheader(f)
    if hd.get("TARGNAME") != "DARK": continue
    mjd = float(hd["EXPSTART"]); dark = levels(f)
    obs = Observations.query_criteria(obs_collection="HST", instrument_name="ACS/WFC", target_name="BIAS", t_min=[mjd - 4, mjd + 4])
    if len(obs) == 0:
        print(name, "no bias frames found within 4 days"); res[name] = {"dark": dark, "bias": None}; continue
    obs = obs[np.argsort(np.abs(np.array(obs["t_min"], float) - mjd))][:3]
    bias = None
    for o in obs:
        prod = Observations.filter_products(Observations.get_product_list(o), productSubGroupDescription="RAW")
        if len(prod) == 0: continue
        man = Observations.download_products(prod[:1], download_dir="hst_data")
        b = levels(str(man["Local Path"][0]))
        if b is not None and abs(b["gain"] - dark["gain"]) < 0.01 and b["exptime"] < 1:
            bias = b; bias["file"] = os.path.basename(str(man["Local Path"][0])); break
    res[name] = {"dark": dark, "bias": bias}
    if bias: print(name, "true background (electrons):", {a: round(dark[a]["median"] - bias[a]["median"], 1) for a in "ABCD"}, "| bias frame", bias["file"], "days apart", round(bias["mjd"] - mjd, 2))
    else: print(name, "no usable full-frame bias found")
json.dump(res, open("hst_data/bias_levels.json", "w"), indent=1)
print("saved hst_data/bias_levels.json with", len(res), "frames")
