from astroquery.mast import Observations
from astropy.io import fits
import numpy as np, glob, json, os
ids = ["jbanhsy4q","jbbgqhw3q","jbbnejceq","jbbobmf7q","jbmnercoq","jbmtdskpq",
       "jbmvcnd3q","jbvqbsdfq","jbvvfucpq","jbvyeisdq","jbw2eirfq","jc5dddelq"]
obs = Observations.query_criteria(obs_collection="HST", obs_id=ids)
print(len(obs), "observations found")
allp = Observations.get_product_list(obs)
print("product types available:", sorted(set(str(x) for x in allp["productSubGroupDescription"])))
prod = Observations.filter_products(allp, productSubGroupDescription="FLT")
print(len(prod), "FLT files to download")
if len(prod) > 0:
    Observations.download_products(prod, download_dir="hst_data")
out = {}
for f in sorted(glob.glob("hst_data/mastDownload/HST/*/*_flt.fits")):
    with fits.open(f) as h:
        rec = {"units": str(h[1].header.get("BUNIT")), "exptime": float(h[0].header["EXPTIME"]),
               "darkcorr": str(h[0].header.get("DARKCORR")), "flshcorr": str(h[0].header.get("FLSHCORR")),
               "pctecorr": str(h[0].header.get("PCTECORR")), "biasfile": str(h[0].header.get("BIASFILE"))}
        for ext, amps in ((4, "AB"), (1, "CD")):
            d = h[ext].data
            for amp, cols in ((amps[0], slice(0, 2048)), (amps[1], slice(2048, 4096))):
                q = d[:, cols]
                rec[amp] = {"median": float(np.median(q)), "p25": float(np.percentile(q, 25)), "p75": float(np.percentile(q, 75)),
                            "row_bands": [float(np.median(q[i:i + 512])) for i in range(0, 2048, 512)]}
    out[os.path.basename(f)[:9]] = rec
    print(os.path.basename(f)[:9], {a: round(rec[a]["median"], 2) for a in "ABCD"}, rec["units"])
json.dump(out, open("hst_data/flt_backgrounds.json", "w"), indent=1)
print("saved hst_data/flt_backgrounds.json with", len(out), "frames")
