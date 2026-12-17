from astroquery.mast import Observations
import numpy as np
obs = Observations.query_criteria(obs_collection="HST", instrument_name="ACS/WFC",
                                  target_name="DARK", t_min=[55197, 56293])
obs = obs[obs["t_exptime"] > 900]
obs.sort("t_min")
print(len(obs), "long darks found")
pick = obs[np.linspace(0, len(obs) - 1, 12).astype(int)]
products = Observations.get_product_list(pick)
raw = Observations.filter_products(products, productSubGroupDescription="RAW")
print(len(raw), "raw files, about", round(raw["size"].sum() / 1e9, 2), "GB")
Observations.download_products(raw, download_dir="hst_data")
