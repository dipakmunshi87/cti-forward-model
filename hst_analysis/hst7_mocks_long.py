"""HST step 7. Mock frames for the 120-pixel analysis, with the background treated as known (as it now is for the real frames, from
bias frames taken alongside each dark). Output: mocks_long.npz."""
import time, json, numpy as np
from hst_lib import *
L = np.load("long.npz"); v = L["v_pool"]; META = json.load(open("long.json")); m = META[-1]
roe, ccd, traps0, *_ = ac.CTI_model_for_HST_ACS(m["mjd"] + 2400000.5); preset = (roe, ccd, traps0); shipped = np.array([t.density for t in traps0])
rng = np.random.default_rng(2027); N = 400
LO, HI = np.log([0.10, 0.30, 0.05]), np.log([0.60, 1.50, 1.50])
TH, NU, SF, SB, CH, NW, SD = [], [], [], [], [], [], []; t0 = time.time()
for k in range(N):
    th = LO + (HI - LO) * rng.random(3)
    nu = dict(dark=rng.uniform(6, 12.5), read_noise=rng.uniform(4.5, 8), cr_fraction=rng.uniform(0.01, 0.05), faint_factor=rng.uniform(1, 8), warm_fraction=rng.uniform(0.010, 0.014))
    img = mock_frame(np.exp(th), preset, rng, v, nu["warm_fraction"], ncol=2048, dark=nu["dark"], measured_bg=nu["dark"], read_noise=nu["read_noise"], cr_fraction=nu["cr_fraction"], faint_factor=nu["faint_factor"])
    rho, chi, bd, dg = pipeline(img, preset, shipped, bg_known=nu["dark"] + 0.3 * rng.standard_normal())
    TH.append(th); NU.append(list(nu.values())); SF.append(np.log(rho)); SB.append(bd); CH.append(chi); NW.append(dg["n"]); SD.append(dg["noise"])
    if k % 40 == 0: print(k, f"{time.time() - t0:.0f} s", np.round(np.exp(th), 3), "->", np.round(rho, 3), "chi2/dof", round(chi, 1), "n", dg["n"], "noise", round(dg["noise"], 1), flush=True)
np.savez("mocks_long.npz", theta=np.array(TH), nuisance=np.array(NU), nuisance_names=np.array(list(nu.keys())), fit=np.array(SF), bands=np.array(SB), chi2=np.array(CH), n_warm=np.array(NW), noise=np.array(SD), lo=LO, hi=HI)
print("done", N, "mocks in", round(time.time() - t0), "s; noise values", np.unique(np.round(SD, 1), return_counts=True))
