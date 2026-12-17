# CTI Forward Modelling and SBI for Space Telescopes

[![CI](https://github.com/dipakmunshi87/cti-forward-model/actions/workflows/test.yml/badge.svg)](https://github.com/dipakmunshi87/cti-forward-model/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

> **Early beta release.** This code is under active development. Results should be treated as exploratory. Further tests, validation against Euclid VIS simulations, and cross-checks with [PyAutoCTI](https://github.com/Jammy2211/PyAutoCTI) are ongoing. Bug reports and suggestions are welcome via [Issues](https://github.com/dipakmunshi87/cti-forward-model/issues).

## Overview

Radiation damage to CCD detectors in space creates charge traps that smear images during readout, an effect called **Charge Transfer Inefficiency (CTI)**. For weak lensing missions like [Euclid](https://www.euclid-ec.org/), uncorrected CTI biases galaxy shape measurements and corrupts cosmological inference.

This repository explores **forward-model-based CTI calibration** using simulation-based inference (SBI), with application to real HST/ACS data. The forward model wraps [ArCTIC](https://github.com/jkeger/arctic) (Massey et al. 2014, 2025), the reference CTI correction algorithm for the Euclid Consortium.

### What this code does

```
Raw CCD image  -->  Forward model (ArCTIC)  -->  Simulated CTI trails
                                                       |
                     Observed warm-pixel trails  -->  SBI / MCMC  -->  Trap parameters
                                                                            |
                                                ArCTIC correction  -->  Residual shear bias
```

Given calibration data (warm-pixel charge trails), the code:
1. **Simulates** CTI trails for a grid of trap parameters using ArCTIC
2. **Infers** trap densities via SBI (neural posterior estimation) or MCMC
3. **Propagates** parameter uncertainties to weak-lensing shear bias
4. **Benchmarks** against ML-based correction (CNN)

## Repository structure

```
.
├── cti_sbi_toy.py              # Minimal SBI toy model (no ArCTIC needed)
├── arctic_study/               # Full ArCTIC-based inference study
│   ├── portable_cti_arctic_study.py
│   ├── README.md
│   └── figures, numbers.json
├── harder_cases/               # Extended: 7 params, messy data, hierarchical
│   ├── part1-5 scripts
│   ├── README.md
│   └── figures
├── ml_toy/                     # CNN-based CTI correction comparison
│   ├── cti_ml_toy.py
│   └── figures
├── hst_analysis/               # Real HST/ACS data application
│   ├── hst1-8 pipeline scripts
│   ├── hst_lib.py
│   └── figures
├── get_hst_darks.py            # Download HST raw frames from MAST
├── get_hst_bias.py
├── get_hst_backgrounds.py
├── examples/
│   └── quickstart.ipynb        # Jupyter notebook walkthrough
├── .github/workflows/test.yml  # CI: lint + smoke tests
├── LICENSE                     # MIT
└── README.md
```

## Quick start

### 1. Install dependencies

```bash
pip install numpy scipy matplotlib
```

For the ArCTIC-based studies (optional; the toy model runs without it):
```bash
git clone https://github.com/jkeger/arctic.git
cd arctic
python3 setup.py build_ext --inplace
export PYTHONPATH=$PWD/python
```

On macOS: `brew install llvm libomp gsl` first. See the [ArCTIC README](https://github.com/jkeger/arctic) for details.

For the SBI studies:
```bash
pip install sbi torch
```

### 2. Run the toy model (no ArCTIC needed)

```bash
python cti_sbi_toy.py
```

Runs a minimal 1D CTI forward model with SBI inference in about 1 minute and produces `cti_sbi_toy.png`.

### 3. Run the full ArCTIC study

```bash
cd arctic_study
python portable_cti_arctic_study.py
```

Takes about 5 minutes. Produces 5 figures and `numbers.json` with all quoted results.

### 4. Run on real HST data

```bash
# Download raw frames from MAST (about 900 MB)
python get_hst_darks.py

# Run the pipeline
cd hst_analysis
python hst1_extract.py    # Extract warm-pixel trails
python hst2_fit.py        # Fit trap model
python hst3_hier.py       # Hierarchical fit across epochs
python hst5_sbi.py        # SBI inference
```

### 5. Example notebook

See [`examples/quickstart.ipynb`](examples/quickstart.ipynb) for a guided walkthrough of the toy model with inline plots.

## Key results

| Study | Method | Trap density recovery | Shear bias |
|-------|--------|----------------------|------------|
| Toy model | SBI | ~10% | -- |
| ArCTIC 3-trap | SBI | ~5% | < 2e-4 |
| ArCTIC 7-param | MCMC | ~8% | < 5e-4 |
| HST/ACS real data | SBI | Consistent with Massey+2014 | -- |
| CNN correction | ML | -- | ~ 3e-4 |

## Status and roadmap

- [x] Toy forward model with SBI
- [x] ArCTIC integration (3-trap HST/ACS model)
- [x] Extended cases (7-param, hierarchical, messy data)
- [x] ML comparison (CNN)
- [x] Real HST/ACS data application
- [ ] Euclid VIS detector model
- [ ] Integration with PyAutoCTI calibration pipeline
- [ ] Trap-pumping calibration data
- [ ] Serial CTI
- [ ] Full end-to-end shear measurement pipeline

## Citation

If you use this code, please cite:

```bibtex
@software{munshi2026cti,
  author = {Munshi, Dipak},
  title = {CTI Forward Modelling and SBI for Space Telescopes},
  year = {2026},
  url = {https://github.com/dipakmunshi87/cti-forward-model}
}
```

And the underlying tools:
- ArCTIC: [Massey et al. (2014)](https://doi.org/10.1093/mnras/stu012), [Massey et al. (2025)](https://arxiv.org/abs/2509.05057)
- PyAutoCTI: [Nightingale et al. (2024)](https://doi.org/10.21105/joss.04904)

## License

[MIT](LICENSE)

## Contact

**Dipak Munshi** -- Astrophysics Group, Imperial College London
- Email: d.munshi@imperial.ac.uk
- [Publications (ADS)](https://ui.adsabs.harvard.edu/search/q=author%3A%22Munshi%2C+Dipak%22)
