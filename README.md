# CTI Forward Modelling and SBI for Space Telescopes

Exploratory studies of **Charge Transfer Inefficiency (CTI)** correction and calibration using forward models and simulation-based inference (SBI), with application to HST/ACS data.

**Author:** Dipak Munshi (Imperial College London)

## Overview

Radiation damage to CCD detectors in space creates charge traps that smear images during readout — an effect called CTI. For weak lensing missions like Euclid, uncorrected CTI biases galaxy shape measurements and corrupts cosmological inference. This repository contains:

1. **`cti_sbi_toy.py`** — A minimal forward model for CTI trails, fitted via SBI (neural posterior estimation).

2. **`arctic_study/`** — Full study using [ArCTIC](https://github.com/jkeger/arctic) (Massey et al. 2014, 2025) as the forward model. Infers trap densities from simulated warm-pixel trails and propagates uncertainties to weak lensing shear bias.

3. **`harder_cases/`** — Extended cases: 7-parameter fits, messy calibration data, whole-detector inference, and hierarchical modelling across multiple epochs.

4. **`ml_toy/`** — CNN-based CTI correction benchmarked against the forward-model approach, with shear bias comparison.

5. **`hst_analysis/`** — Application to real HST/ACS raw frames (26 exposures spanning 2002–2019). Extracts warm-pixel trails, fits trap models, and runs SBI on the real data.

## Key results

- SBI recovers trap densities to ~5% from warm-pixel trails, even with realistic noise.
- Residual shear bias after ArCTIC correction is < 2 × 10⁻⁴ for well-calibrated trap models.
- Hierarchical inference across epochs tracks radiation damage accumulation.
- The ML approach achieves comparable correction quality but without interpretable trap parameters.

## Requirements

- Python 3.9+, NumPy, SciPy, Matplotlib
- [ArCTIC](https://github.com/jkeger/arctic) (for `arctic_study/` and `harder_cases/`)
- [sbi](https://github.com/sbi-dev/sbi) (for SBI-based inference)
- astropy, astroquery (for `hst_analysis/`)

## Notes

- The `hst_data/` directory containing raw FITS files (~900 MB) is not included. Use `get_hst_darks.py`, `get_hst_bias.py` and `get_hst_backgrounds.py` to download from MAST.
- See the PDF notes in each subdirectory for detailed methodology and results.
- These are exploratory studies; see the caveats in each README.

## Related

- [ArCTIC](https://github.com/jkeger/arctic) — Algorithm for CTI Correction (Massey et al.)
- [PyAutoCTI](https://github.com/Jammy2211/PyAutoCTI) — Open-source CTI calibration (Nightingale et al. 2024)
