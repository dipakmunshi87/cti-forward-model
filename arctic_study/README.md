# CTI trap-parameter inference with ArCTIC in the loop

A small study for the Durham (Massey) application. Unlike the earlier toy, the forward model here is
**ArCTIC itself** (`arcticpy.add_cti`, `arcticpy.remove_cti`), with ArCTIC's own preset for HST/ACS
(`CTI_model_for_HST_ACS`, 2000 days after launch: three trap species).

## Files
- `portable_cti_arctic_study.py` : the whole study in one script. Needs `arcticpy`, `numpy`, `scipy`, `matplotlib`. Run this one.
- `cti_arctic_study.py` : the same study as it was run here (it also loads a figure-style helper that exists only on the machine used).
- `cti_arctic_study_note.pdf` : what was done and found, with the figures.
- `fig1_effect.png` ... `fig5_shear.png` : the figures.
- `numbers.json` : every number quoted in the note.

## To run it
    python portable_cti_arctic_study.py
About 5 minutes on two CPU cores. It writes the figures and `numbers.json` into the current folder.

## How ArCTIC was installed for this run (Linux, 11 December 2026)
    git clone https://github.com/jkeger/arctic.git          # commit 6f51535 (10 November 2026), arcticpy 2.7
    # GSL 2.8 was built from source (https://github.com/ampl/gsl, cmake) into $DIR_GSL
    cd arctic
    DIR_GSL=/path/to/gsl python3 setup.py build_ext --inplace
    export PYTHONPATH=$PWD/python  LD_LIBRARY_PATH=$DIR_GSL/lib
On a Mac the ArCTIC README suggests `brew install llvm libomp gsl` first.
`pip install arcticpy` from PyPI (version 2.6) tried to build an old numpy from source here and was abandoned.

## Simplifications (please read before quoting any number)
- Parallel CTI only; no serial register, no charge injection, no trap pumping.
- Release times and well-fill power are held fixed in the fits; only the three trap densities are free.
- Calibration data are simulated warm-pixel trails of five fixed brightnesses, each the average of 200 warm pixels,
  with Gaussian noise of Poisson-plus-read-noise size.
- ArCTIC `express=5` is used both to simulate and to fit, so the study is self-consistent, but `express=5`
  differs from `express=0` by a few per cent in the trails.
- Watermark pruning is switched off (`parallel_prune_frequency=0`). With the default value (20) the corrected
  ellipticity was not a smooth function of the trap density in this set-up, and `remove_cti` stopped converging after
  ten iterations. I have not established why; it may be a consequence of how I call the code.
- The detector is the HST/ACS preset, not Euclid VIS.
