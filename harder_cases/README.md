# Harder CTI cases with ArCTIC in the loop

Follow-up to `../arctic_study`. Four scripts, each writes one figure and one `numbers_partN.json`.

| Script | What it does | Run time (2 CPU cores) |
|---|---|---|
| `part1_crosscheck.py` | Israel et al. (2015) Euclid baseline model in ArCTIC; compares parameter tolerances with the published ones | 15 s |
| `part2_seven_unknowns.py` (+ `part2_plot.py`) | Densities, release times and well-fill power all unknown | 4 min |
| `part3_messy_data.py` | Cosmic rays, faint sources, mixed brightness; conventional fits vs neural SBI vs ABC | 3.5 min |
| `part4_whole_detector.py` | 144 regions x 24 epochs; separate fits vs hierarchical model | 2 min |
| `part5_hierarchical.py` (+ `part5_plot.py`) | As Part 4 with a sudden step in the damage, a check of the error bars and a forecast | 2 min |

`cti_common.py` holds the shared set-up (detector, galaxy, ellipticity, warm-pixel trails). It needs `arcticpy`, `numpy`,
`scipy`, `matplotlib`. See `../arctic_study/README.md` for how ArCTIC was installed. Run each script from this folder:

    python part1_crosscheck.py

The first lines of `cti_common.py` look for the ArCTIC build and a figure-style helper at paths that exist only on the
machine used here; elsewhere they are skipped and plain matplotlib settings are used.

`cti_harder_cases_note.pdf` describes what was done and found. Simulated data only; please read its "Limits" section.
