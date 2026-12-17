# Contributing

This project is in early beta. Contributions, bug reports, and suggestions are welcome.

## Reporting issues

Please open a [GitHub Issue](https://github.com/dipakmunshi87/cti-forward-model/issues) with:
- A description of the problem or suggestion
- Steps to reproduce (for bugs)
- Your Python version and OS

## Code contributions

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-improvement`)
3. Make your changes
4. Run the smoke tests: `python cti_sbi_toy.py`
5. Commit and push
6. Open a Pull Request

## Style

- Follow PEP 8 (max line length 120)
- Add docstrings to new functions
- Keep scripts self-contained where possible

## Areas where help is especially welcome

- Euclid VIS detector model (replacing HST/ACS presets)
- Serial CTI implementation
- Integration with PyAutoCTI
- Trap-pumping calibration data support
- Additional SBI backends (e.g. normalising flows, SNPE-C)
