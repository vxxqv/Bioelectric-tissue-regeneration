# Bioelectric tissue regeneration

[![Repository checks](https://github.com/vxxqv/Bioelectric-tissue-regeneration/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/vxxqv/Bioelectric-tissue-regeneration/actions/workflows/ci.yml)

[Verification and examples](docs/verification.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

[Project overview and example output](https://vxxqv.github.io/#bioelectric-tissue-regeneration)

The simulation asks whether a sequence of noisy voltage observations can recover a hidden target pattern and distinguish restoration from an alternate morphology. The saved figures and tables document synthetic experiments, ablations, and robustness checks.

Start with [the model overview](figures/figure1_model_overview.png) and [the results tables](results/). The Python entry point is [Simulation.py](Simulation.py). Run `python Simulation.py --help` to see the available options after installing [the requirements](requirements.txt).

## Install and run a small example

From the repository root, install the pinned dependencies. Use a separate output directory so the example keeps the repository's reference outputs available for comparison.

```bash
python -m pip install -r requirements.txt
python Simulation.py --n-base-trials 12 --output-dir smoke-run
```

## Example output

- `smoke-run/figures/` contains five PNGs, including the model overview, example reconstruction, and noise robustness plots.
- `smoke-run/results/` contains numerical tables and JSON summaries for the small run.

The 12-trial example is a quick check that the workflow runs. The [saved results](results/) are the reference for the full experiments. Run `python Simulation.py --help` to see the options for the output path, trial count, and seed.

## License

The [MIT License](LICENSE) covers simulation code and its software documentation.
