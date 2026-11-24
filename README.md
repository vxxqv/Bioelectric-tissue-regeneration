# Bioelectric tissue regeneration

[Project overview and example output](https://vxxqv.github.io/#bioelectric-tissue-regeneration)

The simulation asks whether a sequence of noisy voltage observations can recover a hidden target pattern and distinguish restoration from an alternate morphology. The saved figures and tables document synthetic experiments, ablations, and robustness checks.

Start with [the model overview](figures/figure1_model_overview.png) and [the results tables](results/). The Python entry point is [Simulation.py](Simulation.py). Run `python Simulation.py --help` to see the available options after installing [the requirements](requirements.txt).

## Install

From the repository root, run `python -m pip install -r requirements.txt`. Use `python Simulation.py --help` to inspect the options before choosing an output folder.

## License

The [MIT License](LICENSE) covers simulation code and its software documentation.
