# Verify the project and inspect an example

## Install and check

From the repository root, use Python 3.12. A fresh virtual environment keeps the check independent of other projects.

```bash
python -m venv .venv
# macOS or Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The smoke test checks a small run for a populated results table and the model overview PNG.

## Example

Run `python Simulation.py --n-base-trials 12 --output-dir smoke-run` and inspect the output folders. The README links the full archived results.

The example is a simulation. Include the seed, trial count and exact output when reporting a numerical difference.

For the full workflow and project context, see the [README](../README.md).
