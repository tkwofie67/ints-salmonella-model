# Treatment, carriage and control in a model of invasive non-typhoidal *Salmonella* (iNTS) disease

Code, results and manuscript for the paper by Clifford Kwofie, Theophilus Kwofie and Agnes Adom-Konadu.
The manuscript is a draft and has not been peer reviewed.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | The three scripts behind the numerical results in the paper |
| `results/` | Their saved output (`results.json`, `extensions.json`, `hopf.json`) |
| `paper/` | Manuscript source and PDF. The figures are drawn inside the `.tex` file |
| `earlier-checks/` | Checks of the model in the earlier draft. They use different equations and are not used in the current paper |

| Script | What it computes | Run time |
|---|---|---|
| `ints.py` | Model, basic reproduction number, equilibria, treatment threshold, ten-year programmes, sensitivity analysis | seconds |
| `extensions.py` | Limited treatment capacity and backward bifurcation, trajectories, seasonality, uncertainty over 1,000 parameter sets, robustness checks | about 1.5 minutes |
| `hopf.py` | Fold and Hopf curves and sustained cycles when treatment capacity is limited | seconds |

## Running the code

Python 3 is needed. The saved results were reproduced with Python 3.13, NumPy 2.5.3 and SciPy 1.18.1.

```
pip install -r requirements.txt
cd code
python3 ints.py
python3 extensions.py
python3 hopf.py
```

Each script writes its `.json` file to the folder it is run from. `extensions.py` and `hopf.py` import
the scripts listed before them, so keep the three together.

To run the earlier checks, use `cd earlier-checks` and then `python3 global_stability_checks.py`.

## Data

No new data were collected. Parameter sources are listed in the paper. The baseline reproduction number,
the environmental share of transmission, the infectiousness of carriers and the treatment capacities are
assumed values, not estimates.
