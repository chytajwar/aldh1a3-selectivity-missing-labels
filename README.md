# ALDH1A3 selectivity under missing labels

A multi-task Chemprop D-MPNN predicts five ALDH isoform activity labels from a SMILES string, to find ALDH1A3-selective compounds when some labels are missing. It uses 2,069 compounds from Yasgar et al. (doi:10.1021/acsptsci.5c00395) with scaffold-based 10-fold cross-validation, and selectivity is read from the five predicted probabilities. The experiments compare ways of handling untested labels and test a selectivity margin loss.

## Contents

```
code/
    pipeline.py                  shared code
    exp1_single_vs_multitask.ipynb
    exp2_label_handling.ipynb
    exp3_margin_loss.ipynb
    exp4_representation.ipynb
dataset/
    aldh_panel.csv
    reference_inhibitors.csv
README.md
requirements.txt
.gitignore
```

- `dataset/aldh_panel.csv`: 2,073 compounds assembled from Supporting Table S2 of Yasgar et al. and the confirmatory results published with it (Table S2 lists 2,075 of the 2,080 retested compounds; two metal complexes were not carried over). Four compounds fail RDKit sanitisation and are excluded at load time, which leaves 2,069.
- `dataset/reference_inhibitors.csv`: 27 published reference inhibitors (Supporting Table S1A of the same paper), used in Experiment 4 as an external activity set.
- `results/` does not ship with the repository. It is created next to `code/` when the notebooks run.

## Install

Python 3.11 or later.

```
pip install -r requirements.txt
pip install jupyterlab
```

`requirements.txt` pins Chemprop 2.3.1.

## Run

Start Jupyter from the `code/` folder, because the notebooks import `pipeline.py` from the current directory. Run the four notebooks from top to bottom, in order.

```
cd code
jupyter lab
```

The notebooks find the data through `../dataset` and write to `../results`. To use other locations, set `ALDH_DATA` (the panel file), `ALDH_RESULTS` (the results folder) or `ALDH_PROJECT_ROOT` before starting Jupyter.

Each fold is written to its results file as soon as it finishes, and a rerun skips folds already in the file. To redo an experiment from scratch, delete its folder in `results/`.

## The four experiments

| Notebook | Question | What it compares | Output in `results/` |
|---|---|---|---|
| `exp1_single_vs_multitask` | Does sharing one network across the five isoforms help? | One multi-task network against five single-task networks, same folds and settings, margin loss off | `exp1/`: per-fold results, full and report tables, figure |
| `exp2_label_handling` | How should untested ALDH1A3 measurements be treated? | Masked, treated as inactive, or dropped, at the natural 50 missing labels and with a further 10, 30 and 50 per cent hidden | `exp2/`: per-fold results, summary, significance and report tables, figures |
| `exp3_margin_loss` | Does a selectivity margin term in the loss help? | Margin weight lambda of 0, 0.1 and 1.0 (0 is the ablation), scored with selectivity metrics | `exp3/`: per-fold results, summary, significance and report tables |
| `exp4_representation` | Does a learned graph representation beat fingerprints? | Random forest on 2048-bit Morgan fingerprints against the single-task graph network, ALDH1A3 activity only; the 27 reference inhibitors are scored as an external set | `exp4/`: per-fold results, summary, significance, `exp4_external_reference_set.csv` |
