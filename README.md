# ORBITAL · Molecular Intelligence Lab

ORBITAL is a standalone local app for predicting the HOMO–LUMO gap from molecular structure. It uses the public [n0w0f/qm9-csv dataset](https://huggingface.co/datasets/n0w0f/qm9-csv) at revision `7864259`, derived from the [QM9 study](https://doi.org/10.1038/sdata.2014.22).

## Run on Windows

Open PowerShell in `D:\Molecule_Lab` and run:

```powershell
.\start.ps1
```

Open [the app](http://localhost:8020) or [the API documentation](http://localhost:8020/docs). The start script can create a Python 3.12 environment, install dependencies, download the pinned CSV, and train models if required. With dependencies and artifacts already installed, the app runs offline.

To rerun experiments:

```powershell
.\.venv\Scripts\python.exe -m backend.download
.\.venv\Scripts\python.exe -m backend.train --sample 14000
.\.venv\Scripts\python.exe -m backend.comparisons
.\.venv\Scripts\python.exe -m pytest -q
npm run check
```

Restart the server after retraining. Node is only needed for the JavaScript syntax check. The validated configuration uses CPU and two native math threads. For quicker experimentation, `--sample 4000` is supported. Training overwrites the current model bundle and report.

## What to demo

- **Molecule studio** accepts SMILES, draws the 2D molecule, and runs the trained classifiers and regressors. Cycle through held-out examples to compare each prediction with its QM9 reference. The closest development-set fingerprint provides a similarity comparison.
- **Model arena** shows sortable tables for 17 binary classification and 14 regression configurations, actual-versus-predicted plots, residual distributions, ROC curves, confusion matrices, and CSV exports.
- **Comparison lab** ranks six validation metrics, compares up to six classifiers on a radar chart, and shows each of five formula-grouped CV folds. It also evaluates eight separately trained Low / Medium / High classifiers using macro metrics, one-versus-rest ROC curves and three-class confusion matrices.
- **Data atlas and cluster explorer** show the source audit, benchmark gap distribution, and five clustering methods with cluster sizes, PCA and a Ward dendrogram.
- **Feature lab** compares permutation importance, mutual information, target correlation, random forest Gini importance and L1 coefficients. It includes grouped feature selection, PCA compression, loadings, validation projection, and performance with and without PCA.
- **3D molecule explorer** rotates an RDKit-generated ETKDG conformer of any supported molecule. The visualized conformer is generated for exploration. QM9 reference properties and SMILES-based model inputs are separate.
- **Methodology and history** provide the split manifest, model protocol, configurable inference decisions and locally stored SQLite runs.

## Benchmark design

Regression targets the calculated HOMO–LUMO gap in eV. Classification assigns the positive class to gaps at or below the training median. The app audits the complete source CSV. A reproducibly selected subset is parsed, filtered to the supported molecular scope and deduplicated by canonical SMILES before fitting. Molecular formula is the split key. The approximate 60/20/20 proportions apply to formula groups, so row proportions can differ. Both transformations and model selection are fitted on development partitions. Final test metrics are computed after the validation ranking is fixed.

Predictors are 16 2D descriptors and 128 Morgan fingerprint bits. The polynomial variants use a small descriptor subset to control expansion size. HOMO and LUMO are withheld from training inputs because their difference is the target. Other quantum properties are withheld as well. Model selection uses validation F1 or RMSE. Cross-validation for the selected classifier is a post-selection stability diagnostic. Clustering is descriptive and uses a common bounded sample of 2D descriptors. Reference gap classes are attached after clustering.

The comparison bundle keeps the original tasks available and adds a separate multiclass task. The 33⅓ and 66⅔ percentiles of **training** gaps define the bands. The original formula split carries over to the expanded evaluation. Five-fold CV uses a reproducible 4,000-molecule sample of the training partition. The launcher rebuilds comparison artifacts when the split manifest changes.

The supported scope is neutral, closed-shell, connected molecules with at most nine heavy atoms, using C/H/N/O/F. The gap classifier uses a statistical cutoff, and model probabilities are uncalibrated. Formula grouping holds out exact formulas while similar molecular structures may span splits. The reference values are computed QM9 properties. Independent laboratory validation and broader chemical generalization are outside this benchmark.

## How the pieces fit

```text
Pinned QM9 CSV → RDKit features → formula groups → model benchmark
                      ↓                              ↓
                  split manifest               Joblib + JSON
                                                     ↓
Browser → FastAPI → structure parsing → inference and reporting
                         ↘ SQLite prediction history
```

The trained bundle, report and saved split manifest are in `artifacts/`. The artifacts are generated locally. Use `requirements-lock.txt` when reproducing the trained bundle. Load Joblib files only from trusted sources.

See [examiner walkthrough and viva notes](docs/PROJECT_GUIDE.md) and [verification record](docs/VERIFICATION.md).
