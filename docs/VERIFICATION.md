# Verification record

The local Windows CPU run completed in 462 seconds. It audited all 133,885 source rows and sampled 14,000 rows for the benchmark. The structure filter removed 205 unsupported or invalid records and 2 duplicate canonical structures. The 13,793 remaining molecules covered 388 formula groups.

| Partition | Molecules | Formula groups |
|---|---:|---:|
| Training | 9,534 | 232 |
| Validation | 2,163 | 78 |
| Test | 2,096 | 78 |

The validation-selected Extra Trees regressor scored 0.4635 eV test RMSE, 0.3411 eV MAE and 0.8754 R². The mean baseline scored 1.3265 eV test RMSE. The validation-selected RBF SVM scored 0.9402 test F1, 0.9327 accuracy and 0.9798 ROC-AUC. The class cutoff was 6.8382 eV, computed once from the training median.

- Twelve Python checks passed. Coverage includes formula isolation, exact dataset checksum, validation ranking, feature invariance, direct comparison with the saved inference model, invalid inputs, thresholds, history and exports.
- JavaScript syntax and Python compilation checks passed.
- Browser verification covered all eight views, a held-out example using all models, the reference gap and error, persistence in SQLite, classification charts, and switching the cluster explorer to DBSCAN.
- The final run produced finite metrics for all 17 classifiers and 14 regressors. Some bounded kernel fits and the MLP regressor reached their iteration limits. The fixed-fit comparisons include these runs. The test suite emitted a dependency deprecation warning.

One browser demonstration prediction remains in the app history. Automated tests use a temporary database. The app was verified locally on this machine. Cross-dataset predictive performance, independent chemical measurements, deployment, and timing on other computers were outside this verification.

## Reference dashboard update

The [StormVault reference](https://stormvault-ml.vercel.app/) supplied the comparison layout and analysis checklist. ORBITAL now has validation metric ranking, a model radar, five training-only formula-grouped folds, sortable leaderboards, regression diagnostics, cluster sizes and a Ward dendrogram, and PCA variance, projection, and loadings. The weather map has a molecular counterpart in the rotatable RDKit conformer viewer.

The completed comparison run took 115.9 seconds. Five grouped folds had zero formula overlap and a mean binary F1 of 0.8977 on a 4,000-molecule training sample. PCA needed 118 of 144 inputs' components for at least 95% explained training variance. Histogram Gradient Boosting led the eight three-band models on validation. It scored **0.8360 macro F1**, **83.97% accuracy**, and **0.9518 macro one-versus-rest ROC-AUC** on 2,096 held-out molecules. The training-only tercile cutoffs were 6.1933 and 7.4995 eV.

All 14 Python tests and three JavaScript syntax checks passed. The browser checks covered live band probabilities, sortable results, validation metrics, radar selection, five-fold audit, PCA loadings, feature rankings, the dendrogram, and keyboard rotation of a generated conformer. The 3D viewer depicts generated geometry for exploration. The models continue to use 2D structure inputs.
