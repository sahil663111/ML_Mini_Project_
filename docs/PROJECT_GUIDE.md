# Seven-minute examiner walkthrough

1. **0:00–0:50** · Open Overview. Explain the target as the energy difference between the lowest unoccupied and highest occupied molecular orbitals. The target values are QM9 references converted from Hartree to eV.
2. **0:50–2:10** · Open Molecule studio. Run a held-out example, compare the predicted gap with the reference, then load another formula. Point out the model comparison and the nearest development fingerprint.
3. **2:10–3:40** · Open Model arena. Compare the selected regressor against the mean baseline, and show actual vs predicted and the residual distribution. In Comparison lab, switch between metric ranks, radar, five grouped folds, and the three-band confusion matrix.
4. **3:40–4:35** · Open Data atlas and explain the benchmark sample relative to the full audited CSV. Open Methodology and show the molecular formula split manifest.
5. **4:35–5:30** · Switch clustering from K-means to DBSCAN. Discuss PCA, noise and why descriptor-based clusters can have weak agreement with the gap labels.
6. **5:30–6:30** · Open Feature lab. Compare the selectors and explain permutation importance. Show the PCA curve and PC1/PC2 loadings. Rotate a molecule in the 3D viewer and explain that the coordinates are generated for illustration.
7. **6:30–7:00** · Show the prediction history and export the results. End with the distinction between benchmark predictions and an independently calculated or measured property value.

## Viva questions

**Why exclude HOMO and LUMO?** The target gap is their difference. Using both as predictors would make evaluation of a SMILES-only prediction task meaningless.

**Why group by formula?** Holding structures with the same elemental formula together prevents the benchmark from testing against the same formula it saw during training. Related scaffolds can still cross the split.

**What is the classifier’s positive class?** A reference gap at or below the train-set median. The median is fixed before evaluating validation and test data.

**How are the three gap bands defined?** They are separate classes defined by the two training-set terciles. The model is ranked by macro F1, giving the three classes equal weight.

**Why does changing the probability threshold leave SVM decisions alone?** The displayed SVM values are decision margins and use their native boundary. Threshold-adjustable outputs are the probability estimates supplied by other models.

**Why can the regressor and classifier disagree?** They optimize different losses and learn independently. One estimates a continuous property and the other learns a binary decision.

**Why can a low cluster silhouette still be worth reporting?** It describes overlap in the chosen descriptor space. The observed gap classes were not used to fit clusters, so alignment is an analysis result rather than a training objective.

**Why sample a larger dataset?** Exact kernel SVM and some clustering methods get more expensive as the sample grows. A shared, fixed CPU benchmark makes the results comparable and repeatable across configurations.
