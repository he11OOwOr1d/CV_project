# Milestone 4 findings and presentation notes

The primary hypothesis is **H1: DenseNet-121 + ResNet-18 preserves most accuracy at lower cost**, from slide 8 of the supplied Milestones 2–3 PDF. H2 and H3 from slide 9 are separate secondary ablations. Use the new 98.28% five-fold reproduction as baseline, not the older 87.01% single-split result in the slides.

## Completed and pending experiments

| Experiment | Status | Measured outcome |
|---|---|---|
| H1: remove GoogLeNet | Complete, five folds, executed notebook | 98.43% ± 0.31% accuracy vs 98.28% ± 0.22%; 27.25% lower component training time |
| H2: 0/25/50/100% backbone modules trainable | Implementation and functional tests complete; new data training pending | No depth accuracy or speed conclusion yet |
| H3: five-view TTA | Complete, five folds, executed notebook using local MPS inference | 98.31% ± 0.45% vs 98.28% ± 0.22% same-device identity; mixed sensitivity/specificity trade-off; 4.93× measured transform/normalization/forward time |

All percentages in this report are five-fold means unless explicitly labeled pooled. SD is population fold SD, not a confidence interval. Baseline training was on one CUDA Tesla T4; new H3 inference was on the available local Apple MPS GPU. H3's control and TTA used the same MPS runtime/device, and timings must not be compared with Kaggle GPU timings as hardware-normalized claims.

## H1 — prediction, experiment, observation, interpretation

**Prediction from the PDF:** within roughly 1–2 percentage points of three-model accuracy, at approximately 33% lower training time.

**Controlled change:** remove GoogLeNet; keep the predeclared DenseNet-121 and ResNet-18 pair, the same splits, same model states, preprocessing, and training-based tanh fusion. No remaining model needs retraining to remove an independently trained base learner. Other pairs and single models are exploratory comparisons.

| Metric | Three models | Predeclared two models |
|---|---:|---:|
| Accuracy | 98.275% | 98.429% |
| Weighted F1 | 98.276% | 98.429% |
| Pneumonia recall | 98.760% | 98.877% |
| Specificity | 96.969% | 97.222% |
| Probability ROC-AUC | 99.730% | 99.737% |
| Sum of component training hours | 2.108 | 1.534 |

The accuracy-retention prediction is supported on these folds. Training-time savings are in the predicted direction, but **27.25%**, not the approximate **33%** expected. One of three models is not one third of compute because the architectures have different costs.

Across the 5,856 held-out image predictions, the pair corrected 18 baseline mistakes and introduced nine new ones, reducing errors from 101 to 92. The exact paired image-level McNemar p-value is 0.1221: do not claim a statistically significant accuracy improvement. A non-significant difference does not by itself prove equivalence or clinical noninferiority, either.

Every training-based fusion weight was equal (3.0463766238230594), so the weighted fusion was ordinary averaging in this run. The training-based metric weights cannot distinguish learners after all reach perfect training classification. A plausible explanation for the small two-model improvement is model redundancy plus some harmful GoogLeNet votes near decision boundaries. The corrected/regressed examples and error-overlap table support a trade-off explanation; they do not uniquely prove its cause.

**Presentation verdict:** the pair retains accuracy while reducing measured component training cost. Do not claim a measured end-to-end inference latency reduction; that was not directly benchmarked as a two-model pipeline.

## H2 — implementation and what remains

The notebook defines depth as the last 0/25/50/100% of parameter-bearing backbone leaf modules, with the classifier head always trainable. This must be stated on the slide: a module fraction and a parameter fraction differ substantially.

For example, at 25% of modules unfrozen, the actual unfrozen backbone parameter fractions are approximately 43.4% for GoogLeNet, 75.1% for ResNet-18, and 29.6% for DenseNet-121. At 50%, they are approximately 72.5%, 93.9%, and 65.5%. The notebook displays exact parameter counts rather than assuming uniform layers.

Frozen BatchNorm statistics stay fixed. Partial arms start fresh from ImageNet, not from fully fine-tuned baseline checkpoints. All other training choices match the saved baseline. The fully trainable baseline is reused to save compute. Default launch is a one-fold pilot (nine new fits); a full study requires 45 new fits across five folds. Checkpoints resume, and incomplete depth grids are explicitly excluded from criterion evaluation.

Possible outcomes include a useful partial-tuning trade-off, full tuning still winning, or frozen features remaining competitive. Those are predictions to test, not completed results. No table of hypothetical accuracy values or invented curves is included.

## H3 — prediction, experiment, observation, interpretation

**Prediction:** fixed-view probability averaging improves accuracy/F1 with no retraining.

**Controlled change:** identity, rotations −5°/+5°, and left/right translations of four pixels; average five softmax outputs within each frozen backbone, then use unchanged training-based fusion weights. No test-driven search over augmentation policy. No model was retrained.

| Metric | Same-device single pass | Five-view TTA | Change, percentage points |
|---|---:|---:|---:|
| Accuracy | 98.275% | 98.310% | +0.034 |
| Weighted F1 | 98.276% | 98.307% | +0.031 |
| Pneumonia recall | 98.760% | 98.947% | +0.187 |
| Specificity | 96.969% | 96.590% | −0.379 |
| Probability ROC-AUC | 99.730% | 99.700% | −0.030 |

Pooled confusion matrices:

- Single pass: TN=1,535, FP=48, FN=53, TP=4,220.
- Five-view TTA: TN=1,529, FP=54, FN=45, TP=4,228.

TTA missed eight fewer pneumonia images but generated six more false positives. Overall it corrected 14 individual predictions and harmed 12, leaving two fewer errors. The pooled descriptive paired p-value is 0.8450, giving no evidence of a reliable accuracy improvement from this run alone. Fold results are mixed: some improve, some worsen.

Measured transform + normalization + forward time summed over all model/fold inference jobs was 88.79 seconds for identity versus 437.72 seconds for all five views, a **4.93×** ratio. These measurements exclude shared image loading/transfer, checkpoint loading and result serialization; they are not full deployment latency. Small runtime/warm-up effects can affect absolute numbers.

Identity reconstruction on MPS reproduced the same ensemble class decisions as the saved CUDA result, while two individual-backbone image decisions changed. Maximum individual probability difference was about 0.0103. The fresh MPS identity pass is therefore used as the paired control, rather than treating numeric differences between CUDA mixed precision and MPS FP32 as augmentation improvements.

**Presentation verdict:** the predicted direction of accuracy/F1 change occurs, but the gain is tiny and mixed. Sensitivity improves at the expense of specificity and about five times the inference work. TTA is not a clear overall improvement for this fixed policy. Zero retraining cost does not mean computationally free. A plausible mechanism is greater sensitivity to altered views and probability smoothing; transformations can also distort or crop evidence. These outputs do not establish a radiographic cause.

## Suggested presentation sequence

1. Establish the new baseline: actual three backbones, 30 epochs, five folds, 98.28% accuracy.
2. Show the experiment-design diagram and the pre-experiment predictions from the Milestone 3 slides.
3. Present H1 as the primary single-variable change, with accuracy/cost chart and confusion matrices.
4. Explain the unexpected magnitude: 27% rather than 33% time saving; redundant learners and equal fusion weights.
5. Show TTA views and its sensitivity/specificity/inference-cost trade-off as a secondary experiment.
6. Show H2's freezing/parameter diagram and mark its GPU results pending unless you run the notebook before presenting.
7. Close with limits: single dataset, image-level folds, exact duplicates and unknown patient separation, no clinical/external-validation claim.

Suggested main claim:

> Our preselected two-model ensemble retained the reproduced baseline's accuracy, reaching 98.43% versus 98.28%, with 27.25% lower component training time. A separate five-view TTA experiment offered only a tiny accuracy gain, improving sensitivity while reducing specificity and requiring about five times the inference work. Fine-tuning-depth experiments are implemented but their training results remain pending.

## Evidence files

- Source hypothesis: `../Reproducing-Kundu-et-al-2021-Milestones-2-and-3.pdf`, slides 8–9.
- Primary results: `results_h1/metrics_by_fold.csv`, `metrics_summary.csv`, `primary_findings.json`, `predictions.csv`, and `fusion_weights.csv`.
- TTA results: `results_h3_mps/metrics_by_fold.csv`, `metrics_summary.csv`, `pooled_paired_outcome.json`, plus `fold_*/` view probability files, identity checks, timings and predictions.
- Common protocol and predictions: `EXPERIMENT_PLAN.md`.
- H1/H3 notebooks include executed output cells. H2 includes executed setup/architecture cells and an explicitly disabled-by-default training cell.

Original baseline result files were not modified. All derived experiment results are separate.
