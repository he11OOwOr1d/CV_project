# Kundu reproduction results analysis

The complete reproduction achieved **98.28% ± 0.22% five-fold accuracy**, **0.53 percentage points below** the paper's 98.81%. All 15 models completed 30 epochs. This is a close reproduction with documented protocol differences, not an exact replication or evidence of clinical deployment performance.

## Verification

Independently checked all five folds, all 15 saved probability files, 30-epoch histories, label/index alignment, metric JSONs, fusion weights, weighted probability reconstruction, and combined out-of-fold coverage. The manifest and OOF output contain the same 5,856 unique relative paths with matching labels and fold assignments. Each image appears in one outer test fold. Saved metrics agree with recomputation. This verifies internal artifact consistency; it does not independently establish every property of the remote training execution.

## Paper comparison

| Metric | Paper mean ± SD (%) | Reproduced mean ± SD (%) |
|---|---:|---:|
| Accuracy | 98.81 ± 0.61 | 98.28 ± 0.22 |
| Precision, weighted convention | 98.82 ± 0.59 | 98.28 ± 0.23 |
| Recall, weighted convention | 98.80 ± 0.60 | 98.28 ± 0.22 |
| F1, weighted convention | 98.79 ± 0.61 | 98.28 ± 0.23 |
| AUC from hard labels | 98.35 ± 0.68 | 97.86 ± 0.40 |

The paper's P/R/F1 averaging convention is unclear; weighted metrics above are the comparison file's explicit convention, not proven identical to the paper's convention. Fold variability is descriptive and is not a confidence interval or a significance test against the paper.

Continuous-score ROC-AUC was **99.73% ± 0.15%**, distinct from hard-label AUC. Pneumonia-class precision was **98.88%**, recall **98.76%**, and F1 **98.82%** (fold means); normal specificity was **96.97%**. Do not claim that probability AUC beats the paper's AUC, or compare pneumonia recall directly with an ambiguously averaged recall.

## Model comparison and predeclared two-model hypothesis

| Model | Five-fold mean accuracy (%) |
|---|---:|
| GoogLeNet | 98.04 |
| ResNet-18 | 98.16 |
| DenseNet-121 | 98.24 |
| Three-model ensemble | 98.28 |
| DenseNet-121 + ResNet-18 | 98.43 |

All three fusion weights were exactly 3.0463766238230594 in every fold. Training-set evaluation metrics were perfect, so tanh fusion assigned equal weights: the ensemble was mathematically equivalent to simple averaging. This does not show an implementation failure; it shows that training-set metric weighting provided no differentiation once the learners fit their training data.

The two-model analysis reuses the same held-out probabilities and training-derived weights, with no retraining or test-driven weight fitting. It evaluates the DenseNet-121 + ResNet-18 combination proposed in the supplied Milestone 3 slides. Its mean accuracy was **98.43% ± 0.31%**, 0.15 percentage points above the three-model result, with pneumonia recall 98.88%, specificity 97.22%, and continuous-score AUC 99.74%. Pooled errors fell from 101 to 92. This supports the proposed accuracy-retention hypothesis on this experiment; it does not establish a general or statistically significant superiority claim.

Summed epoch timings: **2.11 hours** for all three models versus **1.53 hours** excluding GoogLeNet, a 27.3% reduction. This is an accounting estimate from component training times, not a separately timed two-model rerun. Inference speed was not measured. Environment lists two Tesla T4 GPUs, but multi_gpu=false means training used one GPU. Epoch times exclude preprocessing, prediction, and checkpoint-writing overhead.

## Failure analysis

Pooled confusion matrix: TN=1,535; FP=48; FN=53; TP=4,220. There were 101 errors among 5,856 predictions. Among filename-defined pneumonia subtypes, bacterial recall was 99.39% (17 missed / 2,780), while viral recall was 97.59% (36 missed / 1,493). These are descriptive subgroup metrics, not a bacterial-versus-viral classifier evaluation. Visual review would be needed to explain causes; labels alone do not establish radiographic reasons.

The images originally supplied in the Kaggle test folder accounted for 44/624 errors (92.95% accuracy), versus 57/5,216 errors in the original training folder (98.91%). Because original folders were pooled before cross-validation, this is a descriptive subgroup comparison; it is **not** performance of a single model trained only on the original training folder and evaluated on its untouched fixed test folder. It suggests that difficulty/source differences warrant investigation.

## Reproduction limitations

The attached Kaggle release had 32 exact byte-duplicate excesses; 49 images belonged to duplicate groups spanning folds. Excluding those 49 rows from the existing OOF evaluation changes pooled accuracy from 98.275% to 98.261%. This sensitivity check is not duplicate-free retraining and cannot eliminate patient overlap or non-identical image duplicates. No patient-isolated validation is established.

The run differs from the local CellData release in content fingerprint. Original folds/seed are unavailable. This run uses final-epoch selection, a training-loss-driven plateau scheduler, modern torchvision, and mixed precision. The original repository instead uses StepLR and selects the best val checkpoint without documenting an independent inner validation split. These differences can contribute to a gap, but this experiment does not isolate their individual causal effects. Near-perfect training with lower OOF accuracy shows a generalization gap; longer training is not established as a remedy.

## Presentation wording

“We reproduced Kundu et al.'s three-backbone ensemble using five-fold cross-validation and full fine-tuning. We achieved 98.28% ± 0.22% accuracy versus the reported 98.81%, a gap of 0.53 percentage points. The predeclared two-model ensemble achieved 98.43% accuracy while removing about 27% of the measured component training time. We document metric-definition ambiguity, source-code differences, and dataset limitations.”

## Evidence

- Supplied paper: [journal.pone.0256630.pdf](../../journal.pone.0256630.pdf), Table 4; protocol Table 2 and equations 1–3.
- Result configuration and runtime: ../../kundu_reproduction/config.json and environment.json.
- Original summaries: ../../kundu_reproduction/summary.csv and paper_comparison.csv.
- Detailed evidence: ../../kundu_reproduction/manifest.csv, out_of_fold_predictions.csv, fold_*/{model}_probabilities.npz, *_history.csv, and fusion_weights.json.
- Derived comparisons and timings: model_fold_metrics.csv, two_model_fold_metrics.csv, training_times.csv in this analysis directory.
- Two-model hypothesis: supplied Reproducing-Kundu-et-al-2021-Milestones-2-and-3.pdf, slide 8.

No original result files or model weights were modified. Derived comparisons are separate from the reproduction baseline.
