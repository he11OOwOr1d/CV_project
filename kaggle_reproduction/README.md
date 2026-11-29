# Kundu 2021 Kaggle reproduction

Upload **Kundu_Kaggle_Reproduction.ipynb** to Kaggle. Attach your CellData dataset, select a GPU accelerator, enable Internet for the first pretrained-weight download, then run the notebook from the top. No old requirements file or TensorFlow installation is required. The notebook embeds the complete Python program.

Only `CellData/chest_xray` is used. Do not train on the OCT images. Automatic discovery finds one directory containing `train/NORMAL`, `train/PNEUMONIA`, `test/NORMAL`, and `test/PNEUMONIA`. If multiple copies are attached, set `DATA_ROOT` explicitly. For CellData, expected counts are train 5,232 and test 624. A Kaggle derivative may instead have train 5,216, validation 16, and test 624; both are pooled to 5,856, with 1,583 normal and 4,273 pneumonia images. Equal counts do not establish byte-identical releases.

## Protocol and evidence

Read against the supplied `journal.pone.0256630.pdf` and official repository at commit `a071f3eebd30af4970fa0bfbf4d65b8b401d6874`:

- Paper Table 2, page 12: Adam, cross-entropy, initial LR 0.0001, ReduceLROnPlateau, 30 epochs.
- Paper Table 3, page 13: five-fold image-level cross-validation over all 5,856 Kermany images, approximately 4,685 training / 1,171 testing per fold. Original train/test folders are pooled. The per-fold counts printed in the paper cannot be identical for all folds because class totals are not divisible by five.
- Paper page 15 / Figure 11: all layers trainable. Models are actual GoogLeNet (Inception v1), ResNet-18, DenseNet-121, each initialized with ImageNet weights and a two-class head.
- Official `probability_extraction.py`: batch size 16, direct resize 224x224, RGB, ImageNet mean/std, no augmentation, unweighted cross-entropy. It uses StepLR(step_size=10, gamma=0.1), unlike the paper. `--scheduler step` provides that alternative in a separate output directory.
- Paper equations 1–3 / official `ensemble.py`: estimate each model's fusion weight from its training-set predictions, as the sum of tanh(precision), tanh(recall), tanh(F1), and tanh(AUC); normalize the weighted sum of two-class probabilities; use argmax. No test labels enter fusion weights.

Sources: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0256630 and https://github.com/Rohit-Kundu/Ensemble-Pneumonia-Detection . This program is an independently structured implementation of that protocol. The authors' MIT notice is retained in AUTHOR_LICENSE.

## Choices needed where the publication is incomplete

The authors do not release the original fold indices/seed, a complete five-fold driver, or a complete unambiguous GoogLeNet training implementation. Their example trains ResNet-18; other backbones require editing. This implementation uses stratified shuffled folds with seed 42, saves all assignments, disables GoogLeNet auxiliary heads, and retains torchvision's pretrained GoogLeNet input transform.

Default ReduceLROnPlateau uses factor 0.1 and patience 3, monitoring **training loss**, since scheduler settings and monitoring data are unspecified. It trains exactly 30 epochs and evaluates the final epoch. There is no early stopping or test-fold checkpoint selection. The authors' script selects the best `val` accuracy, but does not identify an independent inner validation split in its five-fold procedure. Reusing an outer test fold for checkpoint selection would make the reported score optimistic; this implementation does not do that. Consequently, it is a documented reconstruction, not an exact replay.

Default mixed precision improves GPU throughput and changes floating-point arithmetic from the older code. `--fp32` disables it. Default batch size remains 16, with one GPU to preserve per-device batch normalization behavior. `--multi-gpu` is optional; it can be slower for these small batches and changes batch-normalization statistics. There is no claim that these options reproduce identical arithmetic or wall-clock speed.

## Metrics and target comparison

Paper Table 4 targets (five-fold mean ± population standard deviation, percent):

| Metric | Paper |
|---|---:|
| Accuracy | 98.81 ± 0.61 |
| Precision | 98.82 ± 0.59 |
| Recall | 98.80 ± 0.60 |
| F1 | 98.79 ± 0.61 |
| AUC | 98.35 ± 0.68 |

The official code uses binary precision/recall/F1 (pneumonia=1) and **hard-label** ROC-AUC for binary ensemble weights. Hard-label ROC-AUC equals balanced accuracy; it is not a probability-ranking AUC. We preserve this for fusion, and export both `auc_hard` and the standard `auc_probability` computed from continuous pneumonia probabilities, plus average precision, specificity, and binary, macro, and weighted precision/recall/F1.

The paper does not clearly state its table's P/R/F1 averaging convention. The report prints a classification report and exports every convention; `paper_comparison.csv` uses **weighted** P/R/F1 explicitly as a comparison convention, not a proven reconstruction of the table. Weighted recall equals accuracy, whereas the paper's reported mean recall differs slightly. Do not silently equate the paper's recall with pneumonia sensitivity. Use `recall_binary` for the latter.

`summary.csv` contains the arithmetic mean and population SD across folds. `pooled_oof_metrics.json` evaluates all out-of-fold predictions together; pooled metrics are separate from fold means. Incomplete runs are labeled with their number of completed folds, and no five-fold paper comparison is generated until all five are finished.

## Runtime and resuming

A full experiment trains **15 models, 450 model-epochs**. First run fold 0 for all 30 epochs to measure actual GPU time. Do not extrapolate accuracy from a one-epoch smoke test. Remaining folds can run in later sessions. Each model saves an atomic last-epoch checkpoint (model, optimizer, scheduler, scaler, random states) and reuses completed probability files. Epoch checkpoints resume training; they are never chosen using test scores. Exact bitwise restart equivalence is not promised across different GPU/runtime/worker configurations.

To resume in the same Kaggle session, rerun the same command and output path. Across sessions, save the notebook **with outputs**, attach that saved output as an input dataset, copy its `kundu_reproduction` directory into `/kaggle/working/kundu_reproduction`, and rerun. The output path must be writable. Changing substantive settings requires a new output directory; original dataset paths may change, but content/relative-path fingerprints must match. Keep the same GPU count when resuming a multi-GPU checkpoint.

The RGB uint8 cache is about 0.88 GB and is built once on disk, then memory-mapped. Checkpoints, plots, CSVs, environment settings, histories, and probabilities are all saved under `/kaggle/working/kundu_reproduction`. The script requires GPU for training; `--audit-only` can run on CPU. No uploaded model weights are loaded except trusted checkpoints from this program.

## Data integrity and interpretation

The manifest preserves original filenames, original split, class label, SHA-256, and assigned fold. Exact byte duplicates and duplicate groups crossing folds are reported. They are **not removed silently**, because that would change the paper's 5,856-image experiment. Image-level CV may also share patients across folds; no patient-independent result is claimed. Duplicate or patient-grouped validation should be a separate experiment, not presented as the same protocol. No external-validation or RSNA performance is inferred from these Kermany scores.

The repository link in the paper points to the Kaggle Kermany derivative. Your CellData release has the matching 5,856-image class totals, but exact source identity cannot be established from folder names/counts alone. Near-paper metrics may be attainable; this code cannot guarantee them. Preserve the seed and report the measured result and reproduction gap instead of selecting seeds or settings using test performance.

## Standalone use

```bash
python kundu_kaggle.py --data-root /kaggle/input/YOUR-DATASET/CellData/chest_xray
```

One complete fold first:

```bash
python kundu_kaggle.py --data-root /kaggle/input/YOUR-DATASET/CellData/chest_xray --folds 0
```

Then the remaining folds (same output folder/configuration):

```bash
python kundu_kaggle.py --data-root /kaggle/input/YOUR-DATASET/CellData/chest_xray --folds 1 2 3 4
```

Use a distinct output directory for the repository scheduler comparison:

```bash
python kundu_kaggle.py --scheduler step --output /kaggle/working/kundu_step
```
