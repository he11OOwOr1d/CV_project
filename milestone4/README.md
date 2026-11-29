# Milestone 4 deliverables

Use **01_H1_Ensemble_Ablation.ipynb** as the main Milestone 4 notebook. It evaluates the primary hypothesis named on slide 8 of the supplied Milestones 2–3 PDF. **02_H2_Fine_Tuning_Depth.ipynb** and **03_H3_Test_Time_Augmentation.ipynb** implement the two alternatives on slide 9 as separate experiments. Do not combine changes when describing the primary ablation.

## Kaggle setup

1. Upload/import the chosen `.ipynb` into a Kaggle notebook.
2. Attach your **saved baseline `kundu_reproduction` output folder**, containing config.json, manifest.csv and fold_1–fold_5. H2/H3 also require the saved `rgb224_*.npy` image cache, and H3 requires the model checkpoints. You do not need to attach OCT or reload raw JPEGs.
3. Run the notebook from the top. It contains both helper programs, so no additional code upload is required.
4. If automatic discovery finds more than one results folder, set `RESULTS_ROOT` to the single folder containing config.json and fold_1.
5. New outputs go to `/kaggle/working/milestone4_h1`, `milestone4_h2`, or `milestone4_h3`. Original baseline inputs remain read-only.

H1 needs no GPU or Internet. H2 needs a GPU and Internet for fresh ImageNet weights. H3 needs a GPU for practical inference speed but no Internet or retraining. It reconstructs the actual trained GoogLeNet input transformation before loading the checkpoint.

## Order for the presentation deadline

- **H1 first:** complete results can be reproduced directly from existing probabilities in seconds. Explain the original prediction, control, experiment, outcome, error trade-off, and limitations.
- **H3 second:** fixed five-view inference reuses the trained models; measure accuracy/F1 and inference cost. Keep the view policy fixed after reading test outcomes. Local executed results, when included, are MPS inference rather than a new Kaggle CUDA run. Same-device identity predictions provide the paired control.
- **H2 last:** set `RUN_H2 = True` to launch training. It is False in the delivered notebook to prevent an accidental long run. Default `FOLDS = [0]` is explicitly a pilot, with nine new model fits. All five folds require 45 new fits; the completed 100%-unfrozen baseline is reused, not retrained. No H2 accuracy result is claimed until those cells are executed.

A one-fold H2 pilot can demonstrate implementation and initial results, but cannot be reported as a five-fold mean. Use the original 30 epochs, batch size 16, same folds/seed, and preferably the same single-T4 hardware for the timing comparison.

## What is inside the notebooks

H1: original hypothesis, all single models and model pairs, primary-versus-exploratory labeling, fold-level metrics, paired predictions, corrected/regressed cases, exact descriptive McNemar test, actual component training-time accounting, fusion weights, error-overlap table, visual experiment design, confusion matrices and real image examples.

H2: operational definition of unfrozen depth, parameter counts for each architecture, fresh ImageNet starts, genuinely frozen BatchNorm statistics, saved RNG/optimizer/model checkpoints, resumable experiments, trainable parameters versus accuracy/time diagrams generated after training, matched-fold success criteria, and explicit pending-state cells.

H3: identity and four deterministic geometric views, no test-driven augmentation search, checkpoint/identity consistency checks, fixed training-derived fusion weights, same-device single-pass control, paired accuracy/F1/sensitivity/specificity/AUC comparisons, inference timings and real view diagrams. Partial output is labeled by completed fold count.

## Predictions and reporting

`EXPERIMENT_PLAN.md` preserves original qualitative predictions and distinguishes newly operationalized numerical criteria from the historical slides. H1's expected ~33% cost reduction is not silently changed to the measured saving. H2's 25%/50% refer to modules, not parameter count. H3 costs five forward passes; it has zero retraining cost but is not computationally free.

Use pneumonia-class recall for sensitivity, separate probability ROC-AUC from the authors' hard-label AUC, report fold SD as descriptive variability, and preserve duplicate/patient-split limitations. A non-significant difference does not prove equivalence. Do not report the best exploratory pair, depth, or view policy as independently confirmed on the same outer test folds.

## Download new Kaggle results

After a notebook finishes, run this in a new cell (its `out` variable is already defined):

```python
import shutil
from IPython.display import FileLink, display
archive = shutil.make_archive(str(out), 'zip', root_dir=out.parent, base_dir=out.name)
print(archive)
display(FileLink(archive))
```

The H1 notebook also creates its own small result ZIP. Download from the output file browser if a link does not open. Save the notebook separately; an `.ipynb` alone does not contain all checkpoints or CSV files.

## Local checks

H1's notebook was executed against the supplied baseline output. H2's notebook executes its setup and architecture diagram but deliberately leaves GPU training pending. Frozen-parameter/BatchNorm/gradient-update checks were run for all three architectures. All five deterministic TTA views were shape/identity tested. Notebook execution and observed H3 results are documented in MILESTONE4_FINDINGS.md and VALIDATION.md when finalized.

The programs use PyTorch/torchvision and ordinary scientific Python dependencies already present in Kaggle; do not install the old 2021 CUDA dependency pins. API references used: https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.functional.affine.html and https://docs.pytorch.org/docs/stable/notes/autograd.html . The original author MIT notice is retained in AUTHOR_LICENSE.
