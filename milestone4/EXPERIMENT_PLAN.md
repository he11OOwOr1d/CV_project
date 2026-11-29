# Milestone 4 experiment plan

The primary experiment is H1 from slide 8 of the supplied Milestones 2–3 PDF. H2 and H3 from slide 9 are independent secondary ablations. Do not combine depth changes, model removal, and TTA in the primary comparisons: that would change multiple variables at once.

## H1 — Two models preserve accuracy with lower cost

**Original prediction:** DenseNet-121 + ResNet-18 stays within roughly 1–2 percentage points of the three-model ensemble, at about 33% less training time. The model combination was specified in the PDF before the current ablation, so it is the primary comparison. The other two-model combinations and single-model comparisons are exploratory.

**Test:** reuse each backbone's saved outer-test probabilities on exactly the same five folds; recompute tanh fusion using only its saved training probabilities. Compare fold means/SD, pneumonia recall, specificity, F1, ROC-AUC, pooled corrected/regressed cases, and sum the relevant component training times. No retraining is needed because removal of a learner does not change independently trained remaining models.

**Interpretation:** accuracy retention and training-time reduction are separate parts of the prediction. Preserve the original 33% prediction when comparing with measured savings. Do not replace the prediction after seeing the result. Fewer model forward passes do not by themselves establish measured inference latency savings.

## H2 — Partial fine-tuning offers an accuracy/cost trade-off

**Original prediction:** an intermediate unfreezing depth recovers most of the full-fine-tuning gain at lower training cost; test 0%, 25%, 50%, and 100% unfrozen, plotting accuracy versus trainable parameters and time.

**Operational definition:** 0/25/50/100% refers to the fraction of parameter-bearing backbone leaf modules unfrozen from the output end. The classifier head is always trainable. The precise selected module names and actual trainable parameter counts are saved. Because layers differ greatly in size, 25% of modules is not 25% of parameters. Frozen BatchNorm modules keep their running statistics fixed.

**Controlled test:** same model architectures, original ImageNet starts, seed per backbone/fold, same saved fold indices, 30 epochs, batch size 16, Adam 1e-4, cross-entropy, training-loss ReduceLROnPlateau, normalization and no augmentation. Partial-depth arms must start fresh from ImageNet, not from the already full-fine-tuned checkpoint. Reuse the existing 100% baseline only. Evaluate all three-model ensembles with training-derived fusion weights. No outer-test checkpoint selection.

**New operational criterion, chosen before the new depth runs:** report whether 25% or 50% depth retains at least 90% of the accuracy gain between frozen and full tuning, stays within 1 percentage point of full tuning, and reduces component training time. These numerical criteria operationalize the PDF's qualitative statement; they were not numerical predictions in the original slides. If full tuning does not exceed frozen accuracy, “fraction of gain recovered” is undefined and must be reported that way.

**Budget:** default notebook runs fold 0 as a labeled pilot: nine new model fits (three depths × three models), plus the reused full baseline. Complete five folds for a five-fold conclusion: 45 new fits. Never silently compare an average over one depth's one fold with another depth's five-fold average. If runtime hardware differs, timings are descriptive rather than a controlled speed experiment.

## H3 — Test-time augmentation improves predictions without retraining

**Original prediction:** averaging probabilities from 5–10 views improves accuracy/F1 without extra training.

**Fixed implementation, selected before reading new TTA outcomes:** five deterministic views: identity, rotation −5°, rotation +5°, translation left 4 pixels, translation right 4 pixels; bilinear interpolation, black fill. No horizontal/vertical flips. These are hypothesized to preserve disease labels, not guaranteed to help. They can crop edges or introduce artifacts.

**Test:** reuse the exact completed checkpoints, fixed saved training-derived fusion weights and outer-test folds. Run a freshly measured identity pass and all five TTA views on the same device, then compare paired predictions. Check identity predictions against saved baseline probabilities to catch loading/preprocessing errors. Average softmax probabilities over views, then fuse models. No augmentation selection based on test accuracy.

**Operational criterion:** report the signed change in accuracy and weighted F1. Improvement in both supports the proposed direction on the evaluated folds; no improvement or degradation does not. Also report transform-plus-normalization-plus-forward time on the same hardware. TTA has zero retraining cost but five forwards per image; do not call it computationally free. There is no separate validation set in the current baseline, so these artifacts cannot establish that TTA closes a validation-to-test gap.

## Common reporting rules

Report measured values only. A runnable notebook is not an executed result. A single fold is a pilot; do not label it five-fold evidence. Use pneumonia-class recall for sensitivity and distinguish continuous-score AUC from authors' hard-label AUC. Fold SD is descriptive, not a confidence interval. Exact paired image tests are descriptive because duplicate/patient correlations may violate independent-image assumptions. Preserve dataset-duplicate and patient-split limitations from the baseline. No clinical claims or external-dataset generalization claims.
