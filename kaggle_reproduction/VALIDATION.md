# Local validation

Validated on 2 November 2026 using PyTorch 2.9.0 and torchvision 0.24.0, on CPU.

- Notebook schema validated; all Python cells compiled; embedded program exactly matched the standalone script.
- Downloaded all three real ImageNet pretrained backbones. For each, ran a synthetic training epoch, backward/optimizer steps, probability extraction, checkpoint save/reload, and confusion-matrix/ROC plotting. Reloaded predictions matched saved-model predictions.
- Checked the fusion calculation against the authors' binary precision/recall/F1 plus hard-label AUC tanh formula.
- Audited all 5,856 local chest X-ray files and generated the five stratified folds. Each image was assigned to one test fold; class totals were 1,583 normal / 4,273 pneumonia.
- Checked cached preprocessing against the authors' torchvision resize, RGB tensor conversion, and normalization on four sampled images; tensors matched exactly.
- Local release had 29 duplicate file excesses by SHA-256; 45 images belonged to duplicate groups spanning folds under seed 42. Dataset fingerprint: ae253687346fd47dbea9afa5cde9db58c28af26bd2f8ec4c7666c15f34d341f6.

The full 30-epoch, 15-model experiment was not run locally. CUDA mixed precision and full Kaggle execution have not been exercised here. No reproduction metrics or runtime claims are asserted by these functional checks.
