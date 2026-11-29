# Pneumonia Detection from Chest X-Rays: Reproducing an Ensemble of CNNs and Testing Cheaper Variants

A computer-vision research-reproduction project from the Department of Computer Science, Rishihood University.

We **reproduced** the ensemble model of Kundu *et al.* (2021), *"Pneumonia detection in chest X-ray images using an ensemble of deep learning models"* ([PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0256630)). We then **tested our own hypotheses** about how to make it cheaper or better, and wrote everything up as an IEEE conference paper.

| | |
|---|---|
| **Task** | Classify a chest X-ray as `NORMAL` or `PNEUMONIA` |
| **Dataset** | Kermany pediatric chest X-rays: 5,856 images (1,583 normal, 4,273 pneumonia) |
| **Model** | GoogLeNet + ResNet-18 + DenseNet-121, ImageNet-pretrained, fully fine-tuned, fused with tanh-weighted metrics |
| **Evaluation** | 5-fold stratified cross-validation, 30 epochs, no test-fold checkpoint selection |
| **Final paper** | [`ieee_report/main.pdf`](ieee_report/main.pdf) |
| **Presentation** | [`milestone4/presentation/output/Milestone_4_H1_H3.pptx`](milestone4/presentation/output/Milestone_4_H1_H3.pptx) |

> **No clinical claims.** This is a benchmark study on one pediatric, single-centre dataset. Nothing here supports diagnostic use.

---

## Headline results

### 1. Reproduction (Milestone 2)

| Metric | Paper | Ours (5-fold mean ± SD) |
|---|---:|---:|
| Accuracy | 98.81 ± 0.61 % | **98.28 ± 0.22 %** |
| Weighted F1 | 98.79 ± 0.61 % | 98.28 ± 0.23 % |
| AUC (hard labels, as in the paper) | 98.35 ± 0.68 % | 97.86 ± 0.40 % |
| Sensitivity (pneumonia recall) | not reported | 98.76 % |
| Specificity | not reported | 96.97 % |
| ROC-AUC (probabilities) | not reported | 99.73 % |

The reproduction lands **0.53 percentage points** below the paper, which is within the paper's own fold standard deviation.

### 2. Our hypotheses (Milestones 3–4)

Each experiment changes **one** thing compared with the reproduced baseline. We wrote down every prediction *before* running the experiment.

| Hypothesis | Prediction | What happened | Verdict |
|---|---|---|---|
| **H1:** drop GoogLeNet (DenseNet-121 + ResNet-18 only) | Within 1–2 pp of baseline accuracy, ~33 % less training time | **98.43 %** accuracy (+0.15 pp), **27.25 %** less training time; errors 101 → 92 (McNemar p = 0.12) | Accuracy prediction ✅, cost prediction ❌ (27 % rather than 33 %) |
| **H2:** partial fine-tuning (25 / 50 % of layers) | Most of the accuracy at lower cost | Code written and unit-tested; not trained (needs 45 GPU fits) | ⏳ Pending |
| **H3:** five-view test-time augmentation (TTA) | Better accuracy and F1 without retraining | +0.03 pp accuracy (p = 0.85); sensitivity up, specificity down; **4.93×** the inference time | ❌ No meaningful improvement |

**Surprising finding:** every model classified its training set perfectly, so the paper's tanh-weighted fusion gave all three models **identical weights**. The "smart" ensemble was really a plain average of the three, which explains why dropping a model costs almost nothing.

---

## Repository layout

```
.
├── README.md                     ← you are here
├── ieee_report/                  Final IEEE-format paper (Milestone 5)
│   ├── main.tex                    LaTeX source
│   ├── main.pdf                    Compiled paper
│   ├── IEEEtran.cls                Official IEEE class file (from CTAN)
│   └── figures/                    Figures used in the paper
│
├── kaggle_reproduction/          Code to reproduce the baseline (Milestone 2)
│   ├── kundu_kaggle.py             Complete, resumable training + evaluation script
│   ├── Kundu_Kaggle_Reproduction.ipynb   Same program packaged as a Kaggle notebook
│   ├── README.md                   Detailed protocol, deviations and how to run
│   ├── VALIDATION.md               Checks that were run on the code
│   └── analysis/                   Results analysis (per-model metrics, training times, plots)
│
├── kundu_reproduction/           Outputs of the full 5-fold baseline run
│   ├── summary.csv                 Fold mean / SD for every metric
│   ├── paper_comparison.csv        Our numbers vs. the paper's Table 4
│   ├── fold_metrics.csv            Per-fold metrics
│   ├── out_of_fold_predictions.csv Prediction for every one of the 5,856 images
│   ├── manifest.csv                File → label, SHA-256, original split, fold
│   ├── *duplicate*.csv             Exact-duplicate image audit
│   └── fold_1 … fold_5/            Per-model probabilities, training histories,
│                                   fusion weights, classification reports, plots
│
├── milestone4/                   Hypothesis experiments (Milestone 4)
│   ├── 01_H1_Ensemble_Ablation.ipynb     H1: remove GoogLeNet (main experiment)
│   ├── 02_H2_Fine_Tuning_Depth.ipynb     H2: partial fine-tuning (implemented, not trained)
│   ├── 03_H3_Test_Time_Augmentation.ipynb H3: 5-view TTA
│   ├── baseline_core.py, experiments.py  Shared experiment code
│   ├── build_notebooks.py                Regenerates the notebooks from the .py code
│   ├── EXPERIMENT_PLAN.md          Pre-registered predictions and protocol
│   ├── MILESTONE4_FINDINGS.md      Full write-up of H1/H2/H3 results
│   ├── results_h1/                 H1 metrics, predictions, figures
│   ├── results_h3_mps/             H3 metrics, per-view probabilities, timings, figures
│   ├── presentation/output/        Milestone 4 slide deck (.pptx)
│   └── team_guide/output/          Plain-language guide and explained notebooks
│
├── rep.pdf                       Literature review in IEEE format (Milestone 1)
├── Milestone1fullreview.pdf      Detailed per-paper literature review (Milestone 1)
├── Reproducing-Kundu-et-al-2021-Milestones-2-and-3.pdf   Milestone 2–3 slides
├── Milestone-4-Testing-Efficient-Ensembles-and-Test-Time-Augmentation.pdf  Milestone 4 slides
└── journal.pone.0256630.pdf      The base paper (Kundu et al., 2021, CC BY 4.0)
```

---

## How the method works

```
 Chest X-ray ──► resize 224×224, ImageNet normalisation
                   │
        ┌──────────┼──────────┐
        ▼          ▼          ▼
    GoogLeNet  ResNet-18  DenseNet-121      (each ImageNet-pretrained, all layers fine-tuned)
        │          │          │
        ▼          ▼          ▼
     p_G(c|x)   p_R(c|x)   p_D(c|x)         class probabilities
        └────── weighted average ──────┘
                   │      weight w_m = tanh(precision) + tanh(recall) + tanh(F1) + tanh(AUC)
                   ▼      (computed on the TRAINING set only)
            argmax → NORMAL / PNEUMONIA
```

Training settings follow the paper: Adam with learning rate 1e-4, cross-entropy loss, batch size 16, 30 epochs, ReduceLROnPlateau, no augmentation. All 5,856 images are pooled and split into 5 stratified folds (seed 42). For each fold we train 3 models, which makes **15 models and 450 model-epochs** in total (about 2.1 GPU-hours on one Tesla T4).

Where the paper or the authors' code is ambiguous, we documented our choice in [`kaggle_reproduction/README.md`](kaggle_reproduction/README.md). Examples include the fold seed, the learning-rate scheduler, checkpoint selection, the GoogLeNet details and the metric-averaging convention.

---

## How to run it yourself

### 1. Get the data

Download the Kermany *Chest X-Ray Images (Pneumonia)* dataset, either from [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) or from the [Mendeley CellData release](https://data.mendeley.com/datasets/rscbjbr9sj/2). You need a folder that contains:

```
chest_xray/
├── train/NORMAL, train/PNEUMONIA
└── test/NORMAL,  test/PNEUMONIA      (an optional val/ folder is pooled in too)
```

The dataset is about 8 GB and is **not** stored in this repository.

### 2. Reproduce the baseline (needs a GPU)

The easiest route is Kaggle. Upload `kaggle_reproduction/Kundu_Kaggle_Reproduction.ipynb`, attach the dataset, enable a GPU and Internet access, and run all cells.

Or run the script from a terminal:

```bash
pip install torch torchvision scikit-learn pandas numpy matplotlib pillow
```

```bash
python kaggle_reproduction/kundu_kaggle.py --data-root /path/to/chest_xray --folds 0
```

```bash
python kaggle_reproduction/kundu_kaggle.py --data-root /path/to/chest_xray --folds 1 2 3 4
```

The script saves checkpoints and can resume, so you can run one fold per session. Outputs go to `kundu_reproduction/`. On the first run the script also builds `rgb224_*.npy`, a cached copy of the resized images of about 0.84 GB. The cache is not committed to this repository.

### 3. Run the hypothesis experiments

| Notebook | Needs | Runtime |
|---|---|---|
| `milestone4/01_H1_Ensemble_Ablation.ipynb` | only the `kundu_reproduction/` outputs in this repo; no GPU | seconds |
| `milestone4/03_H3_Test_Time_Augmentation.ipynb` | baseline model checkpoints + image cache; a GPU is recommended | minutes |
| `milestone4/02_H2_Fine_Tuning_Depth.ipynb` | GPU + Internet; set `RUN_H2 = True` | hours (45 model fits for 5 folds) |

You can re-run **H1 straight from this repository**, because all saved probabilities are included. H3 needs the trained model checkpoints, which are too large for Git, so first re-run step 2 to recreate them. See [`milestone4/README.md`](milestone4/README.md) for details.

### 4. Rebuild the paper

From inside `ieee_report/`, run this command twice:

```bash
pdflatex main.tex
```

---

## Failure analysis (short version)

- The baseline made 101 errors out of 5,856 images: 48 false positives and 53 false negatives. Specificity is lower than sensitivity because there are 2.7 pneumonia images for every normal one.
- **Viral pneumonia is missed more than twice as often as bacterial pneumonia** (97.6 % vs. 99.4 % recall).
- Images from the original Kaggle *test* folder are much harder: 92.95 % accuracy, compared with 98.91 % on the original training images. This suggests a source shift that pooled cross-validation hides.
- 32 exact duplicate images exist in the dataset. Excluding the 49 cross-fold duplicates barely changes accuracy (98.275 % → 98.261 %).

## Limitations

- One pediatric, single-centre dataset with no external validation. The paper itself drops to 86.85 % on the RSNA dataset.
- Folds are split by image, not by patient, so images of the same patient may appear in different folds.
- Statistical tests are descriptive, because images are not fully independent.
- H1's cost figure is the sum of per-model training times, not a separately timed two-model run. H3 timings were measured on an Apple MPS GPU.
- H2 has not been trained.

---

## Project milestones

| # | Milestone | Deliverable |
|---|---|---|
| 1 | Literature survey of 10 papers and choice of base paper | `rep.pdf`, `Milestone1fullreview.pdf` |
| 2 | Baseline reproduction | `kaggle_reproduction/`, `kundu_reproduction/` |
| 3 | Hypotheses and predictions, written before coding | `Reproducing-Kundu-et-al-2021-Milestones-2-and-3.pdf`, `milestone4/EXPERIMENT_PLAN.md` |
| 4 | Implementation and ablation results | `milestone4/`, `Milestone-4-...pdf`, `.pptx` deck |
| 5 | Failure analysis and IEEE paper | `ieee_report/main.pdf` |

## Team

Pintu Singh · Pranay Sarkar · Nilesh Chakrabarty · Nikhil Raj
Department of Computer Science, Rishihood University

## Credits and license

- Base method and original code: R. Kundu *et al.*, [Ensemble-Pneumonia-Detection](https://github.com/Rohit-Kundu/Ensemble-Pneumonia-Detection) (MIT license; the notice is kept in `kaggle_reproduction/AUTHOR_LICENSE` and `milestone4/AUTHOR_LICENSE`). Our code is an independent re-implementation of their protocol.
- Dataset: D. S. Kermany *et al.*, *Cell* 172(5), 2018 (CC BY 4.0).
- `IEEEtran.cls` © Michael Shell, distributed under the LaTeX Project Public License.
