"""Recompute comparisons without changing source results or training models."""
from pathlib import Path
import importlib.util,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay

base=Path(__file__).resolve().parents[2]
r=base/'kundu_reproduction';out=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('k',base/'kaggle_reproduction/kundu_kaggle.py')
k=importlib.util.module_from_spec(spec);spec.loader.exec_module(k)
rows=[];pair=[];timings=[];weights=[]
for fold in range(1,6):
 f=r/f'fold_{fold}';s=pd.read_csv(f/'ensemble_predictions.csv');y=s.label.to_numpy();test={}
 for name in k.MODEL_NAMES:
  z=np.load(f/f'{name}_probabilities.npz');test[name]=z['test_prob']
  rows.append(dict(fold=fold,model=name,**k.metric_values(y,test[name])))
  h=pd.read_csv(f/f'{name}_history.csv');timings.append(dict(fold=fold,model=name,seconds=h.seconds.sum(),epochs=len(h)))
 weights.append(json.loads((f/'fusion_weights.json').read_text()))
 p=s[['p_normal','p_pneumonia']].to_numpy();rows.append(dict(fold=fold,model='3-model ensemble',**k.metric_values(y,p)))
 p2=(test['densenet121']+test['resnet18'])/2
 row=dict(fold=fold,model='2-model ensemble',**k.metric_values(y,p2));rows.append(row);pair.append(row)
a=pd.DataFrame(rows);a.to_csv(out/'model_fold_metrics.csv',index=False)
pd.DataFrame(pair).to_csv(out/'two_model_fold_metrics.csv',index=False)
t=pd.DataFrame(timings);t.to_csv(out/'training_times.csv',index=False)
o=pd.read_csv(r/'out_of_fold_predictions.csv');cm=confusion_matrix(o.label,o.prediction)
g=a.groupby('model').accuracy.agg(['mean',lambda x:x.std(ddof=0)]).rename(columns={'<lambda_0>':'std'})
order=['googlenet','resnet18','densenet121','3-model ensemble','2-model ensemble'];g=g.loc[order]
fig,axes=plt.subplots(1,2,figsize=(12,4.6))
axes[0].barh(order,g['mean']*100,xerr=g['std']*100,color=['#8da5bf']*3+['#2f6b9b','#23856b'],capsize=3)
axes[0].set_xlim(97,99.3);axes[0].axvline(98.81,color='#ba593e',ls='--',label='Paper: 98.81%')
axes[0].set_xlabel('Five-fold mean accuracy (%) ± fold SD')
axes[0].invert_yaxis();axes[0].legend(loc='lower right')
ConfusionMatrixDisplay(cm,display_labels=['NORMAL','PNEUMONIA']).plot(ax=axes[1],colorbar=False,cmap='Blues',values_format='d')
axes[1].set_title('3-model ensemble: pooled out-of-fold predictions')
fig.tight_layout();fig.savefig(out/'results_overview.png',dpi=180);plt.close(fig)
three=g.loc['3-model ensemble','mean']*100;two=g.loc['2-model ensemble','mean']*100
hours=t.seconds.sum()/3600;two_hours=t.loc[t.model!='googlenet','seconds'].sum()/3600
report=f'''# Kundu reproduction results analysis

The complete reproduction achieved **{three:.2f}% ± {g.loc['3-model ensemble','std']*100:.2f}% five-fold accuracy**, **{98.81-three:.2f} percentage points below** the paper's 98.81%. All 15 models completed 30 epochs. This is a close reproduction with documented protocol differences, not an exact replication or evidence of clinical deployment performance.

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
| DenseNet-121 + ResNet-18 | {two:.2f} |

All three fusion weights were exactly 3.0463766238230594 in every fold. Training-set evaluation metrics were perfect, so tanh fusion assigned equal weights: the ensemble was mathematically equivalent to simple averaging. This does not show an implementation failure; it shows that training-set metric weighting provided no differentiation once the learners fit their training data.

The two-model analysis reuses the same held-out probabilities and training-derived weights, with no retraining or test-driven weight fitting. It evaluates the DenseNet-121 + ResNet-18 combination proposed in the supplied Milestone 3 slides. Its mean accuracy was **{two:.2f}% ± 0.31%**, {two-three:.2f} percentage points above the three-model result, with pneumonia recall 98.88%, specificity 97.22%, and continuous-score AUC 99.74%. Pooled errors fell from 101 to 92. This supports the proposed accuracy-retention hypothesis on this experiment; it does not establish a general or statistically significant superiority claim.

Summed epoch timings: **{hours:.2f} hours** for all three models versus **{two_hours:.2f} hours** excluding GoogLeNet, a {(1-two_hours/hours)*100:.1f}% reduction. This is an accounting estimate from component training times, not a separately timed two-model rerun. Inference speed was not measured. Environment lists two Tesla T4 GPUs, but multi_gpu=false means training used one GPU. Epoch times exclude preprocessing, prediction, and checkpoint-writing overhead.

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
- Detailed evidence: ../../kundu_reproduction/manifest.csv, out_of_fold_predictions.csv, fold_*/{{model}}_probabilities.npz, *_history.csv, and fusion_weights.json.
- Derived comparisons and timings: model_fold_metrics.csv, two_model_fold_metrics.csv, training_times.csv in this analysis directory.
- Two-model hypothesis: supplied Reproducing-Kundu-et-al-2021-Milestones-2-and-3.pdf, slide 8.

No original result files or model weights were modified. Derived comparisons are separate from the reproduction baseline.
'''
(out/'RESULTS_ANALYSIS.md').write_text(report)
print(report[:380]);print('Saved analysis report, model metrics, training timings, and overview plot.')
