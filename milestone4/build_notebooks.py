from pathlib import Path
import nbformat as n
r=Path(__file__).resolve().parent
core=(r/'baseline_core.py').read_text();experiment=(r/'experiments.py').read_text()
plan=(r/'EXPERIMENT_PLAN.md').read_text()
def md(x):return n.v4.new_markdown_cell(x)
def code(x):return n.v4.new_code_cell(x)
def shared(h):
 return [md(f'''# Milestone 4 — {h}

Part of the Kundu (2021) reproduction. Original baseline: **98.28% ± 0.22% five-fold accuracy**. Use this baseline, rather than the older 87% single-split result in the Milestone 2–3 slides, for every controlled comparison.

**Kaggle:** attach your **saved `kundu_reproduction` output**, not merely the original image dataset. The full saved folder contains `manifest.csv`, `config.json`, `fold_1`–`fold_5`, the trained checkpoints, and `rgb224_*.npy`. H1 needs only CSV/NPZ result files; H2/H3 also need the image cache. H2 needs Internet for fresh ImageNet weights; H3 loads existing trained checkpoints without downloading weights.

The next two cells write the complete, inspectable helper programs. Original baseline files remain read-only. New results go to a separate directory. If multiple result copies are attached, set `RESULTS_ROOT` explicitly.'''),
 code('%%writefile baseline_core.py\n'+core),code('%%writefile experiments.py\n'+experiment),
 code('''from pathlib import Path
from types import SimpleNamespace
import importlib, json, sys
import numpy as np
import pandas as pd
import torch
from IPython.display import display, Image
import experiments as exp
import baseline_core as core
importlib.reload(exp)

RESULTS_ROOT = None  # e.g. '/kaggle/input/my-saved-results/kundu_reproduction'
search = '/kaggle/input' if Path('/kaggle/input').exists() else str(Path.cwd().parent)
results, baseline_config = exp.locate_results(RESULTS_ROOT, search)
manifest, image_cache = exp.dataset(results)
print('Baseline results:', results)
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'MPS:', torch.backends.mps.is_available())
print('Images:', len(manifest), 'Class mapping: NORMAL=0, PNEUMONIA=1')
print('GPU names:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print('Source fingerprint:', baseline_config['fingerprint'])
''')]
def notebook(cells,path):
 nb=n.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
 n.validate(nb);n.write(nb,r/path)

cells=shared('H1: two-model ensemble and cost')
cells += [md('''## Prediction recorded in Milestone 3

**Primary hypothesis:** DenseNet-121 + ResNet-18 preserves accuracy within approximately 1–2 percentage points of the full ensemble, at roughly 33% less training time. This pair was named before the current experiment. Other pairs and individual backbones below are **exploratory**, not newly predeclared hypotheses.

One variable changes: remove GoogLeNet. The remaining models, splits, probabilities, and training-derived fusion strategy remain fixed. Reusing independently trained remaining models is sufficient; no new training is required.

We report both accuracy retention and training-cost reduction, even if their magnitudes differ from prediction. Component training time is measured from saved epoch histories, not a separately timed two-model run. Inference latency has not been measured.'''),
code('''out = Path('/kaggle/working/milestone4_h1') if Path('/kaggle/working').exists() else Path.cwd() / 'results_h1'
fold_results, summary, findings = exp.h1(results, out)
core.atomic_json(out / 'notebook_environment.json', dict(torch=torch.__version__, device='saved_probabilities_only'))
print('Saved new analysis to:', out)
'''),
code('''columns = ['accuracy_mean','accuracy_std','precision_weighted_mean','recall_binary_mean',
           'specificity_mean','f1_weighted_mean','auc_probability_mean','completed_folds']
view = summary[columns].copy()
for c in columns:
    if c != 'completed_folds': view[c] *= 100
print('Rates and SD shown in percent; sensitivity is pneumonia-class recall.')
display(view.round(4))
display(pd.DataFrame([findings]))
'''),
code('''display(Image(filename=str(out / 'experiment_design.png')))
display(Image(filename=str(out / 'h1_accuracy_and_cost.png')))
display(Image(filename=str(out / 'h1_confusion_matrices.png')))
'''),
md('''## Interpret the observed outcome

The numerical interpretation below is generated from the actual outputs. Accuracy retention supports the hypothesis on these folds; it is not a formal clinical noninferiority claim. The exact paired test is descriptive because images may share patients and duplicates. Multiple exploratory pairs must not be presented as independently confirmed hypotheses.'''),
code('''base = summary.loc['baseline_3']
pair = summary.loc['primary_DR']
print(f"Three models: {base.accuracy_mean*100:.2f}% ± {base.accuracy_std*100:.2f}%")
print(f"Predeclared two models: {pair.accuracy_mean*100:.2f}% ± {pair.accuracy_std*100:.2f}%")
print(f"Accuracy change: {findings['accuracy_gain_percentage_points']:+.3f} percentage points")
print(f"Component training-time reduction: {findings['component_training_reduction_percent']:.2f}% (original prediction ≈33%)")
print(f"Corrected vs baseline: {findings['corrected']}; newly wrong: {findings['regressed']}")
print(f"Descriptive exact paired McNemar p: {findings['exact_mcnemar_p']:.4f}")
print('A non-significant difference does not prove equivalence or noninferiority.')
weights = pd.read_csv(out / 'fusion_weights.csv')
display(weights)
print('Equal training-based weights explain why tanh fusion equals averaging in this run.')
display(pd.read_csv(out / 'error_overlap.csv'))
'''),
md('''## Inspect cases corrected or harmed by removing GoogLeNet

These images are selected after observing outcomes for failure analysis, not for choosing the model pair. Confidence numbers are model scores, not calibrated clinical probabilities. Visual differences do not establish why a classifier made a decision.'''),
code('''import matplotlib.pyplot as plt
preds = pd.read_csv(out / 'predictions.csv')
base = preds[preds.configuration == 'baseline_3'].set_index('relative_path')
pair = preds[preds.configuration == 'primary_DR'].set_index('relative_path').loc[base.index]
corrected = base.index[(base.prediction != base.label) & (pair.prediction == pair.label)].tolist()
regressed = base.index[(base.prediction == base.label) & (pair.prediction != pair.label)].tolist()
if image_cache is not None:
    cache = np.load(image_cache, mmap_mode='r')
    idmap = {name:i for i,name in enumerate(manifest.relative_path)}
    selected = [('Corrected',p) for p in corrected[:4]] + [('New error',p) for p in regressed[:4]]
    fig, axes = plt.subplots(2,4,figsize=(13,7))
    for ax in axes.flat: ax.axis('off')
    for ax,(kind,path) in zip(axes.flat,selected):
        ax.imshow(cache[idmap[path]], cmap='gray')
        ax.set_title(f"{kind}; true={'PNEUMONIA' if base.loc[path,'label'] else 'NORMAL'}\\n"
                     f"P(pneumonia): 3={base.loc[path,'p_pneumonia']:.3f}, 2={pair.loc[path,'p_pneumonia']:.3f}",fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'h1_corrected_and_regressed_cases.png',dpi=160)
    plt.close(fig)
    display(Image(filename=str(out / 'h1_corrected_and_regressed_cases.png')))
else:
    print('Image cache not attached; comparison metrics above are still complete.')
'''),
md('''## Explanation and limits

A plausible mechanism is redundancy: the remaining two backbones already capture much of the useful signal, while some GoogLeNet probabilities push near-threshold cases in the wrong direction. The corrected/regressed counts and error-overlap table support describing this trade-off, but they do not prove a unique causal mechanism.

Training-set perfection makes all tanh weights equal, so weighting cannot discount GoogLeNet in this run. Removing one of three models also does not guarantee a 33% time saving: backbones have different costs. Preserve the measured saving instead of assuming equal cost.

This is image-level cross-validation on one pediatric benchmark. Exact duplicates cross folds, patient independence is not established, and no external or clinical performance claim follows.'''),
code('''# Small presentation bundle: exclude large raw image caches / checkpoints.
import zipfile
archive = out.parent / 'milestone4_h1_results.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in out.rglob('*'):
        if p.is_file(): z.write(p, p.relative_to(out.parent))
print('Download this results archive:', archive)
''')]
notebook(cells,'01_H1_Ensemble_Ablation.ipynb')

cells=shared('H2: fine-tuning depth ablation')
cells += [md('''## Prediction and controlled change

The PDF predicts an intermediate fine-tuning depth recovers most of the full-tuning gain at lower cost. We test **0%, 25%, 50%, 100%** of backbone parameter-bearing leaf modules, unfrozen from the output end. The classifier head is always trained. Frozen BatchNorm running statistics stay fixed.

**Definition matters:** these fractions describe modules, not parameter percentages. Actual parameter counts are measured below. Every partial-depth arm starts fresh from ImageNet, using the same backbone/fold seed as the baseline. Starting from your already fully fine-tuned checkpoint would contaminate this ablation.

Before the new runs, operationalize “most”: report whether an intermediate arm recovers ≥90% of the frozen-to-full accuracy gain, remains within 1 percentage point of full accuracy, and lowers training time. These numeric criteria are new operational choices, not numbers originally stated in the slides.'''),
code('''import matplotlib.pyplot as plt
counts=[]
for name in core.MODEL_NAMES:
    for depth in [0,.25,.5,1]:
        model = core.make_model(name, pretrained=False)
        info = exp.apply_depth(model,name,depth)
        counts.append(dict(model=name,depth_percent=int(depth*100),
                           trainable_parameters=info['trainable_parameters'],
                           actual_backbone_parameter_percent=info['actual_backbone_parameter_fraction']*100))
        del model
counts = pd.DataFrame(counts)
display(counts)
fig, ax = plt.subplots(figsize=(8,4))
for name,g in counts.groupby('model'):
    ax.plot(g.depth_percent,g.actual_backbone_parameter_percent,'o-',label=name)
ax.set(xlabel='Unfrozen backbone modules (%)',ylabel='Actual trainable backbone parameters (%)',xticks=[0,25,50,100])
ax.legend();fig.tight_layout()
figure_path = Path.cwd() / 'h2_parameter_architecture.png'
fig.savefig(figure_path,dpi=170);plt.close(fig)
display(Image(filename=str(figure_path)))
print('This is a measured architecture diagram, NOT a model-accuracy result.')
'''),
md('''## Run the depth experiment

Set **RUN_H2 = True** to train. Default **FOLDS = [0]** is a pilot: nine new model fits plus reuse of the 100% baseline. Complete `[0,1,2,3,4]` for the five-fold experiment (45 new fits total). Completed models/checkpoints resume. Do not reduce epochs and still label the comparison controlled.

For cost comparison, use the same GPU type/count as the baseline (single Tesla T4) and batch size 16. Changing hardware means timing differences are descriptive rather than a pure effect of depth. Internet is required for initial ImageNet downloads.'''),
code('''RUN_H2 = False  # Set True on Kaggle when ready for new GPU training.
FOLDS = [0]    # Pilot. Change to [0,1,2,3,4] to complete the full comparison.
out = Path('/kaggle/working/milestone4_h2') if Path('/kaggle/working').exists() else Path.cwd() / 'results_h2'
args = SimpleNamespace(folds=FOLDS,device='auto',epochs=30,batch_size=16,
                       workers=2 if Path('/kaggle/working').exists() else 0,
                       fp32=False,seed=baseline_config['seed'])
if RUN_H2:
    fold_results, summary = exp.h2(results,out,args)
    core.atomic_json(out / 'notebook_environment.json',dict(torch=torch.__version__,device=str(exp.device_for('auto')),
                      gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]))
else:
    print('H2 training has not been launched by this cell. No depth accuracy scores are invented.')
'''),
code('''if (out / 'metrics_by_fold.csv').exists():
    fold_results = pd.read_csv(out / 'metrics_by_fold.csv')
    summary = pd.read_csv(out / 'metrics_summary.csv',index_col=0)
    display(summary)
    display(Image(filename=str(out / 'h2_depth_accuracy_cost.png')))
    # Compare each depth on a matched fold; incomplete grids are excluded explicitly.
    complete=[]
    for fold,g in fold_results.groupby('fold'):
        if set(g.depth_percent) != {0,25,50,100}:
            print(f'Fold {fold} incomplete; excluded from hypothesis interpretation.'); continue
        v = g.set_index('depth_percent')
        gain = v.loc[100,'accuracy'] - v.loc[0,'accuracy']
        for depth in [25,50]:
            complete.append(dict(fold=fold,depth=depth,
                gain_recovered=(v.loc[depth,'accuracy']-v.loc[0,'accuracy'])/gain if gain>0 else np.nan,
                gap_to_full_percentage_points=(v.loc[100,'accuracy']-v.loc[depth,'accuracy'])*100,
                time_reduction_percent=(1-v.loc[depth,'component_train_seconds']/v.loc[100,'component_train_seconds'])*100))
    criteria = pd.DataFrame(complete)
    display(criteria)
    criteria.to_csv(out / 'hypothesis_criteria.csv',index=False)
    print('One fold is a pilot. Lower cost / comparable accuracy must be judged from the measured table.')
else:
    print('PENDING: execute the training cell to populate H2 tables and figures.')
'''),
md('''## What could happen, and how to explain it

- Partial tuning may match full tuning: pretrained lower-level features could already be useful, while upper layers adapt to X-rays.
- Frozen features may underperform: ImageNet features and medical-image features differ, leaving only the head trainable may be insufficient.
- Full tuning may still win: domain adaptation may require changes throughout the network.
- Partial tuning may save less time than expected: frozen layers still require a forward pass, and the last modules may contain most parameters.

These are mechanisms to investigate, not observed results until the experiment finishes. If intermediate tuning improves accuracy or time, do not attribute the cause solely to parameter count; BatchNorm handling, representation adaptation and hardware all matter. Do not tune depth on outer-test scores and then report the winning depth as independently validated.'''),md(plan)]
notebook(cells,'02_H2_Fine_Tuning_Depth.ipynb')

cells=shared('H3: five-view test-time augmentation')
cells += [md('''## Prediction and fixed views

The PDF predicts TTA can improve accuracy/F1 with no retraining. Here, five views are fixed **before viewing new outcomes**: identity, ±5° rotations, and ±4-pixel horizontal translations. There are no flips. Probability averages are formed within each model, then fused with its original training-derived weight.

All weights and checkpoints remain fixed. Views can help by reducing sensitivity to small positioning changes, or hurt by interpolation, border artifacts, and altered evidence. We report either outcome. **Zero retraining does not mean zero inference cost**: this uses five forwards per image per model.

The new identity pass is compared with saved baseline probabilities to detect reconstruction/preprocessing problems. Paired TTA comparisons use the identity pass on the same runtime/device, so small FP32/FP16 differences do not get mistaken for an augmentation effect.'''),
code('''RUN_H3 = True
FOLDS = [0,1,2,3,4]  # For a fast smoke/pilot, choose [0], and label it as one fold.
out = Path('/kaggle/working/milestone4_h3') if Path('/kaggle/working').exists() else Path.cwd() / 'results_h3_mps'
args = SimpleNamespace(folds=FOLDS,device='auto',epochs=30,batch_size=16,
                       workers=2 if Path('/kaggle/working').exists() else 0,
                       fp32=False,seed=baseline_config['seed'])
if RUN_H3:
    fold_results, summary = exp.h3(results,out,args)
    core.atomic_json(out / 'notebook_environment.json',dict(torch=torch.__version__,device=str(exp.device_for('auto')),
                      gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]))
else:
    print('Not launching inference. Existing outputs, if present, can be reviewed below.')
'''),
code('''if (out / 'metrics_summary.csv').exists():
    summary = pd.read_csv(out / 'metrics_summary.csv',index_col=0)
    columns=['accuracy_mean','accuracy_std','f1_weighted_mean','recall_binary_mean','specificity_mean','auc_probability_mean']
    display((summary[columns]*100).round(4))
    print('Completed folds:', summary.completed_folds.to_dict())
    for fig in ['h3_view_examples.png','h3_accuracy_and_inference_cost.png']:
        display(Image(filename=str(out / fig)))
    print('Identity reconstruction checks against saved GPU baseline:')
    for p in sorted(out.glob('fold_*/identity_reproduction_check.json')):
        print(p.parent.name,json.loads(p.read_text()))
    delta = (summary.loc['tta_5views',columns]-summary.loc['single_pass',columns])*100
    print('TTA minus same-device identity, percentage points:')
    display(delta)
    improves_both = delta.accuracy_mean>0 and delta.f1_weighted_mean>0
    print('Accuracy AND weighted F1 improve:', improves_both)
    print('A measured directional change is not by itself statistical confirmation.')
    times=pd.concat([pd.read_csv(p) for p in out.glob('fold_*/inference_times.csv')])
    print('Measured transform+normalize+forward time ratio:',times.tta_seconds.sum()/times.single_seconds.sum())
else:
    print('PENDING: run inference before reporting TTA scores.')
'''),
code('''# Corrections, regressions, and uncertainty; no checkpoint or augmentation tuning.
if (out / 'metrics_summary.csv').exists():
    ys=[];ps=[];pt=[]
    for f in sorted(out.glob('fold_*')):
        if not (f / 'single_pass_predictions.csv').exists(): continue
        s=pd.read_csv(f / 'single_pass_predictions.csv')
        t=pd.read_csv(f / 'tta_5views_predictions.csv')
        assert s.relative_path.tolist()==t.relative_path.tolist()
        ys.extend(s.label);ps.extend(s[['p_normal','p_pneumonia']].to_numpy());pt.extend(t[['p_normal','p_pneumonia']].to_numpy())
    paired=exp.paired_outcome(np.array(ys),np.array(ps),np.array(pt))
    display(pd.DataFrame([paired]))
    core.atomic_json(out / 'pooled_paired_outcome.json',paired)
    print('Exact image-level test is descriptive; duplicate/patient correlations limit interpretation.')
'''),
md('''## Interpretation boundaries

If TTA increases sensitivity but decreases specificity, describe the trade-off rather than calling it an unqualified improvement. If it worsens accuracy/F1, the proposed benefit was not supported for these fixed views; do not remove unhelpful views after seeing test scores and call the revised score confirmatory.

The baseline has no independent held-out validation predictions, so these artifacts cannot establish that TTA closes a validation-to-test gap. They test paired out-of-fold performance. Timings include transforms, normalization and forward passes, excluding shared loading/transfer; they are not a complete deployment latency benchmark. Across-session/GPU timings are not directly comparable.'''),md(plan)]
notebook(cells,'03_H3_Test_Time_Augmentation.ipynb')
print('Built three self-contained notebooks.')
