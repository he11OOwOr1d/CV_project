"""Kundu et al. 2021 Kermany ensemble reproduction. See accompanying README."""
from __future__ import annotations
import argparse
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import models
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             classification_report, roc_curve)
from sklearn.model_selection import StratifiedKFold

MODEL_NAMES = ('googlenet', 'resnet18', 'densenet121')
CLASSES = ('NORMAL', 'PNEUMONIA')
PAPER = dict(accuracy=.9881, precision_weighted=.9882, recall_weighted=.9880,
             f1_weighted=.9879, auc_hard=.9835)
AUTHOR_COMMIT = 'a071f3eebd30af4970fa0bfbf4d65b8b401d6874'


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_root(search, explicit=None):
    if explicit:
        roots = [Path(explicit)]
    else:
        search = Path(search)
        roots = sorted({p.parent for p in search.rglob('train')
                        if p.is_dir() and (p/'NORMAL').is_dir()
                        and (p/'PNEUMONIA').is_dir()
                        and (p.parent/'test'/'NORMAL').is_dir()})
    if len(roots) != 1:
        raise ValueError(f'Found {len(roots)} candidate CXR roots: {roots}. '
                         'Set --data-root to ONE directory containing train/test. '
                         'Do not select the OCT folder or combine duplicate releases.')
    return roots[0].resolve()


def scan_images(root):
    rows = []
    for split in ('train', 'val', 'test'):
        for label, name in enumerate(CLASSES):
            for path in sorted((root/split/name).glob('*')):
                if path.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                    rows.append(dict(path=str(path), relative_path=str(path.relative_to(root)),
                                     original_split=split, label=label, class_name=name))
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f'No chest X-ray images found at {root}')
    counts = df.label.value_counts().to_dict()
    if len(df) != 5856 or counts != {0: 1583, 1: 4273}:
        raise ValueError(f'Expected 5,856 images (1,583 NORMAL / 4,273 PNEUMONIA), '
                         f'found {len(df)} and {counts}. Inspect the selected dataset.')
    return df


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def prepare_cache(df, out):
    """Decode JPEG once; preserve RGB conversion and direct bilinear 224x224 resize."""
    hashes = []
    signature = hashlib.sha256()
    for row in df.itertuples():
        digest = hashlib.sha256(Path(row.path).read_bytes()).hexdigest()
        hashes.append(digest)
        signature.update(f'{row.relative_path}:{row.label}:{digest}\n'.encode())
    df = df.copy()
    df['sha256'] = hashes
    fingerprint = signature.hexdigest()
    df.to_csv(out/'manifest.csv', index=False)
    duplicates = df[df.duplicated('sha256', keep=False)]
    duplicates.to_csv(out/'exact_duplicate_images.csv', index=False)
    print(f'Content fingerprint: {fingerprint}; exact duplicate excess: '
          f'{len(df)-df.sha256.nunique()} (preserved for paper comparison)', flush=True)
    cache_path = out/f'rgb224_{fingerprint[:16]}.npy'
    if not cache_path.exists():
        tmp = cache_path.with_suffix('.partial.npy')
        cache = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint8,
                                          shape=(len(df),224,224,3))
        for i, row in enumerate(df.itertuples()):
            with Image.open(row.path) as im:
                cache[i] = np.asarray(im.convert('RGB').resize((224,224), Image.Resampling.BILINEAR))
        cache.flush()
        del cache
        tmp.replace(cache_path)
    return df, cache_path, fingerprint


class CachedImages(Dataset):
    def __init__(self, cache_path, labels, indices):
        self.cache_path = str(cache_path)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.cache = None
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index):
        if self.cache is None:
            self.cache = np.load(self.cache_path, mmap_mode='r')
        i = self.indices[index]
        # Copy because mmap is read-only; normalize on GPU, not in each worker.
        x = torch.from_numpy(np.array(self.cache[i], copy=True)).permute(2,0,1)
        return x, int(self.labels[i])


def loader(cache, labels, indices, args, shuffle=False):
    return DataLoader(CachedImages(cache, labels, indices), batch_size=args.batch_size,
                      shuffle=shuffle, num_workers=args.workers,
                      pin_memory=torch.cuda.is_available(),
                      persistent_workers=args.workers > 0,
                      generator=torch.Generator().manual_seed(args.seed))


def make_model(name, pretrained=True):
    if name == 'googlenet':
        model = models.googlenet(weights=models.GoogLeNet_Weights.IMAGENET1K_V1
                                if pretrained else None,
                                **({'init_weights': False} if pretrained else
                                   {'aux_logits': False, 'init_weights': False}))
        # The pretrained builder enables its historical input transform by default.
        # Keep it, as in the authors' models.googlenet(pretrained=True) convention.
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif name == 'resnet18':
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1
                               if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif name == 'densenet121':
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1
                                  if pretrained else None)
        model.classifier = nn.Linear(model.classifier.in_features, 2)
    else:
        raise ValueError(name)
    return model


def normalize(x, device):
    x = x.to(device, non_blocking=True).float().div_(255)
    mean = x.new_tensor([.485,.456,.406]).view(1,3,1,1)
    std = x.new_tensor([.229,.224,.225]).view(1,3,1,1)
    return (x-mean)/std


def amp_context(device, enabled):
    return torch.autocast(device_type='cuda', dtype=torch.float16) if enabled else contextlib.nullcontext()


@torch.inference_mode()
def predict(model, batches, device, amp):
    model.eval()
    result = []
    for x, _ in batches:
        with amp_context(device, amp):
            logits = model(normalize(x, device))
        result.append(logits.float().softmax(1).cpu().numpy())
    return np.concatenate(result)


def metric_values(labels, probabilities):
    pred = probabilities.argmax(1)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0,1]).ravel()
    result = {'accuracy': float(accuracy_score(labels,pred)),
              'auc_probability': float(roc_auc_score(labels,probabilities[:,1])),
              'auc_hard': float(roc_auc_score(labels,pred)),
              'average_precision': float(average_precision_score(labels,probabilities[:,1])),
              'specificity': float(tn/(tn+fp))}
    for avg in ('binary','macro','weighted'):
        for name, func in [('precision',precision_score),('recall',recall_score),('f1',f1_score)]:
            result[f'{name}_{avg}'] = float(func(labels,pred,average=avg,zero_division=0))
    return result


def fusion_weight(labels, probabilities):
    # Faithful to author's ensemble.py: binary P/R/F1 and hard-label ROC-AUC.
    m = metric_values(labels, probabilities)
    return float(np.tanh([m['precision_binary'],m['recall_binary'],
                          m['f1_binary'],m['auc_hard']]).sum())


def train_one(name, fold, train_loader, args, device, work):
    seed_everything(args.seed+fold*100+MODEL_NAMES.index(name))
    train_loader.generator.manual_seed(args.seed+fold*100+MODEL_NAMES.index(name))
    model = make_model(name).to(device)
    if args.multi_gpu and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=.1, patience=3)
        if args.scheduler == 'plateau' else
        torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=.1))
    amp = device.type == 'cuda' and not args.fp32
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    checkpoint = work/f'{name}_last.pt'
    history = []
    start = 0
    if checkpoint.exists():
        # Only load checkpoints generated by this script / trusted prior runs.
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        start, history = saved['epoch']+1, saved['history']
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        train_loader.generator.set_state(saved['loader_rng'])
        print(f'Resuming fold {fold+1} {name} at epoch {start+1}', flush=True)
    criterion = nn.CrossEntropyLoss()  # No class weighting, oversampling, or smoothing.
    for epoch in range(start, args.epochs):
        model.train()
        total_loss = 0.; correct = 0; count = 0
        started = time.time()
        lr = optimizer.param_groups[0]['lr']
        for x, y in train_loader:
            x, y = normalize(x,device), y.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device,amp):
                logits = model(x)
                loss = criterion(logits,y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()*len(y)
            correct += (logits.argmax(1)==y).sum().item()
            count += len(y)
        epoch_loss = total_loss/count
        if args.scheduler == 'plateau':
            scheduler.step(epoch_loss)
        else:
            scheduler.step()
        record = dict(epoch=epoch+1,loss=epoch_loss,accuracy=correct/count,
                      lr=lr,seconds=time.time()-started)
        history.append(record)
        print(f'Fold {fold+1}/5 {name:12s} epoch {epoch+1:02d}/{args.epochs} '
              f'loss={epoch_loss:.4f} train_acc={correct/count:.4%} '
              f'lr={lr:g} {record["seconds"]:.1f}s', flush=True)
        # Outer-test images are NEVER evaluated to choose epochs, LR, or checkpoint.
        tmp = checkpoint.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
                        epoch=epoch,history=history,torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                        loader_rng=train_loader.generator.get_state()), tmp)
        tmp.replace(checkpoint)
        pd.DataFrame(history).to_csv(work/f'{name}_history.csv',index=False)
    return model, amp


def run(args):
    if args.epochs != 30:
        warnings.warn('Epoch count differs from the paper; do not label this a full reproduction.')
    out = Path(args.output).resolve()
    out.mkdir(parents=True,exist_ok=True)
    root = discover_root(args.search_root,args.data_root)
    df = scan_images(root)
    print(df.groupby(['original_split','class_name']).size(), flush=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda' and not args.audit_only:
        raise RuntimeError('Enable a Kaggle GPU accelerator before training (or use --audit-only).')
    torch.set_num_threads(max(1,min(4,os.cpu_count() or 1)))
    torch.backends.cudnn.benchmark = not args.deterministic
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    df, cache, fingerprint = prepare_cache(df,out)
    labels = df.label.to_numpy()
    folds = list(StratifiedKFold(5,shuffle=True,random_state=args.seed).split(np.zeros(len(df)),labels))
    df['fold'] = -1
    for fold, (_, test_idx) in enumerate(folds):
        df.loc[test_idx,'fold'] = fold
    df.to_csv(out/'manifest.csv',index=False)
    duplicates = df.groupby('sha256').filter(lambda g: g.fold.nunique()>1)
    duplicates.to_csv(out/'cross_fold_exact_duplicates.csv',index=False)
    print(f'Images in exact-duplicate groups spanning folds: {len(duplicates)}. '
          'Image-level CV is the paper-comparison protocol, not patient-isolated validation.',flush=True)
    config = dict(seed=args.seed,epochs=args.epochs,batch_size=args.batch_size,
                  scheduler=args.scheduler,fp32=args.fp32,multi_gpu=args.multi_gpu,
                  deterministic=args.deterministic,fingerprint=fingerprint,
                  protocol='pooled_5fold_fixed_final_epoch',models=list(MODEL_NAMES),
                  torch=torch.__version__,torchvision=torchvision.__version__)
    config_path=out/'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Output contains a different configuration. Select a NEW --output directory.')
    atomic_json(config_path,config)
    atomic_json(out/'environment.json',dict(device=str(device),
                gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                author_commit=AUTHOR_COMMIT,argv=vars(args)))
    if args.audit_only:
        print('Audit completed; no models trained.',flush=True)
        return
    print(f'Device: {device}; GPUs: {torch.cuda.device_count()}; '
          '30 epochs x 3 models x 5 folds = 450 model-epochs.',flush=True)
    all_rows=[]
    for fold in args.folds:
        train_idx, test_idx=folds[fold]
        work=out/f'fold_{fold+1}'
        work.mkdir(exist_ok=True)
        train_batches=loader(cache,labels,train_idx,args,shuffle=True)
        train_eval=loader(cache,labels,train_idx,args)
        test_eval=loader(cache,labels,test_idx,args)
        test_probs=[]; weights=[]
        for name in MODEL_NAMES:
            saved_probs=work/f'{name}_probabilities.npz'
            if saved_probs.exists():
                with np.load(saved_probs) as z:
                    assert np.array_equal(z['train_idx'],train_idx)
                    assert np.array_equal(z['test_idx'],test_idx)
                    p_train,p_test=z['train_prob'],z['test_prob']
                print(f'Reusing completed fold {fold+1} {name}',flush=True)
            else:
                model,amp=train_one(name,fold,train_batches,args,device,work)
                p_train=predict(model,train_eval,device,amp)
                p_test=predict(model,test_eval,device,amp)
                tmp=saved_probs.with_suffix('.partial.npz')
                np.savez_compressed(tmp,train_idx=train_idx,test_idx=test_idx,
                                    train_prob=p_train,test_prob=p_test)
                tmp.replace(saved_probs)
                del model
                gc.collect()
                torch.cuda.empty_cache()
            w=fusion_weight(labels[train_idx],p_train)
            weights.append(w); test_probs.append(p_test)
            row=dict(fold=fold+1,model=name,**metric_values(labels[test_idx],p_test))
            atomic_json(work/f'{name}_metrics.json',row)
        ensemble=np.average(np.stack(test_probs),axis=0,weights=weights)
        row=dict(fold=fold+1,model='ensemble',**metric_values(labels[test_idx],ensemble))
        atomic_json(work/'ensemble_metrics.json',row)
        atomic_json(work/'fusion_weights.json',dict(zip(MODEL_NAMES,weights)))
        preds=df.iloc[test_idx].copy()
        preds['p_normal']=ensemble[:,0]; preds['p_pneumonia']=ensemble[:,1]
        preds['prediction']=ensemble.argmax(1)
        preds.to_csv(work/'ensemble_predictions.csv',index=False)
        report=classification_report(labels[test_idx],ensemble.argmax(1),
                    labels=[0,1],target_names=CLASSES,digits=5,zero_division=0)
        (work/'classification_report.txt').write_text(report)
        print(f'Fold {fold+1}:\n{report}',flush=True)
        plot_fold(labels[test_idx],ensemble,work)
        all_rows.append(row)
        del train_batches,train_eval,test_eval
    # Include previously completed folds when runs are split across Kaggle sessions.
    rows=[json.loads(p.read_text()) for p in sorted(out.glob('fold_*/ensemble_metrics.json'))]
    table=pd.DataFrame(rows).sort_values('fold')
    table.to_csv(out/'fold_metrics.csv',index=False)
    summary=pd.DataFrame({'mean':table.drop(columns=['fold','model']).mean(),
                          'std_population':table.drop(columns=['fold','model']).std(ddof=0)})
    summary.to_csv(out/'summary.csv')
    print(f'Completed folds: {len(rows)}/5. Metrics below are proportions.\n{summary}',flush=True)
    if len(rows)==5:
        joined=pd.concat([pd.read_csv(p) for p in sorted(out.glob('fold_*/ensemble_predictions.csv'))])
        assert len(joined)==5856 and joined.relative_path.nunique()==5856
        joined.to_csv(out/'out_of_fold_predictions.csv',index=False)
        atomic_json(out/'pooled_oof_metrics.json',metric_values(joined.label.to_numpy(),
                           joined[['p_normal','p_pneumonia']].to_numpy()))
        compare=pd.DataFrame([dict(metric=k,paper_percent=v*100,
                        reproduced_mean_percent=summary.loc[k,'mean']*100,
                        reproduced_std_percent=summary.loc[k,'std_population']*100)
                        for k,v in PAPER.items()])
        compare['difference_percentage_points']=compare.reproduced_mean_percent-compare.paper_percent
        compare.to_csv(out/'paper_comparison.csv',index=False)
        print('Comparison uses weighted P/R/F1 as a reporting convention; paper averaging is ambiguous.\n',compare,flush=True)


def plot_fold(y,p,work):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    ConfusionMatrixDisplay.from_predictions(y,p.argmax(1),display_labels=CLASSES,
                                            ax=axes[0],colorbar=False)
    fpr,tpr,_=roc_curve(y,p[:,1])
    axes[1].plot(fpr,tpr,label=f'Probability ROC AUC = {roc_auc_score(y,p[:,1]):.4f}')
    axes[1].plot([0,1],[0,1],'--',color='gray')
    axes[1].set(xlabel='False positive rate',ylabel='True positive rate')
    axes[1].legend()
    fig.tight_layout(); fig.savefig(work/'evaluation.png',dpi=150); plt.close(fig)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',default=None)
    p.add_argument('--search-root',default='/kaggle/input')
    p.add_argument('--output',default='/kaggle/working/kundu_reproduction')
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--folds',nargs='+',type=int,choices=range(5),default=list(range(5)),
                   help='Zero-based folds. Full result requires 0 1 2 3 4.')
    p.add_argument('--scheduler',choices=['plateau','step'],default='plateau')
    p.add_argument('--fp32',action='store_true',help='Disable mixed precision.')
    p.add_argument('--multi-gpu',action='store_true',help='Optional DataParallel; changes per-GPU batch statistics.')
    p.add_argument('--deterministic',action='store_true')
    p.add_argument('--audit-only',action='store_true')
    return p


if __name__=='__main__':
    run(parser().parse_args())
