"""Milestone 4 experiments; baseline results are read-only."""
from __future__ import annotations
import argparse,contextlib,gc,hashlib,json,math,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.transforms import functional as TF, InterpolationMode
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay,roc_curve
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import baseline_core as core

NAMES=core.MODEL_NAMES
GROUPS={'baseline_3':NAMES,'primary_DR':('densenet121','resnet18'),
        'exploratory_GR':('googlenet','resnet18'),
        'exploratory_GD':('googlenet','densenet121'),
        **{f'single_{x}':(x,) for x in NAMES}}


def locate_results(explicit=None,search='/kaggle/input'):
    if explicit:
        candidates=[Path(explicit)]
    else:
        candidates=sorted({p.parent for p in Path(search).rglob('config.json')
                           if (p.parent/'manifest.csv').is_file()
                           and (p.parent/'fold_1').is_dir()
                           and '__MACOSX' not in p.parts})
    if len(candidates)!=1:
        raise ValueError(f'Expected one saved reproduction folder, found {candidates}. '
                         'Set RESULTS_ROOT to the folder containing config.json and fold_1.')
    r=candidates[0].resolve()
    config=json.loads((r/'config.json').read_text())
    if config['models']!=list(NAMES) or config['protocol']!='pooled_5fold_fixed_final_epoch':
        raise ValueError('Unexpected baseline protocol. This experiment expects your saved reproduction.')
    return r,config


def dataset(r,need_cache=False):
    m=pd.read_csv(r/'manifest.csv')
    assert len(m)==5856 and m.relative_path.is_unique
    assert m.label.value_counts().to_dict()=={1:4273,0:1583}
    assert set(m.fold)==set(range(5))
    caches=list(r.glob('rgb224_*.npy'))
    if need_cache and len(caches)!=1:
        raise ValueError('Attach the full baseline output, including its rgb224_*.npy image cache.')
    cache=caches[0] if len(caches)==1 else None
    if need_cache:
        a=np.load(cache,mmap_mode='r');assert a.shape==(5856,224,224,3) and a.dtype==np.uint8
    return m,cache


def stable_fingerprint(r):
    return json.loads((r/'config.json').read_text())['fingerprint']


def setup_output(out,r,settings):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    settings=dict(settings,baseline_fingerprint=stable_fingerprint(r),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    settings=json.loads(json.dumps(settings))
    p=out/'experiment_config.json'
    if p.exists() and json.loads(p.read_text())!=settings:
        raise ValueError('Configuration changed; use a new output directory.')
    core.atomic_json(p,settings)
    return out


def baseline_probs(r,m,fold,name):
    train_idx=np.flatnonzero(m.fold.to_numpy()!=fold)
    test_idx=np.flatnonzero(m.fold.to_numpy()==fold)
    with np.load(r/f'fold_{fold+1}'/f'{name}_probabilities.npz') as z:
        assert np.array_equal(z['train_idx'],train_idx)
        assert np.array_equal(z['test_idx'],test_idx)
        pt,pe=z['train_prob'].copy(),z['test_prob'].copy()
    assert np.isfinite(pt).all() and np.isfinite(pe).all()
    assert np.allclose(pt.sum(1),1,atol=1e-5) and np.allclose(pe.sum(1),1,atol=1e-5)
    return train_idx,test_idx,pt,pe


def save_summary(rows,out,stem='metrics'):
    table=pd.DataFrame(rows).sort_values(['configuration','fold'])
    table.to_csv(out/f'{stem}_by_fold.csv',index=False)
    numeric=[c for c in table.columns if c not in ('configuration','fold') and pd.api.types.is_numeric_dtype(table[c])]
    summary=table.groupby('configuration')[numeric].agg(['mean',lambda x:x.std(ddof=0)])
    summary.columns=[f'{a}_{"std" if b=="<lambda_0>" else b}' for a,b in summary.columns]
    summary['completed_folds']=table.groupby('configuration').fold.nunique()
    summary.to_csv(out/f'{stem}_summary.csv')
    return table,summary


def plot_flow(out):
    fig,ax=plt.subplots(figsize=(13,5));ax.set(xlim=(0,13),ylim=(0,5));ax.axis('off')
    boxes=[(0.3,2.0,2.4,1,'Saved baseline\n5 identical outer folds','#e4edf5'),
           (3.5,3.4,2.8,1,'H1: remove GoogLeNet\nreuse probabilities','#e0f1eb'),
           (3.5,1.9,2.8,1,'H2: vary trainable depth\nfresh ImageNet starts','#fff0d9'),
           (3.5,.4,2.8,1,'H3: average five views\nreuse fixed checkpoints','#eee6f5'),
           (8.0,1.9,4.3,1,'Paired held-out evaluation\nmetrics + cost + failure cases','#e4edf5')]
    for x,y,w,h,label,color in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08',facecolor=color,edgecolor='#44576b'))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=11)
    for y in (3.9,2.4,.9):
        ax.add_patch(FancyArrowPatch((2.8,2.5),(3.4,y),arrowstyle='->',mutation_scale=13,color='#44576b'))
        ax.add_patch(FancyArrowPatch((6.4,y),(7.9,2.4),arrowstyle='->',mutation_scale=13,color='#44576b'))
    ax.text(6.5,4.85,'Milestone 4: change one factor per experiment',ha='center',fontsize=15,weight='bold')
    ax.text(6.5,.05,'No test-fold tuning • same labels and splits • report pending experiments explicitly',ha='center',fontsize=10)
    fig.tight_layout();fig.savefig(out/'experiment_design.png',dpi=160);plt.close(fig)


def paired_outcome(y,baseline,new):
    b=baseline.argmax(1)==y;n=new.argmax(1)==y
    corrected=int((~b&n).sum());regressed=int((b&~n).sum());discordant=corrected+regressed
    return dict(corrected=corrected,regressed=regressed,net_fewer_errors=corrected-regressed,
                exact_mcnemar_p=float(binomtest(corrected,discordant,.5).pvalue) if discordant else 1.)


def h1(r,out):
    m,_=dataset(r);out=setup_output(out,r,dict(experiment='H1',groups=GROUPS))
    rows=[];allprobs={g:[] for g in GROUPS};alllabels=[];prediction_rows=[];weight_rows=[];time_rows=[]
    for fold in range(5):
        base={};w={};cost={}
        for name in NAMES:
            tr,te,pt,pe=baseline_probs(r,m,fold,name);base[name]=pe
            w[name]=core.fusion_weight(m.label.to_numpy()[tr],pt)
            h=pd.read_csv(r/f'fold_{fold+1}'/f'{name}_history.csv')
            assert list(h.epoch)==list(range(1,31))
            cost[name]=float(h.seconds.sum())
        for name in NAMES:
            weight_rows.append(dict(fold=fold+1,model=name,raw_weight=w[name],normalized_weight=w[name]/sum(w.values())))
        y=m.label.to_numpy()[te];alllabels.extend(y)
        for label,names in GROUPS.items():
            p=np.average(np.stack([base[n] for n in names]),axis=0,weights=[w[n] for n in names])
            rows.append(dict(configuration=label,fold=fold+1,**core.metric_values(y,p),
                             component_train_seconds=sum(cost[n] for n in names)))
            allprobs[label].append(p)
            q=m.iloc[te][['relative_path','label','fold','sha256']].copy()
            q['configuration']=label;q['p_normal']=p[:,0];q['p_pneumonia']=p[:,1]
            q['prediction']=p.argmax(1);prediction_rows.append(q)
        time_rows.append(dict(fold=fold+1,baseline_seconds=sum(cost.values()),
                              primary_seconds=cost['densenet121']+cost['resnet18']))
    table,summary=save_summary(rows,out)
    pd.DataFrame(weight_rows).to_csv(out/'fusion_weights.csv',index=False)
    pd.concat(prediction_rows).to_csv(out/'predictions.csv',index=False)
    y=np.asarray(alllabels);pooled={g:np.concatenate(v) for g,v in allprobs.items()}
    # Exact paired test is descriptive: patients/duplicates may violate independent-image assumptions.
    paired=paired_outcome(y,pooled['baseline_3'],pooled['primary_DR'])
    baseline_time=sum(t['baseline_seconds'] for t in time_rows)
    pair_time=sum(t['primary_seconds'] for t in time_rows)
    gain=float(summary.loc['primary_DR','accuracy_mean']-summary.loc['baseline_3','accuracy_mean'])
    findings=dict(primary_mean_accuracy=summary.loc['primary_DR','accuracy_mean'],
                  baseline_mean_accuracy=summary.loc['baseline_3','accuracy_mean'],
                  accuracy_gain_percentage_points=gain*100,baseline_component_hours=baseline_time/3600,
                  primary_component_hours=pair_time/3600,
                  component_training_reduction_percent=(1-pair_time/baseline_time)*100,
                  accuracy_retention_within_2pp=bool(gain>=-.02),
                  predicted_33_percent_training_reduction_met=bool(1-pair_time/baseline_time>=.33),
                  inference_cost_status='Not measured; two models need fewer forward passes, but no latency claim.',
                  caveat='All pair choices except predeclared DenseNet+ResNet are exploratory. '
                         'Paired p-value assumes independent images, not independently validated here.',**paired)
    core.atomic_json(out/'primary_findings.json',findings)
    plot_flow(out)
    fig,axes=plt.subplots(1,3,figsize=(16,4.6))
    labels=['single_googlenet','single_resnet18','single_densenet121','baseline_3','primary_DR']
    v=summary.loc[labels]
    axes[0].barh(['GoogLeNet','ResNet-18','DenseNet-121','3-model baseline','2-model H1'],
                 v.accuracy_mean*100,xerr=v.accuracy_std*100,color=['#95a9bf']*3+['#386a94','#26836a'],capsize=3)
    axes[0].set(xlim=(97,99.2),xlabel='Accuracy (%) ± fold SD');axes[0].invert_yaxis()
    piv=table[table.configuration.isin(['baseline_3','primary_DR'])].pivot(index='fold',columns='configuration',values='accuracy')
    axes[1].plot(piv.index,piv.baseline_3*100,'o-',label='3-model baseline')
    axes[1].plot(piv.index,piv.primary_DR*100,'o-',label='2-model H1')
    axes[1].set(xlabel='Outer fold',ylabel='Accuracy (%)',xticks=range(1,6));axes[1].legend()
    axes[2].bar(['3 models','2 models'],[baseline_time/3600,pair_time/3600],color=['#386a94','#26836a'])
    axes[2].set(ylabel='Summed component training hours',title='Timing excludes inference / saving overhead')
    fig.tight_layout();fig.savefig(out/'h1_accuracy_and_cost.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,g,title in zip(axes,['baseline_3','primary_DR'],['Three-model baseline','Two-model H1']):
        ConfusionMatrixDisplay.from_predictions(y,pooled[g].argmax(1),display_labels=core.CLASSES,ax=ax,colorbar=False,cmap='Blues')
        ax.set_title(title)
    fig.tight_layout();fig.savefig(out/'h1_confusion_matrices.png',dpi=170);plt.close(fig)
    # Per-model error overlap supplies evidence for a diversity explanation.
    single={n:pooled[f'single_{n}'].argmax(1)!=y for n in NAMES}
    overlaps=[]
    for a in NAMES:
        for b in NAMES:
            overlaps.append(dict(model_a=a,model_b=b,both_wrong=int((single[a]&single[b]).sum()),
                                  a_wrong_b_correct=int((single[a]&~single[b]).sum())))
    pd.DataFrame(overlaps).to_csv(out/'error_overlap.csv',index=False)
    print(json.dumps(findings,indent=2),flush=True)
    return table,summary,findings


def apply_depth(model,name,fraction):
    """Freeze complete parameter-bearing leaf modules, not arbitrary parameter slices."""
    head='classifier' if name=='densenet121' else 'fc'
    for p in model.parameters():p.requires_grad=False
    candidates=[(n,m) for n,m in model.named_modules()
                if n!=head and not n.startswith(head+'.')
                and any(True for _ in m.parameters(recurse=False))]
    take=int(math.ceil(len(candidates)*fraction))
    chosen=candidates[-take:] if take else []
    for _,module in chosen:
        for p in module.parameters(recurse=False):p.requires_grad=True
    for p in getattr(model,head).parameters():p.requires_grad=True
    total=sum(p.numel() for p in model.parameters());trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_total=sum(p.numel() for n,p in model.named_parameters() if n.split('.')[0]!=head)
    backbone_trainable=sum(p.numel() for n,p in model.named_parameters() if n.split('.')[0]!=head and p.requires_grad)
    return dict(requested_backbone_module_fraction=fraction,backbone_parameterized_modules=len(candidates),
                unfrozen_backbone_modules=take,total_parameters=total,trainable_parameters=trainable,
                actual_backbone_parameter_fraction=backbone_trainable/backbone_total,
                unfrozen_module_names=[n for n,_ in chosen])


def freeze_bn_stats(model):
    # requires_grad=False alone does not freeze BatchNorm running mean/variance.
    for mod in model.modules():
        if isinstance(mod,nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in mod.parameters()):
            mod.eval()


def device_for(requested):
    if requested=='auto':
        requested='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if requested=='cuda' and not torch.cuda.is_available():raise RuntimeError('Enable Kaggle GPU.')
    return torch.device(requested)


def load_baseline_checkpoint(r,fold,name,device):
    # Construct without downloading ImageNet weights; complete trained state follows.
    model=core.make_model(name,pretrained=False)
    if name=='googlenet':model.transform_input=True
    ck=torch.load(r/f'fold_{fold+1}'/f'{name}_last.pt',map_location='cpu',weights_only=False)
    state={key.removeprefix('module.'):v for key,v in ck['model'].items()}
    assert ck['epoch']==29,'Expected completed baseline epoch 30.'
    model.load_state_dict(state);return model.to(device)


def fit_depth(name,fold,depth,train_loader,args,device,work):
    seed=args.seed+fold*100+NAMES.index(name)
    core.seed_everything(seed);train_loader.generator.manual_seed(seed)
    model=core.make_model(name).to(device);meta=apply_depth(model,name,depth)
    core.atomic_json(work/f'{name}_parameters.json',meta)
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.1,patience=3)
    amp=device.type=='cuda' and not args.fp32
    scaler=torch.amp.GradScaler('cuda',enabled=amp);history=[];start=0
    checkpoint=work/f'{name}_last.pt'
    if checkpoint.exists():
        z=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(z['model']);optimizer.load_state_dict(z['optimizer']);scheduler.load_state_dict(z['scheduler'])
        scaler.load_state_dict(z['scaler']);history=z['history'];start=z['epoch']+1
        torch.set_rng_state(z['torch_rng']);train_loader.generator.set_state(z['loader_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(z['cuda_rng'])
    criterion=nn.CrossEntropyLoss()
    for epoch in range(start,args.epochs):
        model.train();freeze_bn_stats(model);count=0;loss_sum=0.;correct=0;began=time.perf_counter()
        lr=optimizer.param_groups[0]['lr']
        for x,y in train_loader:
            x=core.normalize(x,device);y=y.to(device,non_blocking=True);optimizer.zero_grad(set_to_none=True)
            with core.amp_context(device,amp):logits=model(x);loss=criterion(logits,y)
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
            count+=len(y);loss_sum+=loss.item()*len(y);correct+=(logits.argmax(1)==y).sum().item()
        scheduler.step(loss_sum/count)
        history.append(dict(epoch=epoch+1,loss=loss_sum/count,accuracy=correct/count,
                            lr=lr,seconds=time.perf_counter()-began))
        tmp=checkpoint.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                        scaler=scaler.state_dict(),epoch=epoch,history=history,torch_rng=torch.get_rng_state(),
                        loader_rng=train_loader.generator.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []),tmp)
        tmp.replace(checkpoint);pd.DataFrame(history).to_csv(work/f'{name}_history.csv',index=False)
        print(f'H2 fold={fold+1} depth={depth:.0%} {name} epoch={epoch+1}/{args.epochs} '
              f'loss={loss_sum/count:.4f} train_acc={correct/count:.4%}',flush=True)
    return model,amp,meta


def h2(r,out,args):
    m,cache=dataset(r,True);device=device_for(args.device)
    if device.type=='cpu':raise RuntimeError('Use a GPU for H2 training; CPU not enabled for the full experiment.')
    if args.epochs!=30:raise ValueError('H2 requires 30 epochs for comparison with the saved baseline.')
    config=json.loads((r/'config.json').read_text());args.seed=config['seed']
    if config['scheduler']!='plateau' or config['epochs']!=30 or args.batch_size!=config['batch_size'] or args.fp32!=config['fp32']:
        raise ValueError('H2 must retain baseline scheduler, epochs, batch size, and precision setting.')
    out=setup_output(out,r,dict(experiment='H2',depths=[0,.25,.5,1],epochs=30,
            batch_size=args.batch_size,fp32=args.fp32,device=str(device),models=list(NAMES),
            freeze_definition='last fraction of parameter-bearing backbone leaf modules; head always trained'))
    rows=[];parameter_rows=[]
    labels=m.label.to_numpy()
    for fold in args.folds:
        tr=np.flatnonzero(m.fold.to_numpy()!=fold);te=np.flatnonzero(m.fold.to_numpy()==fold)
        for depth in [0.,.25,.5,1.]:
            work=out/f'fold_{fold+1}'/f'depth_{int(depth*100)}';work.mkdir(parents=True,exist_ok=True)
            prob=[];weights=[];train_seconds=0;trainable_total=0
            for name in NAMES:
                path=work/f'{name}_probabilities.npz'
                if depth==1:
                    _,_,pt,pe=baseline_probs(r,m,fold,name)
                    h=pd.read_csv(r/f'fold_{fold+1}'/f'{name}_history.csv')
                    dummy=core.make_model(name,pretrained=False);meta=apply_depth(dummy,name,depth);del dummy
                elif path.exists():
                    with np.load(path) as z:
                        assert np.array_equal(z['train_idx'],tr) and np.array_equal(z['test_idx'],te)
                        pt=z['train_prob'].copy();pe=z['test_prob'].copy()
                    meta=json.loads((work/f'{name}_parameters.json').read_text())
                    h=pd.read_csv(work/f'{name}_history.csv')
                else:
                    train=core.loader(cache,labels,tr,args,True)
                    model,amp,meta=fit_depth(name,fold,depth,train,args,device,work)
                    pt=core.predict(model,core.loader(cache,labels,tr,args),device,amp)
                    pe=core.predict(model,core.loader(cache,labels,te,args),device,amp)
                    tmp=path.with_suffix('.partial.npz')
                    np.savez_compressed(tmp,train_idx=tr,test_idx=te,train_prob=pt,test_prob=pe);tmp.replace(path)
                    h=pd.read_csv(work/f'{name}_history.csv');del model,train;gc.collect()
                    if device.type=='cuda':torch.cuda.empty_cache()
                prob.append(pe);weights.append(core.fusion_weight(labels[tr],pt))
                train_seconds+=float(h.seconds.sum());trainable_total+=meta['trainable_parameters']
                parameter_rows.append(dict(fold=fold+1,model=name,depth_percent=int(depth*100),
                    **{key:val for key,val in meta.items() if key!='unfrozen_module_names'}))
                core.atomic_json(work/f'{name}_metrics.json',core.metric_values(labels[te],pe))
            p=np.average(np.stack(prob),axis=0,weights=weights)
            result=dict(configuration=f'depth_{int(depth*100)}',fold=fold+1,depth_percent=int(depth*100),
                component_train_seconds=train_seconds,trainable_parameters=trainable_total,**core.metric_values(labels[te],p))
            core.atomic_json(work/'metrics.json',result);core.atomic_json(work/'fusion_weights.json',dict(zip(NAMES,weights)))
            q=m.iloc[te][['relative_path','label','fold']].copy();q['p_normal']=p[:,0];q['p_pneumonia']=p[:,1];q['prediction']=p.argmax(1)
            q.to_csv(work/'predictions.csv',index=False)
    # Retain completed cells from earlier sessions/fold selections.
    rows=[json.loads(p.read_text()) for p in sorted(out.glob('fold_*/depth_*/metrics.json'))]
    table,summary=save_summary(rows,out)
    pd.DataFrame(parameter_rows).to_csv(out/'parameter_counts_latest_run.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for fold,g in table.groupby('fold'):
        g=g.sort_values('depth_percent')
        for ax,x,label in [(axes[0],'depth_percent','Unfrozen backbone modules (%)'),
                           (axes[1],'trainable_parameters','Actual trainable parameters'),
                           (axes[2],'component_train_seconds','Component training seconds')]:
            ax.plot(g[x],g.accuracy*100,'o-',label=f'Fold {fold}');ax.set(xlabel=label,ylabel='Accuracy (%)')
    axes[0].legend();fig.tight_layout();fig.savefig(out/'h2_depth_accuracy_cost.png',dpi=170);plt.close(fig)
    print(summary.to_string(),flush=True)
    print('Only compare depths on the SAME completed fold set. One fold is a pilot, not five-fold evidence.',flush=True)
    return table,summary


VIEWS=[('identity',0,[0,0]),('rotate_minus5',-5,[0,0]),('rotate_plus5',5,[0,0]),
       ('translate_left4',0,[-4,0]),('translate_right4',0,[4,0])]


def transformed(x,view):
    _,angle,translate=view
    if angle==0 and translate==[0,0]:return x
    return TF.affine(x,angle=angle,translate=translate,scale=1.,shear=[0.,0.],
                     interpolation=InterpolationMode.BILINEAR,fill=[0.,0.,0.])


def sync(device):
    if device.type=='cuda':torch.cuda.synchronize()
    elif device.type=='mps':torch.mps.synchronize()


@torch.inference_mode()
def infer_views(model,batches,device,amp):
    model.eval();results=[[] for _ in VIEWS];times=np.zeros(len(VIEWS));count=0
    # Warm-up is excluded from measured forward-plus-transform timings.
    for x,_ in batches:
        x=x[:min(2,len(x))].to(device).float()/255
        for view in VIEWS:
            with core.amp_context(device,amp):model(core.normalize((x*255).to(torch.uint8),device))
        sync(device);break
    for raw,_ in batches:
        # Time includes transform, normalization and forward; excludes shared input transfer.
        x=raw.to(device,non_blocking=True).float().div_(255)
        for i,view in enumerate(VIEWS):
            sync(device);began=time.perf_counter();aug=transformed(x,view)
            mean=aug.new_tensor([.485,.456,.406]).view(1,3,1,1)
            std=aug.new_tensor([.229,.224,.225]).view(1,3,1,1)
            with core.amp_context(device,amp):logits=model((aug-mean)/std)
            p=logits.float().softmax(1);sync(device);times[i]+=time.perf_counter()-began
            results[i].append(p.cpu().numpy())
        count+=len(raw)
    return np.stack([np.concatenate(p) for p in results]),times,count


def h3(r,out,args):
    m,cache=dataset(r,True);device=device_for(args.device);config=json.loads((r/'config.json').read_text());args.seed=config['seed']
    out=setup_output(out,r,dict(experiment='H3',views=VIEWS,batch_size=args.batch_size,fp32=args.fp32,
                    device=str(device),frozen_weights='baseline training-set fusion weights',models=list(NAMES)))
    amp=device.type=='cuda' and not args.fp32;labels=m.label.to_numpy()
    for fold in args.folds:
        work=out/f'fold_{fold+1}';work.mkdir(parents=True,exist_ok=True)
        tr=np.flatnonzero(m.fold.to_numpy()!=fold);te=np.flatnonzero(m.fold.to_numpy()==fold)
        probs=[];weights=[];timing=[];checks=[]
        for name in NAMES:
            _,_,pt,saved=baseline_probs(r,m,fold,name);weights.append(core.fusion_weight(labels[tr],pt))
            path=work/f'{name}_views.npz'
            if path.exists():
                with np.load(path) as z:
                    assert np.array_equal(z['test_idx'],te)
                    pv=z['view_prob'].copy();seconds=z['seconds'].copy()
            else:
                model=load_baseline_checkpoint(r,fold,name,device)
                batches=core.loader(cache,labels,te,args)
                pv,seconds,_=infer_views(model,batches,device,amp)
                tmp=path.with_suffix('.partial.npz');np.savez_compressed(tmp,view_prob=pv,seconds=seconds,test_idx=te);tmp.replace(path)
                del model,batches;gc.collect()
                if device.type=='cuda':torch.cuda.empty_cache()
            assert pv.shape==(5,len(te),2) and np.allclose(pv.sum(2),1,atol=1e-5)
            maxdiff=float(np.max(np.abs(pv[0]-saved)))
            changed=int((pv[0].argmax(1)!=saved.argmax(1)).sum())
            checks.append(dict(model=name,max_probability_difference=maxdiff,changed_identity_predictions=changed))
            if maxdiff>.03:
                raise RuntimeError(f'{name} identity probabilities differ by {maxdiff:.4f}; check checkpoint/preprocessing/runtime before interpreting TTA.')
            probs.append(pv)
            timing.append(dict(model=name,single_seconds=float(seconds[0]),tta_seconds=float(seconds.sum())))
        single=np.average(np.stack([p[0] for p in probs]),axis=0,weights=weights)
        tta=np.average(np.stack([p.mean(0) for p in probs]),axis=0,weights=weights)
        core.atomic_json(work/'identity_reproduction_check.json',checks)
        pd.DataFrame(timing).to_csv(work/'inference_times.csv',index=False)
        rows=[]
        for name,p in [('single_pass',single),('tta_5views',tta)]:
            rows.append(dict(configuration=name,fold=fold+1,**core.metric_values(labels[te],p)))
            q=m.iloc[te][['relative_path','label','fold']].copy();q['p_normal']=p[:,0];q['p_pneumonia']=p[:,1];q['prediction']=p.argmax(1)
            q.to_csv(work/f'{name}_predictions.csv',index=False)
        core.atomic_json(work/'paired_outcome.json',paired_outcome(labels[te],single,tta))
        core.atomic_json(work/'metrics.json',rows)
    rows=[]
    for p in sorted(out.glob('fold_*/metrics.json')):rows.extend(json.loads(p.read_text()))
    table,summary=save_summary(rows,out)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    v=table.pivot(index='fold',columns='configuration',values='accuracy')
    axes[0].plot(v.index,v.single_pass*100,'o-',label='Single pass');axes[0].plot(v.index,v.tta_5views*100,'o-',label='5-view TTA')
    axes[0].set(xlabel='Fold',ylabel='Accuracy (%)');axes[0].legend()
    times=pd.concat([pd.read_csv(p) for p in out.glob('fold_*/inference_times.csv')])
    axes[1].bar(['Single','TTA 5 views'],[times.single_seconds.sum(),times.tta_seconds.sum()],color=['#386a94','#865ca2'])
    axes[1].set(ylabel='Transform + normalization + forward seconds',title='Shared loading / transfer excluded')
    fig.tight_layout();fig.savefig(out/'h3_accuracy_and_inference_cost.png',dpi=170);plt.close(fig)
    # Show actual transformations of the same cached image, independent of its label.
    image=torch.from_numpy(np.array(np.load(cache,mmap_mode='r')[0],copy=True)).permute(2,0,1).float()/255
    fig,axes=plt.subplots(1,5,figsize=(13,3))
    for ax,view in zip(axes,VIEWS):ax.imshow(transformed(image,view).permute(1,2,0).numpy());ax.set_title(view[0]);ax.axis('off')
    fig.tight_layout();fig.savefig(out/'h3_view_examples.png',dpi=170);plt.close(fig)
    print(summary.to_string(),flush=True)
    print('TTA uses zero additional training, but requires five model forward passes per image.',flush=True)
    return table,summary


def main():
    p=argparse.ArgumentParser();p.add_argument('experiment',choices=['h1','h2','h3'])
    p.add_argument('--results',default=None);p.add_argument('--search-root',default='/kaggle/input')
    p.add_argument('--output',required=True);p.add_argument('--folds',type=int,nargs='+',choices=range(5),default=[0])
    p.add_argument('--device',default='auto',choices=['auto','cuda','mps','cpu'])
    p.add_argument('--epochs',type=int,default=30);p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--fp32',action='store_true')
    args=p.parse_args();torch.set_num_threads(4);args.seed=42
    r,_=locate_results(args.results,args.search_root)
    if args.experiment=='h1':h1(r,args.output)
    elif args.experiment=='h2':h2(r,args.output,args)
    else:h3(r,args.output,args)


if __name__=='__main__':main()
