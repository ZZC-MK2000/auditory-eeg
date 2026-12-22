"""Matched personal readouts, replay of the selected paper policy and controls."""
import csv
import json

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from joint_four_train import DATA, MUSIC, NAMES
from joint_known_listeners import time_split
from known_listener_rich_readout import scores
from personal_readout_v2 import standardize, combined_grid, plain_grid
from probe_native_spatial import prepare
from p0_bart import MODEL, TMP, OUT, attributes, sha
from p0_features import ARMS
from attention_data import bandpass, load_dtu, CACHE, Dataset
from unified_personal_attention import TIMES, MUSIC_STARTS, SPEECH_STARTS, windows, REPO
from scipy.signal import resample_poly
from linear_attention import LinearTask, fit

SEED=20261213
PAPER=OUT.parent


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(file,rows):
    with (OUT/file).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def operator(train,test):
    # Identical linear kernel and penalty for every matched arm, independent
    # of validation/test accuracy. Targets may be one-hot or five binary labels.
    x,q=standardize(train.astype(float),test.astype(float))
    gram=x@x.T
    energy=max(np.trace(gram)/len(x),1e-8)
    K=gram/energy+.1*np.eye(len(x))
    return solve(K,(q@x.T/energy).T,assume_a='pos').T


def apply(op,y):
    bias=y.mean(0)
    return op@(y-bias)+bias


def replay(blocks,labels,slots,n,cfg):
    k=cfg['feature']
    train=np.arange(n)
    test=np.arange(n,len(labels))
    args=(train,labels[:n],test,slots[:n],slots[n:],int(labels.max()+1),
          (float(cfg['bandwidth']),),(float(cfg['tau']) if cfg['tau'] else None,),(float(cfg['alpha']),))
    if k.startswith('mix:'):
        w={a:1/len(blocks) for a in blocks}
        return next(combined_grid(blocks,{k:w},*args))[-1]
    return next(plain_grid(blocks[k],*args))[-1]


def relabel(op,train,query,d,rng):
    # The label is constant across all windows of the same trial. Preserve
    # per-route class counts. This tests memorization conditional on a frozen net.
    trials,idx,inv=np.unique(d['trial'][train],return_index=True,return_inverse=True)
    lab=d['label'][train[idx]]
    route=d['route'][train[idx]]
    lookup=np.searchsorted(trials,d['trial'][query])
    np.testing.assert_array_equal(lab[inv],d['label'][train])
    np.testing.assert_array_equal(lab[lookup],d['label'][query])
    fake=np.tile(lab,(1000,1))
    for r in np.unique(route):
        fake[:,route==r]=rng.permuted(fake[:,route==r],axis=1)
    true=fake[:,lookup].T
    pred=apply(op,fake[:,inv].T)>.5
    acc=np.mean([((pred==c)&(true==c)).sum(0)/(true==c).sum(0) for c in (0,1)],0)
    ids=apply(op,np.eye(len(trials))[inv]).argmax(1)
    return acc,float(np.mean(ids==lookup)),len(trials)


def envelopes(name,d):
    if name=='dtu':
        source=load_dtu()
        meta=json.loads((REPO/'results/p16_dtu_tracking/data/metadata.json').read_text())
        labels=np.array([int(r['attended']>r['unattended']) for r in meta])
        pair=source.audio.copy()
        pair[labels==1]=pair[labels==1,::-1]
        index={(r['subject'],r['trial']):i for i,r in enumerate(meta)}
        ids=np.array([index[p,t] for p,t in zip(d['person'],d['trial'])])
        np.testing.assert_array_equal(labels[ids],d['label'])
        starts=SPEECH_STARTS
    else:
        pair=np.load(CACHE/'music_audio.npz')['audio'][:,:,:1]
        ids=d['trial']
        starts=MUSIC_STARTS
    return windows(pair,starts,25)[ids,d['slot']]


def envelope_baseline(d,audio,train,q):
    idx=np.r_[train,q]
    wave=bandpass(resample_poly(d['raw'][idx],1,4,axis=-1),25,(1,8)).astype('f4')
    wave/=np.maximum(wave.std((1,2),keepdims=True),1e-6)
    data=Dataset(wave,audio[idx],np.r_[d['label'][train],np.zeros(len(q),int)],
                 d['person'][idx],d['trial'][idx],d['trial'][idx])
    task=LinearTask(data,times=TIMES)
    model=fit('ridge',task.moments.average(np.arange(len(train))))
    return task.score(np.arange(len(train),len(idx)),model).reshape(-1,2)


def run(name,records,attr,examples,controls):
    folder=TMP/name
    assert (folder/'sha').read_text()==sha(MODEL)
    d=dict(np.load(DATA/f'{name}.npz'))
    tr,va,te=time_split(name,d)
    y=d['label']
    nclass=int(y.max()+1)
    music=name in MUSIC
    duet=name in ('NH','CI')
    X={p.stem:np.load(p,mmap_mode='r') for p in folder.glob('*.npy')}
    X['all_branches']=X['PTS']
    if not duet:
        X['native_covariance']=prepare(name,d)['native_csp' if music else 'native_full']
    if music:
        truth,names=attributes(name)
        beams=json.loads((OUT/f'{name}_beams.json').read_text())
        assert beams['meta']['checkpoint']==sha(MODEL) and beams['meta']['names']==names
        assert [r['row'] for r in beams['rows']]==te.tolist()
        options=np.array([r['codes'] for r in beams['rows']])
    else:
        X['lag_ridge']=d['timing'][:,1]-d['timing'][:,0]
        audio=envelopes(name,d)
    cfg=next(r for r in read(PAPER/'joint_four_main.csv') if r['dataset']==name and r['early_budget']=='full_early')
    keys=cfg['feature'].removeprefix('mix:').split('+')
    prior={r['listener']:r for r in read(PAPER/'joint_four_listener.csv') if r['early_budget']=='full_early'}
    rng=np.random.default_rng(SEED)
    for person in np.unique(d['person']):
        own=d['person']==person
        train=np.r_[tr[own[tr]],va[own[va]]]
        q=te[own[te]]
        pos=np.flatnonzero(own[te])
        assert not np.intersect1d(train,q).size
        subset=np.r_[train,q]
        T=np.eye(nclass)[y[train]]
        meta=dict(dataset=name,person=person)
        def report(arm,pred):
            win,rec=scores(pred,y[q],d['trial'][q])
            records.append(dict(**meta,arm=arm,window=win,recording=rec))
            return win,rec
        def selected(tag=''):
            values={}
            for key in keys:
                block=X[key][subset].astype(float)
                if tag.startswith('_shift') and key=='all_branches':
                    block[len(train):]=X['PTS'+tag][pos]
                elif tag=='_flip':
                    block[len(train):]=X['PTS_flip'][pos] if key=='all_branches' else -block[len(train):]
                elif tag in ('_residual','_noT78'):
                    block=X[('PTS' if key=='all_branches' else key)+tag][subset].astype(float)
                values[key]=block
            return replay(values,y[subset],d['slot'][subset],len(train),cfg)
        deployed=selected()
        actual=report('selected',deployed)
        original=prior[f'{name}_{person}']
        np.testing.assert_allclose(actual,[float(original[k]) for k in ('balanced_window_accuracy','playback_accuracy')],atol=1e-10)
        if duet:
            for tag in ('_shift5','_shift-5','_flip','_residual','_noT78'):
                report('selected'+tag,selected(tag))
        if not music:
            report('envelope_ridge',envelope_baseline(d,audio,train,q))
            if name=='dtu':
                for tag in ('_shift5','_shift-5'):
                    report('selected'+tag,selected(tag))
        variants=['power','Pioneer']+ARMS+(['caption'] if music else ['lag_ridge'])
        if duet:
            variants+=['HF','PTS_residual','PTS_noT78']
        for arm in variants:
            variants_q=[('',X[arm][q])]
            if not music and arm in ('PTS','T'):
                for tag in (['_shift5','_shift-5']+(['_flip'] if duet and arm=='PTS' else [])):
                    variants_q.append((tag,X[arm+tag][pos]))
            join=np.vstack([a for _,a in variants_q])
            op=operator(X[arm][train],join)
            for (tag,_),part in zip(variants_q,np.split(op,len(variants_q)),strict=True):
                report(arm+tag,apply(part,T))
            op=op[:len(q)]
            if not music and arm in ('PTS','S','T'):
                acc,identity,n=relabel(op,train,q,d,rng)
                controls.append(dict(**meta,arm=arm,trial_id=identity,id_chance=1/n,
                                     permuted=float(acc.mean()),p025=np.quantile(acc,.025),p975=np.quantile(acc,.975)))
            if music and arm=='caption':
                direct=apply(op,truth[train])
        if music:
            base=truth[train].mean(0)
            choices=options[pos]
            # Only the EEG caption head, no candidate audio or test labels.
            choice=((choices*2-1)*(direct[:,None,:]-.5)).sum(2).argmax(1)
            chosen=choices[np.arange(len(q)),choice]
            methods=dict(majority=np.broadcast_to(base>=.5,direct.shape),direct=direct>=.5,
                         bart=choices[:,0],reranked=chosen,
                         song_lookup=truth[[train[np.flatnonzero(y[train]==c)[0]] for c in deployed.argmax(1)]])
            for mode,pred in methods.items():
                ok=(pred==truth[q])
                attr.append(dict(**meta,method=mode,mean=ok.mean(),exact=ok.all(1).mean(),
                                 **dict(zip(names,ok.mean(0)))))
            for j,i in enumerate(q):
                examples.append(dict(**meta,row=i,song=int(y[i]),truth=''.join(map(str,truth[i])),
                                     direct=''.join(map(str,(direct[j]>=.5).astype(int))),
                                     reranked=''.join(map(str,chosen[j])),beam=choice[j],
                                     description=beams['rows'][pos[j]]['beams'][choice[j]]))
    print(name,'replayed and evaluated',flush=True)

def summarize(records,attr,controls):
    rng=np.random.default_rng(SEED)
    summary=[]
    def add(group,contrast,x):
        x=np.asarray(x)
        b=rng.choice(x,(10000,len(x)),replace=True).mean(1)
        summary.append(dict(dataset=group,metric=contrast,n=len(x),mean=x.mean(),
                            lo=np.quantile(b,.025),hi=np.quantile(b,.975)))
        return b
    for name in NAMES:
        for rows,key,metrics in [(records,'arm',['window','recording']),
                                  (attr,'method',['mean','exact']),
                                  (controls,'arm',['permuted','trial_id'])]:
            for arm in sorted({r[key] for r in rows if r['dataset']==name}):
                for metric in metrics:
                    add(name,f'{arm}.{metric}',[float(r[metric]) for r in rows
                                              if r['dataset']==name and r[key]==arm])
    for arm in ['PTS','T','selected']:
        for tag in ['_shift5','_shift-5']+([] if arm=='T' else ['_flip','_noT78','_residual']):
            b=[]
            for name in ('NH','CI'):
                scores={k:{r['person']:float(r['window']) for r in records if r['dataset']==name and r['arm']==k}
                        for k in [arm,arm+tag]}
                delta=[v-scores[arm+tag][p] for p,v in scores[arm].items()]
                b.append(add(name,arm+tag+'.loss',delta))
            diff=b[0]-b[1]
            summary.append(dict(dataset='NH-CI',metric=arm+tag+'.loss',n=16,
                                mean=summary[-2]['mean']-summary[-1]['mean'],
                                lo=np.quantile(diff,.025),hi=np.quantile(diff,.975)))
    write('summary.csv',summary)


if __name__=='__main__':
    records,attr,examples,controls=[],[],[],[]
    with threadpool_limits(limits=2):
        for name in NAMES:
            run(name,records,attr,examples,controls)
    for f,rows in [('listeners',records),('attributes',attr),('sentences',examples),('trials',controls)]:
        write(f+'.csv',rows)
    summarize(records,attr,controls)
    (OUT/'run.json').write_text(json.dumps(dict(checkpoint_sha256=sha(MODEL),seed=SEED,
        bootstrap=10000,permutations=1000,matched_linear_ridge=.1,split='full_early + validation to late',
        outputs={p.name:sha(p) for p in sorted(OUT.iterdir())
                 if p.stem in ('listeners','attributes','sentences','trials','summary','nmedt_beams','musin_beams')}),indent=2))
