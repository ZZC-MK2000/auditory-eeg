"""Rebuild routed Pioneer and audio interventions from the release checkpoint."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.signal import resample_poly
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT/'ci_transfer'))
from p0_features import MODEL, TMP, sha, tensor, bandpass, blocks
from joint_four_train import DATA
from joint_known_listeners import time_split
from complete_spatial_model import CompleteSpatialDecoder
from unified_music import acoustic_bank,locate
WORK=ROOT/'tmp/task_rcma'
WORK.mkdir(exist_ok=True,parents=True)
MUSIC=('nmedt','musin')
NAMES=(*MUSIC,'dtu','NH','CI')


def music_shift(n,d,q,dataset):
    _,_,m=locate(n)
    songs=np.array([x['song'] for x in m['clips']])
    take=np.array([np.flatnonzero(songs==s) for s in np.unique(songs)]).T
    starts=np.array([x['start_s'] for x in m['clips']])[take]
    slots=d['slot'][q]
    assert np.all(starts[slots]-starts[slots-1]==5)
    bank=acoustic_bank(m,dataset)
    slow=bandpass(resample_poly(d['raw'][q],1,4,axis=-1),25,(1,4))[:,:,12:113]
    slow-=slow.mean(-1,keepdims=True)
    slow/=np.maximum(slow.std((1,2),keepdims=True),1.e-6)
    def lag(k):
        return np.einsum('nct,nktl->nkcl',slow.astype('f4'),bank[take[slots+k]],optimize=True).reshape(len(q),len(take[0]),-1)/101
    np.testing.assert_allclose(lag(0),d['timing'][q],atol=3e-6)
    return lag(-1)


@torch.no_grad()
def build(n,model,dataset):
    print('Extracting',n,flush=True)
    with np.load(DATA/(n+'.npz')) as z:
        d={k:z[k] for k in z.files}
    _,_,q=time_split(n,d)
    music=n in MUSIC
    task='song' if music else 'attention'
    f=TMP/n
    pts=np.load(f/'PTS.npy',mmap_mode='r')
    p=np.load(f/'P.npy',mmap_mode='r')
    width=p.shape[1]-768
    raw=[tensor(np.array(pts[:,:800])).reshape(-1,5,160),tensor(d['space']),tensor(d['timing']),tensor(d['audio']),tensor(d['route'])]
    if music:
        raw.append(tensor(np.array(pts[:,800:width])))
    raw.append(tensor(np.array(pts[:,-950:])) if music else tensor(np.array(pts[:,-950:]))*raw[4][:,None])
    check=blocks(model,n,[v[:128] for v in raw],['P','S','T','PTS'])
    for name,a in check.items():
        np.testing.assert_allclose(a,np.load(f/(name+'.npy'),mmap_mode='r')[:128],atol=3e-6)
    gate=[]; data={k:[] for k in ['window','token','shared','private']}
    moe=model.encoder.moe
    for i in range(0,len(p),128):
        a=[v[i:i+128] for v in raw]
        rep=model.representation(n,*a[:-1])
        h=model.encoder.encode_tokens(a[0])
        old,g=moe.route(h,task)
        local=moe.gates[task](h).softmax(-1)
        gate.append(torch.cat([g[:,1:2],local[:,:,1]],1).cpu().numpy())
        sh=moe.experts['shared'](h)
        pr=moe.experts[task](h)
        opts=dict(window=old,token=sh*local[:,:,:1]+pr*local[:,:,1:],shared=sh,private=pr)
        u=640 if music else 128
        part=rep.split([128,u,64,32*a[2].shape[1] if music else 32,width if not music else width-800,950,a[2].shape[1]*684],1)
        base=torch.cat([v if k=='P' else torch.zeros_like(v) for v,k in zip(part,'PPSTPST',strict=True)],1)
        for key,v in opts.items():
            z=v.flatten(1) if music else v.mean(1)*a[4][:,None]
            rho=F.layer_norm(z,(u,))*model.block_weight.softmax(0)[1].sqrt()/np.sqrt(u)
            base[:,128:128+u]=rho*model.residual_weights.softmax(0)[0].sqrt()
            emb=model.embeddings[model.task_for(n)](base)
            if key=='window':
                np.testing.assert_allclose(emb.cpu().numpy(),p[i:i+128,-128:],atol=2e-6)
                np.testing.assert_allclose(h.flatten(1).cpu().numpy(),p[i:i+128,width:width+640],atol=2e-6)
            data[key].append(torch.cat([v.flatten(1),emb],1).cpu().numpy())
    folder=WORK/n
    folder.mkdir(exist_ok=True)
    np.save(folder/'gates.npy',np.vstack(gate))
    for key,parts in data.items():
        np.save(folder/(key+'.npy'),np.vstack(parts))
    if music:
        shifted=tensor(music_shift(n,d,q,dataset))
    else:
        aligned=np.load(f/'T_shift5.npy')
        delta,total=np.split(aligned[:,:1368],2,axis=1)
        shifted=tensor(np.stack([(total-delta)/2,(total+delta)/2],1))
    for key,t in [('shift',shifted),('swap',raw[2][q].roll(1,1))]:
        a=[v[q] for v in raw]
        a[2]=t
        v=blocks(model,n,a,['T','PTS'])
        for tag,x in v.items():
            if not music and key=='shift':
                x0=np.load(f/(tag+'_shift5.npy'))
                np.testing.assert_allclose(x,x0,atol=4e-6)
                x=x0
            np.save(folder/(tag+'_'+key+'.npy'),x)
    print(n,'verified',len(p),len(q),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,default=ROOT/'raw/dataset')
    parser.add_argument('--tasks',nargs='+',default=NAMES)
    args=parser.parse_args()
    assert sha(MODEL)=='c18273a981a9e7aa3e6de1365b872ca9bc13dad065f3b0ce857b01bf16ee016c'
    ck=torch.load(MODEL,weights_only=True,map_location='cuda')
    net=CompleteSpatialDecoder(ck['model']['encoder.spatial_filters'],native=True,separate_attention=ck.get('separate_attention',False)).cuda()
    net.load_state_dict(ck['model'])
    net.eval().requires_grad_(False)
    assert not net.full_space[-1].weight.any() and not net.full_space[-1].bias.any()
    for n in args.tasks:
        build(n,net,args.dataset)
