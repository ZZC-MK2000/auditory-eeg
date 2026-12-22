"""One release checkpoint, fixed known-listener test windows, disjoint metric donors."""
from pathlib import Path
import numpy as np
import sys
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
WORK=ROOT/'tmp/task_rcma'
CACHE=ROOT/'tmp/p0'
DATA=ROOT/'tmp/unified/joint_four_v1'
sys.path.insert(0,str(ROOT/'ci_transfer'))
TASKS=('musin','NH','CI','dtu','nmedt')
GRIDS={'musin':[12,24,48,60,96,120,144,168],'nmedt':[10,20,40,60,80,120,160,320,420],
       'dtu':[4,8,16,32,60,64,120,128,264,420]}
for n in ['NH','CI']:
    GRIDS[n]=[4,8,16,32,60,64,120,128,264,304]
BR=['P','S','T','C','window','token','shared','private','PTS','Z']
def meta(n):
    with np.load(DATA/(n+'.npz')) as z:
        d={k:z[k] for k in ('label','trial','slot','person','route')}
    d['route']=d['route'].astype(int)
    d['query']=d['slot']>=(19 if n in ['NH','CI'] else (d['slot'].max()+1)*7//8)
    return d

def groups(n,d):
    people=np.unique(d['person'])
    ids=np.stack([np.flatnonzero(d['person']==p) for p in people])
    assert np.all((~d['query'][ids]).sum(1)==GRIDS[n][-1])
    return people,ids

def array(n,key,alt=''):
    f=CACHE/n
    if alt:
        base='PTS' if key=='Z' else key
        x=np.load(WORK/n/(base+'_'+alt+'.npy'),mmap_mode='r')
    elif key in ['window','token','shared','private']:
        x=np.load(f/'P.npy',mmap_mode='r')
        return np.column_stack([x[:,:-768],np.load(WORK/n/(key+'.npy'))])
    else:
        base='PTS' if key in ('C','Z') else key
        x=np.load(f/(base+'.npy'),mmap_mode='r')
    if key=='C':return x[:,-950:]
    if key=='Z':return x[:,-1078:-950]
    return x

def with_controls(n,key,d):
    x=array(n,key)
    if key in ['T','PTS','Z']:
        x=np.vstack([x,array(n,key,'shift'),array(n,key,'swap')])
    return x

def extended(ids,d,ctrl):
    if not ctrl:return ids
    q=np.flatnonzero(d['query'])
    pos=np.searchsorted(q,ids[d['query'][ids]].reshape(len(ids),-1))
    return np.column_stack([ids,len(d['label'])+pos,len(d['label'])+len(q)+pos])
