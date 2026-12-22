"""Package the raw paired experiments without model caches."""
from common import *
import pandas as pd,json,hashlib
MODEL=ROOT/'results/unified_benchmark/joint_four/known_listeners/complete_spatial/model.pt'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(file):
    return pd.read_csv(file,dtype={'person':str},float_precision='round_trip')
def main():
    about={'checkpoint':sha(MODEL),'budgets':GRIDS,'inputs':{},'dims':{}}
    assert about['checkpoint']=='c18273a981a9e7aa3e6de1365b872ca9bc13dad065f3b0ce857b01bf16ee016c'
    meta_rows=[];gate_rows=[]
    for n in TASKS:
        d=meta(n)
        folder=WORK/n
        people,ids=groups(n,d)
        about['dims'][n]=json.loads((folder/'dims.json').read_text())
        for path in [DATA/(n+'.npz')]+[CACHE/n/(k+'.npy') for k in ['P','T','S','PTS']]:
            about['inputs'][str(path.relative_to(ROOT))]=sha(path)
        gates=np.load(folder/'gates.npy')
        for i,p in enumerate(people):
            q=ids[i,d['query'][ids[i]]]
            meta_rows.append((n,p,i%4,' '.join(map(str,q))))
            w=gates[q]
            gate_rows.append((n,p,w[:,0].mean(),w[:,0].std(),w[:,1:].std(axis=1,ddof=1).mean(),w[:,1:].mean()))
    pd.DataFrame(meta_rows,columns=['dataset','person','metric_fold','query_indices']).to_csv(OUT/'tests.csv',index=False)
    pd.DataFrame(gate_rows,columns=['dataset','person','task_expert_mean','task_expert_std','within_window_std','task_token_mean']).to_csv(OUT/'gates.csv',index=False)
    for key,files in [('support',['support']),('scores',['rcma','ridge','raw']),('weights',['weights'])]:
        x=pd.concat([read(WORK/n/(file+'.csv')) for n in TASKS for file in files])
        x.to_csv(OUT/(key+'.csv.gz'),index=False,compression={'method':'gzip','compresslevel':4,'mtime':0})
    (OUT/'run.json').write_text(json.dumps(about,indent=2))
if __name__=='__main__':main()
