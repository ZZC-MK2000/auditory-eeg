"""Recompute the coverage table even if no NMED-T reference MP3s are available."""
import sys
from selected_report import SCOPE, check_part, check_sources
from report import read, save, SETS, ID, pd

def accuracy(df, col):
    return (df.assign(hit=df[col]==df.truth).groupby(ID+["seed","truth"]).hit.mean()
            .groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean().mean()*100)

ref,_ = check_sources()
eeg = "--eeg-only" in sys.argv
rows = []
for name, groups in SCOPE.items():
    if eeg and name=="PredANN":
        continue
    for n in groups:
        if name=="joint":
            df = read("fair_ab/B_joint.csv.gz").query("dataset==@n").assign(segment=0)
            check_part(df,name,n,ref)
            rows.append((name,n,None,accuracy(df,"prediction"),None))
        else:
            full = read(f"pooled/{name}_{n}.csv.gz")
            old = read(f"fair_ab/selected_{name}_{n}.csv.gz")
            for df in [full,old]:
                check_part(df,name,n,ref)
            rows.append((name,n,accuracy(full,"fixed"),accuracy(full,"prediction"),accuracy(old,"prediction")))
table = pd.DataFrame(rows,columns=["model","dataset","fixed","calibrated","personal_only"])
save(table,"benchmark_eeg_pct" if eeg else "benchmark_pct")
print(table.pivot(index="model",columns="dataset",values="calibrated")[SETS].round(3))
