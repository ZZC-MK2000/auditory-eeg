"""Summarize the archived-protocol experiments using newly generated data only."""
from pathlib import Path
import json
import pandas as pd

root = Path(__file__).resolve().parents[1]
folder = root/"paper/five"
out = folder/"tables"
out.mkdir(exist_ok=True)
def load(file):
    return pd.read_csv(folder/file,dtype={"person":str})

sensors = load("sensors.csv.gz").query("model=='joint'")
id_cols = ["dataset","person"]
s = sensors.groupby(id_cols+["recalibrated","arm"]).window.mean().unstack()*100
s.groupby(level=[0,2]).mean().to_csv(out/"sensor_controls_pct.csv")
rows = []
for dataset in ["nmedt","musin","dtu","NH","CI"]:
    for prefix, arm in [("", "hybrid"), ("global_", "global")]:
        path = root/"tmp/p0_regions"/(prefix+dataset)/"full.json"
        rows.extend(dict(dataset=dataset,person=row["person"],arm=arm,window=row["window"])
                    for row in json.loads(path.read_text())["rows"])
c = pd.concat([pd.DataFrame(rows), load("fair_ab/kul_csp_listeners.csv").assign(dataset="kul")],ignore_index=True)
c = c.pivot(index=id_cols,columns="arm",values="window")*100
assert len(c)==80 and c.notna().all().all() and c.groupby(level=0).ngroups==6
c.assign(delta_pp=c.hybrid-c["global"]).groupby(level=0).mean().to_csv(out/"csp_controls_pct.csv")
a = load("controls.csv.gz")
b = a.query("method=='shift' and model in ['joint','T']").copy()
b["seconds"] = b.condition-5
assert len(b)==16*2*11*3
(b.groupby(["dataset","model","seconds"]).window.mean()*100).to_csv(out/"offsets_pct.csv")
