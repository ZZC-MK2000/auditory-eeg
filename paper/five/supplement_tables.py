"""S1 on archived-protocol model weights. Uses only locally generated predictions."""
from report import read, save, ID, SETS, np, pd

joint = read("windows.csv.gz").query("budget==120 and draw==0").assign(model="joint")
pred = pd.concat([joint,read("labram_predictions.csv.gz"),read("pcr_predictions.csv.gz")])
key = ID+["row"]
truth = joint[joint.seed==2026].set_index(key).truth.sort_index()
for _,d in pred.groupby(["model","seed"]):
    pd.testing.assert_series_equal(d.set_index(key).truth.sort_index(),truth)
metrics = (pred.assign(hit=pred.prediction==pred.truth)
           .groupby(ID+["seed","model","truth"]).hit.mean()
           .groupby(level=[0,1,2,3]).mean().unstack())
base = read("baselines.csv.gz")
base = base[(base.scheme=="120") & (base.draw==0) & base.model.isin(["cov_SVM","EEGNet_style"])]
null = read("zero_eeg.csv.gz").query("model=='joint'").pivot(index=ID+["seed"],columns="arm",values="window")
np.testing.assert_allclose(null.reference,metrics.joint.dropna().sort_index(),atol=1e-7)
values = (metrics.groupby(level=[0,1]).mean()
          .join(base.groupby(ID+["model"]).window.mean().unstack())
          .join(null.zero.groupby(level=[0,1]).mean())*100)
assert len(values)==80 and values.notna().all().all() and values.shape[1]==7
save(values.groupby(level=0).mean().loc[SETS].reset_index(),"supplement_pct")
scores = read("scores.csv.gz")
ci = scores[(scores.dataset=="CI") & (scores.budget==120) & scores.model.isin(["joint","only_common"])]
assert len(ci)==480
print("CI ten-draw comparison (%)",ci.groupby("model").window.mean()*100)
