"""Compare fresh decisions by identity, including branch masks and calibration draws."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scores import read, SETS, pd

folder = ROOT/"paper/five/fair_ab"
def load(name):
    return pd.read_csv(folder/(name+".csv.gz"),dtype={"person":str,"source":str})

def check(name, frame, key, cols):
    expected = read(name).set_index(key).sort_index()
    fresh = frame.set_index(key).sort_index()
    assert expected.index.is_unique and fresh.index.is_unique
    pd.testing.assert_index_equal(fresh.index,expected.index)
    pd.testing.assert_series_equal(fresh.truth,expected.truth,check_dtype=False)
    counts = fresh[cols].ne(expected[cols]).sum()
    print(name,len(fresh),"rows, differences",counts.to_dict())
    return int(counts.sum())

n = check("branches",load("B_branch"),["dataset","person","seed","row"],"prediction P S T PS PT ST".split())
n += check("calibration",pd.concat([load("calibration_"+s) for s in SETS]),
           ["dataset","person","source","windows","row"],["pred_2026","pred_2027","pred_2028"])
fold = ["dataset", "person", "fold"]
n += check("trial_predictions", load("trial_predictions"), fold + ["row"],
           ["pred_2026", "pred_2027", "pred_2028"])
pd.testing.assert_frame_equal(load("trial_support").set_index(fold).sort_index(),
                              read("trial_support").set_index(fold).sort_index(), check_dtype=False)
print("Table 4 calibration selections match for all 128 fits per seed.")
if n:
    raise SystemExit(f"{n} decisions differ from the release. Check inputs, weights and numeric environment.")
