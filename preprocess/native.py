"""Compute all native-channel covariance features in the same row order as the common montage."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ci_transfer"))
from probe_native_spatial import prepare, DATA
for name in sys.argv[1:] or ["musin","dtu","nmedt"]:
    with np.load(DATA/f"{name}.npz") as d:
        prepare(name,{k:d[k] for k in ["person","trial","label","slot","raw"]})
    print(name,"covariances complete",flush=True)
