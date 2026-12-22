"""Shared indices. No late labels are needed during network training."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tasks"))
from common import *

TMP = ROOT / "tmp/branch_moe"
TMP.mkdir(exist_ok=True, parents=True)
MODEL = ROOT / "results/unified_benchmark/joint_four/known_listeners/complete_spatial/model.pt"
ORDER = ["nmedt", "musin", "dtu", "NH", "CI"]
TASK_ID = dict(nmedt=0, musin=0, dtu=1, NH=2, CI=2)

SEEDS = [2026, 2027, 2028]


def early_end(n):
    return dict(nmedt=36, musin=12, dtu=6, NH=16, CI=16)[n]


def test_start(n):
    return dict(nmedt=42, musin=14, dtu=7, NH=19, CI=19)[n]


def paths(n):
    return TMP / f"{n}_negative.npy", TMP / f"{n}_early.npy"
