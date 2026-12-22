"""Run only prescribed within-corpus models. Resume incomplete jobs at the last epoch."""

import sys, os, subprocess, ctypes, time
import csv
from pathlib import Path

root = Path(__file__).resolve().parents[2]
cache = root / "tmp/pooled_v1"
jobs = [("EEGNet", d) for d in ("musin", "nmedt", "dtu", "kul", "duet")]
jobs += [
    ("SongCNN", "musin"),
    ("SongCNN", "nmedt"),
    ("PCRNet", "dtu"),
    ("PCRNet", "kul"),
    ("PredANN", "nmedt"),
]


def done(name, n):
    for seed in (2026, 2027, 2028):
        tag = f"{name}_{n}_{seed}"
        if not (cache / (tag + ".npz")).exists():
            return False
        if name == "EEGNet":
            with (cache / (tag + ".csv")).open() as f:
                last = list(csv.DictReader(f))[-1]
            if int(last["epoch"]) < 240 and int(last["epoch"]) - int(last["best_epoch"]) < 14:
                return False
    return True


def main():
    cache.mkdir(exist_ok=True, parents=True)
    awake = os.name == "nt"
    if awake:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    failed = []
    try:
        eeg_only = "--eeg-only" in sys.argv
        for name, n in jobs:
            if name == "PredANN" and eeg_only:
                continue
            for i in range(3):
                if done(name, n):
                    break
                print(time.ctime(), name, n, i, flush=True)
                with (cache / f"{name}_{n}.log").open("a", encoding="utf8") as f:
                    r = subprocess.run(
                        [sys.executable, "-B", "paper/five/pooled_train.py", name, n],
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        cwd=root,
                    )
                if r.returncode == 0:
                    break
                time.sleep(5)
            if not done(name, n):
                failed.append((name, n))
        if failed:
            raise RuntimeError(failed)
        subprocess.run(
            [sys.executable, "-B", "paper/five/predann_long_queue.py"], cwd=root, check=True
        )
        if not all(
            (root / f"paper/five/pooled/{m}_{g}.csv.gz").exists()
            for m in ("LaBraM", "SVM")
            for g in ("nmedt", "musin", "dtu", "kul", "NH", "CI")
        ):
            subprocess.run(
                [sys.executable, "-B", "paper/five/pooled_readout.py", "SVM", "LaBraM"],
                cwd=root,
                check=True,
            )
        if eeg_only:
            from pooled_readout import process
            from predann_long_results import collect
            from threadpoolctl import threadpool_limits
            with threadpool_limits(4):
                for model, n in jobs:
                    if model != "PredANN":
                        process(n, model)
                collect()
            return
        for script in ("pooled_collect", "pooled_report"):
            subprocess.run([sys.executable, "-B", f"paper/five/{script}.py"], cwd=root, check=True)
        print(time.ctime(), "finished", flush=True)
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
