"""Run the three fixed-budget NMED-T fits sequentially, resuming interrupted seeds."""

import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "tmp/fair_ab"


def main():
    awake = os.name == "nt"
    if awake:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for seed in (2026, 2027, 2028):
            log = WORK / f"papp_long_{seed}.log"
            for attempt in range(3):
                print(time.ctime(), seed, attempt + 1, flush=True)
                with log.open("a", encoding="utf8") as stream:
                    result = subprocess.run(
                        [sys.executable, "-B", "-u", "paper/five/predann_long_check.py", str(seed)],
                        cwd=ROOT,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
                if not result.returncode:
                    break
                time.sleep(5)
            else:
                raise RuntimeError(f"Seed {seed} failed, see {log}")
        print(time.ctime(), "finished", flush=True)
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
