"""Rebuild both readouts and archive the validation-selected and fixed-budget fits."""

import pandas as pd
from threadpoolctl import threadpool_limits
from pooled_data import CACHE, DEST, DATASETS
from selected_models import SEEDS
from pooled_readout import process
from pooled_queue import jobs, done
import sys


def main():
    curves = []
    linear = []
    details = []
    for model, n in jobs + [(k, n) for k in ("SVM", "LaBraM") for n in DATASETS]:
        if model in ("SVM", "LaBraM"):
            linear.append(pd.read_csv(CACHE / f"{model}_{n}_0.csv"))
        else:
            if not done(model, n):
                if "--partial" in sys.argv:
                    continue
                raise RuntimeError(f"Incomplete: {model} {n}")
            process(n, model)
            for seed in SEEDS:
                curves.append(pd.read_csv(CACHE / f"{model}_{n}_{seed}.csv"))
        details.append(pd.read_csv(CACHE / f"{model}_{n}.selection.csv"))
    if "--partial" not in sys.argv:
        from predann_long_results import collect

        long_curves, long_selection = collect()
        curves.append(long_curves)
        details.append(long_selection)
        pd.concat(curves).to_csv(DEST / "training.csv", index=False)
        pd.concat(linear).to_csv(DEST / "linear_validation.csv", index=False)
        pd.concat(details).to_csv(DEST / "selection.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
