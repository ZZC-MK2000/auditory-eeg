"""Retrain the released five-corpus MoE using rebuilt NMED-T inputs."""

import json, sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import study
from study import Inputs, gpu, fit, load, FIVE, SEEDS
from fair_prepare import OUT, WORK
from rcma import fit_metric, transform


class CorrectedNmed(Inputs):
    def __init__(self, evaluation=False):
        from task_models import D
        import pandas as pd

        self.n = "nmedt"
        self.task = 0
        self.c = 10
        self.per_sign = 1
        d = pd.read_csv(OUT / "nmed_windows.csv", dtype={"person": str})
        self.people = np.unique(d.person)
        self.ids = np.stack([np.flatnonzero(d.person == p) for p in self.people])
        self.y = d.truth.to_numpy()[self.ids]
        self.slot = d.slot.to_numpy()[self.ids]
        self.r = np.ones_like(self.slot)
        self.trial = self.y.copy()
        self.labels = F.one_hot(gpu(self.y).long(), 10).float()
        self.episodes = [(i, 1) for i in range(20)]

        def arr(k):
            return gpu(np.load(WORK / f"nmed_{k}.npy", mmap_mode="r")[self.ids]).float()

        self.spec = arr("P")[:, :, :-128]
        self.band = arr("band")
        self.space = arr("full")
        self.mirror = arr("space")
        self.t = arr("timing")
        self.negative = arr("negative")
        self.native = {k: arr(k) for k in ["native_full", "native_csp"]}
        path = WORK / ("gram_eval.npy" if evaluation else "gram_train.npy")
        if not path.exists():
            grams = []
            for v in [arr("P"), self.space]:
                x = v.double()
                h = torch.empty(20, 480, 480, dtype=torch.double, device="cuda")
                end = 42 if evaluation else 36
                pool = x.reshape(20, 10, 48, -1)[:, :, :end]
                for fold in range(4):
                    ix = np.arange(20) % 4 == fold
                    factor = fit_metric(pool[~ix].flatten(0, 1))
                    z = transform(x[ix].flatten(0, 1), factor).view(5, 480, -1)
                    h[ix] = z @ z.mT
                if not evaluation:
                    h[:, self.slot[0] >= 42, :] = 0
                    h[:, :, self.slot[0] >= 42] = 0
                grams.append(h.cpu().numpy())
            np.save(path, np.stack(grams, 1))
        self.grams = gpu(np.load(path))
        if evaluation:
            query = self.slot[0] >= 42
            t = self.t[:, query]
            self.controls = torch.stack([t, self.negative[:, query], t.flip(2)], 1)


def train():
    study.init_check()
    data = {n: (CorrectedNmed(False) if n == "nmedt" else load(n, False)) for n in FIVE}
    for seed in SEEDS:
        fit(data, seed, "joint", stage=WORK)
    print("final joint training complete", flush=True)


if __name__ == "__main__":
    train()
