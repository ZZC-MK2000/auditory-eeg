"""Five-corpus protocol. All models and outputs are isolated from the four-corpus archive."""

import sys, json, os
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch.nn import functional as F

PUB = Path(__file__).resolve().parent
sys.path.insert(0, str(PUB.parent / "unified_moe"))
from fit import Inputs, fit, gpu, MODEL, ROOT, DATA, CACHE, SEEDS, ORDER, init_check, UnifiedSpatialMoE
from config import meta, array, early_end, test_start, OUT, GRIDS
from archive import read, sha
from evaluate_moe import batches, changes
from score import encode, infer
from rcma import fit_metric, transform

FIVE = ORDER + ["kul"]
WORK = ROOT / "tmp/five"
WEIGHTS = PUB / "checkpoints"
torch.set_num_threads(2)


def data_dict(n):
    if n != "kul":
        return meta(n)
    with np.load(WORK / "kul.npz") as z:
        d = {k: z[k] for k in ("slot", "person", "trial", "label")}
    return dict(**d, query=d["slot"] >= 63, route=np.ones_like(d["slot"]))


@torch.no_grad()
def prepare_kul():
    from p0_regions import build_model
    from p0_features import blocks

    base, mean, std = build_model(MODEL)
    with np.load(WORK / "kul.npz") as z:
        raw = gpu(z["raw"])
        bands = torch.cat(
            [((base.encoder.band_features(x) - mean) / std).clamp(-8, 8) for x in raw.split(128)]
        )
        args = [
            bands,
            gpu(z["space"]),
            gpu(z["timing"]),
            torch.zeros(len(raw), 2, 512, device="cuda"),
            torch.ones(len(raw), device="cuda"),
            gpu(z["full"]),
        ]
        p = blocks(base, "dtu", args, ["P"])["P"]
        np.save(WORK / "kul_P.npy", p)
        for end in [54, 63]:
            grams = []
            for x in [p, z["full"]]:
                x = gpu(x).double().view(16, 8, 72, -1)
                h = torch.empty(16, 576, 576, dtype=torch.double, device="cuda")
                for f in range(4):
                    i = np.arange(16) % 4 == f
                    factor = fit_metric(x[~i, :, :end].flatten(0, 1))
                    u = transform(x[i].reshape(-1, x.shape[-1]), factor).view(4, 576, -1)
                    h[i] = u @ u.mT
                if end == 54:
                    late = np.arange(576) % 72 >= 63
                    h[:, late, :] = 0
                    h[:, :, late] = 0
                grams.append(h.cpu().numpy())
            np.save(WORK / f"kul_gram{end}.npy", np.stack(grams, axis=1))


class Kul(Inputs):
    def __init__(self, evaluation):
        self.n = "kul"
        self.task = 1
        self.c = 2
        self.per_sign = 1
        self.people = np.array([f"S{j}" for j in range(1, 17)])
        self.ids = np.arange(16 * 576).reshape(16, 576)
        d = data_dict(self.n)
        self.y, self.slot, self.r, self.trial = [
            d[k][self.ids] for k in ("label", "slot", "route", "trial")
        ]
        self.labels = F.one_hot(gpu(self.y).long(), 2).float()
        self.episodes = [(i, 1) for i in range(16)]
        self.grams = gpu(np.load(WORK / ("kul_gram63.npy" if evaluation else "kul_gram54.npy")))
        self.spec = gpu(np.load(WORK / "kul_P.npy")[self.ids][:, :, :-128])
        self.band = self.spec[:, :, :800].reshape(16, 576, 5, 160)
        self.native = {
            "native_full": gpu(np.stack([np.load(WORK / f"kul_full{i}.npy") for i in range(1, 17)]))
        }
        with np.load(WORK / "kul.npz") as z:
            self.space, self.mirror, self.t, self.negative = [
                gpu(z[k][self.ids]).float() for k in ("full", "space", "timing", "plus")
            ]
            if evaluation:
                mask = d["query"][self.ids]
                t = self.t[mask].reshape(16, 72, 2, 684)
                self.controls = torch.stack(
                    [t, self.negative[mask].reshape_as(t), t.flip(2), gpu(z["minus"]).reshape_as(t)], 1
                )

    def indices(self, valid, budget, rng):
        items = []
        for i in range(16) if valid else rng.choice(16, 6, False):
            slot = self.slot[i]
            end = 54 if valid else 36
            q = np.flatnonzero((slot >= end) & (slot < (63 if valid else 54)))
            if not valid:
                q = rng.choice(q, 24, False)
            a = np.concatenate(
                [
                    rng.choice(np.flatnonzero((slot < end) & (self.y[i] == j)), budget // 2, False)
                    for j in (0, 1)
                ]
            )
            assert slot[a].max() < slot[q].min() and slot[q].max() < 63
            items.append((i, a, q))
        return [gpu(np.array(x)) for x in zip(*items)]


def load(n, evaluation=True):
    if n == "kul":
        return Kul(evaluation)
    a = Inputs(n, evaluation)
    if evaluation:
        a.controls = changes(a)
    return a


def getnet(seed, variant="joint"):
    path = (WEIGHTS if variant == "joint" else WORK) / f"{variant}_{seed}.pt"
    state = torch.load(path, map_location="cuda", weights_only=True)
    assert state["seed"] == seed and state["variant"] == variant
    net = UnifiedSpatialMoE().cuda().eval()
    net.load_state_dict(state["model"])
    return net.requires_grad_(False)


def draws(a, budgets=None):
    if a.n != "kul":
        for cols, i, s, q in batches(a):
            if budgets and cols[0][2] not in budgets:
                continue
            yield cols, i, s, q
        return
    for m in [4, 8, 16, 32, 60, 64, 120, 128, 264, 504]:
        if budgets and m not in budgets:
            continue
        for rep in range(1 if m == 504 else 10):
            pairs = []
            for i in range(16):
                rng = np.random.default_rng([20261219, 5, i, rep])
                s = np.stack(
                    [rng.permutation(np.flatnonzero((a.slot[i] < 63) & (a.y[i] == j))) for j in (0, 1)],
                    1,
                ).ravel()[:m]
                q = np.flatnonzero(a.slot[i] >= 63)
                assert len(s) == m and not np.intersect1d(s, q).size
                pairs.append((s, q))
            yield [(a.n, p, m, rep) for p in a.people], np.arange(16), np.stack(
                [s for s, q in pairs]
            ), np.stack([q for s, q in pairs])


def run_training():
    init_check()
    WEIGHTS.mkdir(exist_ok=True)
    ds = {n: load(n, False) for n in FIVE}
    for v in sys.argv[1:] or ["joint", "no_native", "task_only", "no_loss"]:
        for seed in SEEDS:
            fit(ds, seed, v, stage=WORK)
            if v == "joint":
                import shutil

                shutil.copyfile(WORK / f"{v}_{seed}.pt", WEIGHTS / f"{v}_{seed}.pt")


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare_kul()
    else:
        run_training()
