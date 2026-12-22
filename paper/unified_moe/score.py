"""Matched personal readout. Late targets enter only after scores have been produced."""

import sys
import torch
import numpy as np
from fit import Inputs, gpu, D, ORDER, SEEDS, VARIANTS, STAGE, DEST, NATIVE, init_check
from archive import read
from evaluate_moe import batches, changes, accuracy
from unified_spatial_moe import P_KEYS, S_KEYS, ridge, UnifiedSpatialMoE, gram
import pandas as pd


def load_models(check):
    for variant in ["joint"] if check else VARIANTS:
        for seed in SEEDS:
            path = (DEST / "checkpoints" if check else STAGE) / f"{variant}_{seed}.pt"
            state = torch.load(path, map_location=D, weights_only=True)
            assert (state["variant"], state["seed"]) == (variant, seed)
            model = UnifiedSpatialMoE().to(D).eval()
            model.load_state_dict(state["model"])
            yield (variant, seed), model


def partitions(data, iterator=batches):
    # Limit the largest calibration gather to ~200 MB of electrode features.
    width = max([x.shape[-1] for x in data.native.values()] + [1024])
    for cols, i, s, q in iterator(data):
        b = max(1, min(32, 48000000 // ((s.shape[1] + q.shape[1]) * width)))
        for j in range(0, len(i), b):
            sub = slice(j, j + b)
            yield cols[sub], i[sub], s[sub], q[sub]


def encode(a, model):
    parts = [
        model.features(b, s, a.task)
        for b, s in zip(a.band.flatten(0, 1).split(256), a.space.flatten(0, 1).split(256))
    ]
    p, s = [torch.cat(x).reshape(*a.ids.shape, -1) for x in zip(*parts)]
    return p, s, model.tracks(a.t), model.tracks(a.controls)


def infer(net, variant, task, P, S, ts, tq, y):
    if variant == "no_native":
        S = {k: v for k, v in S.items() if k not in NATIVE}
    z, experts, g, pw, sw = net(task, P, S, ts, tq, y, personal=variant != "task_only")
    predictions = {variant: z}
    if variant == "joint":
        for label, keep in [
            ("P", (0,)),
            ("S", (1,)),
            ("T", (2,)),
            ("PS", (0, 1)),
            ("PT", (0, 2)),
            ("ST", (1, 2)),
        ]:
            predictions[label] = net.combine(experts, keep)[0].expand_as(z)
        predictions["equal"] = sum(v for v, _ in experts) / 3

        def omit_key(branch, keys):
            blocks, order, logits = (
                (P, P_KEYS, net.p_logits) if branch == 0 else (S, S_KEYS, net.s_logits)
            )
            k, _ = net.blend(blocks, order, logits[task], y, omit=keys)
            modified = list(experts)
            v, w = net.read_branch(task, branch, k, y, True)
            modified[branch] = (v[:, None], w)
            return net.combine(modified)[0]

        predictions["drop_tokens"] = omit_key(0, ["tokens"])
        for key in S:
            predictions["drop_" + key] = omit_key(1, [key])
            predictions["only_" + key] = ridge(S[key], y)[:, None].expand_as(z)
        if "native_full" in S:
            predictions["drop_native"] = omit_key(1, NATIVE)
    return predictions, torch.cat((g, pw, sw), 1)


@torch.no_grad()
def run(n, models, check, a=None, iterator=batches, collect=None, destination=STAGE):
    if a is None:
        a = Inputs(n, True)
        a.controls = changes(a)
    encoded = {key: encode(a, model) for key, model in models.items()}
    rows = []
    gates = []
    for cols, i, v, q in partitions(a, iterator):
        byroute = []
        for side in np.unique(a.r):
            ss = v[a.r[i[:, None], v] == side].reshape(len(i), -1)
            ii, support, query = map(gpu, (i, ss, q))
            ids = torch.cat([support, query], 1)
            y = a.labels[ii[:, None], support]
            P, S = a.priors(ii, ids, support)
            scores = []
            weights = []
            keys = []
            for (variant, seed), model in models.items():
                lp, ls, t, u = encoded[(variant, seed)]
                P["tokens"] = gram(lp[ii[:, None], ids], ss.shape[1])
                S["learned"] = gram(ls[ii[:, None], ids], ss.shape[1])
                pred, w = infer(model, variant, a.task, P, S, t[ii[:, None], support], u[ii], y)
                scores.extend(pred.values())
                keys.extend((seed, key) for key in pred)
                weights.append(w)
            byroute.append((torch.stack(scores, 1), torch.stack(weights, 1)))
        z = byroute[0][0]
        if len(byroute) == 2:
            route = gpu(a.r[i[:, None], q] > 0)
            z = torch.where(route[:, None, None, :, None], byroute[1][0], z)
        assert z.isfinite().all()
        if collect is not None:
            collect(a, cols, i, v, q, keys, z)
        acc = accuracy(z.cpu().numpy(), a.y[i[:, None], q], a.trial[i[:, None], q], a.c)
        for j, block in enumerate(acc):
            for (seed, key), values in zip(keys, block):
                rows.append((*cols[j], seed, key, *values))
        for side, (_, w) in zip(np.unique(a.r), byroute):
            for j, block in enumerate(w.cpu().numpy()):
                for (variant, seed), vals in zip(models, block):
                    gates.append((*cols[j], seed, variant, side, *vals))
    base = "dataset person budget draw seed model".split()
    df = pd.DataFrame(
        rows, columns=base + "window shift swap other recording rec_shift rec_swap rec_other".split()
    )
    gate = pd.DataFrame(gates, columns=base + ["route", "wP", "wS", "wT"] + list(P_KEYS) + list(S_KEYS))
    for data, suffix in [(df, "scores"), (gate, "gates")]:
        if check:
            ref = read(DEST / (suffix + ".csv.gz"))
            ref = ref[(ref.dataset == n) & ref.model.isin(data.model.unique())]
            idx = base + (["route"] if suffix == "gates" else [])
            pd.testing.assert_frame_equal(
                data.set_index(idx).sort_index(),
                ref.set_index(idx).sort_index(),
                check_dtype=False,
                rtol=0,
                atol=2e-6,
            )
        else:
            data.to_csv(destination / f"{n}_{suffix}.csv", index=False)
    print(n, len(df), len(gate), "verified" if check else "saved", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    init_check()
    check = "--verify" in sys.argv
    models = dict(load_models(check))
    for n in ORDER:
        run(n, models, check)
