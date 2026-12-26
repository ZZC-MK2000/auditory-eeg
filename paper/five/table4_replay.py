"""Replay within- and across-trial calibration on the Table 3 test windows."""

import numpy as np
import pandas as pd
import torch

from calibration_replay import OUT, load, load_nets, predict
from probes import group_splits
from report import OUT as TABLES, read, test, holm
from table4_stats import NAMES, SEEDS, summarize


def order120(a, j, pool):
    # Same full draw-0 permutations as study.draws and tasks/ridge.sample.
    from common import TASKS
    seed = [20261219, 5, j, 0] if a.n == "kul" else [20261219, TASKS.index(a.n), j]
    rng = np.random.default_rng(seed)
    strata = [rng.permutation(pool[(a.r[j, pool] == route) & (a.y[j, pool] == label)])
              for route in np.unique(a.r) for label in (0, 1)]
    return np.stack(strata, axis=1).ravel()


def replay(a, nets, split, ref):
    end = 63 if a.n == "kul" else 19
    s = np.stack([np.flatnonzero(t < end) for t in a.slot])
    q = np.stack([np.flatnonzero(t >= end) for t in a.slot])
    folds = list(group_splits(a, s, q))
    assert len(folds) == (2 if a.n == "kul" else 4)
    preds, plans = [], []
    for j, p in enumerate(a.people):
        part = split[(split.dataset == a.n) & (split.person == p)].set_index("row")
        for col, field in [("label", a.y), ("trial", a.trial), ("route", a.r), ("slot", a.slot)]:
            np.testing.assert_array_equal(part.loc[a.ids[j], col], field[j])
        np.testing.assert_array_equal(a.ids[j, q[j]], part.index[part.role == "test"])
        order = order120(a, j, s[j])
        np.testing.assert_array_equal(np.sort(a.ids[j, order[:120]]), np.sort(part.index[part.support]))
        np.testing.assert_array_equal(np.sort(np.concatenate([qq[j] for _, qq in folds])), q[j])
        for f, (allowed, tests) in enumerate([(s, q)] + folds):
            query = tests[j]
            # Restrict each stratum to non-held trials and refill to the original quota.
            count = 2 if a.n == "kul" else 4
            strata = order.reshape(-1, count).T
            support = np.stack([v[np.isin(v, allowed[j])][:120 // count] for v in strata], 1).ravel()
            assert len(set(support)) == 120 and not set(support) & set(q[j])
            if f:
                assert not set(a.trial[j, support]) & set(a.trial[j, query])
            else:
                np.testing.assert_array_equal(support, order[:120])
            for r in np.unique(a.r):
                assert np.all(np.bincount(a.y[j, support][a.r[j, support] == r], minlength=2) == 120 // count)
            pred = predict(nets, a, j, support, query)
            rows = a.ids[j, query]
            if not f:
                for k, seed in enumerate(SEEDS):
                    v = ref[(ref.dataset == a.n) & (ref.person == p) & (ref.seed == seed)].set_index("row")
                    np.testing.assert_array_equal(v.loc[rows, "prediction"], pred[:, k])
                    np.testing.assert_array_equal(v.loc[rows, "truth"], a.y[j, query])
            plans.append(dict(dataset=a.n, person=p, fold=f, support=" ".join(map(str, a.ids[j, support]))))
            preds.append(pd.DataFrame(dict(dataset=a.n, person=p, fold=f, row=rows,
                     truth=a.y[j, query], **{f"pred_{seed}":pred[:, k] for k, seed in enumerate(SEEDS)})))
    print(a.n, "Table 3 matched on all windows and seeds. Held folds:",len(folds),flush=True)
    return pd.concat(preds), pd.DataFrame(plans)


@torch.no_grad()
def main():
    nets = load_nets()
    split, ref = read("pooled/split.csv.gz"), read("fair_ab/B_branch.csv.gz")
    data = [replay(load(n, True), nets, split, ref) for n in NAMES]
    pred, plan = [pd.concat(frames, ignore_index=True) for frames in zip(*data)]
    tables = summarize(split, ref, pred, plan, test, holm)
    for name, frame in [("trial_predictions", pred), ("trial_support", plan)]:
        frame.to_csv(OUT / f"{name}.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    for name, frame in zip(("4", "4_listeners", "4_by_seed"), tables):
        frame.to_csv(TABLES / f"{name}.csv", index=False)
    print(tables[0].to_string(index=False))


if __name__ == "__main__":
    main()
