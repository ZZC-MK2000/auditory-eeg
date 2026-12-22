"""Budget-matched trial control and an early-only personal classifier."""

from probes import *
from p0_evaluate import apply, operator


@torch.no_grad()
def compare():
    nets = {s: getnet(s) for s in SEEDS}
    allrows = []
    for n in FIVE:
        a = load(n)
        s, q = full(a)
        end = 54 if n == "kul" else early_end(n)
        early = s[a.slot[np.arange(len(s))[:, None], s] < end].reshape(len(s), -1)

        def measure(name, support, rep):
            for line in run(a, support, q, nets):
                allrows.append((*line, name, support.shape[1], rep))

        measure("early_fixed", early, 0)
        if n not in (*DUET, "kul"):
            continue
        m = next(group_splits(a, s, q))[0].shape[1]
        for j in range(10):
            sets = []
            for i, available in enumerate(s):
                rng = np.random.default_rng([17, j, i])
                strata = [available[t == a.trial[i, available]] for t in np.unique(a.trial[i])]
                v = np.stack([rng.permutation(g) for g in strata], 1)
                # Balance the incomplete final row by label and ear mapping.
                h = m % len(strata)
                keep = v[: m // len(strata)].ravel()
                if h:
                    tail = v[m // len(strata)]
                    parts = [
                        tail[(a.r[i, tail] == u) & (a.y[i, tail] == k)]
                        for u in np.unique(a.r)
                        for k in [0, 1]
                    ]
                    keep = np.r_[keep, np.stack([rng.permutation(p) for p in parts], 1).ravel()[:h]]
                assert len(keep) == m and a.y[i, keep].mean() == 0.5
                sets.append(keep)
            measure("same_budget", np.stack(sets), j)
    pd.DataFrame(allrows, columns=BASE + ["method", "budget", "draw"]).to_csv(
        PUB / "matched.csv.gz", index=False
    )


if __name__ == "__main__":
    compare()
