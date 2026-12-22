"""Exactly matched Duet instructions. Exclude both paired listeners from each metric."""

from probes import *


@torch.no_grad()
def pairs(n):
    a = load(n)
    s, q = full(a)
    d = data_dict(n)
    allpairs = []
    for i in range(8):
        (j,) = np.flatnonzero((a.y == a.y[i]).all(1) & (np.arange(8) != i))
        np.testing.assert_array_equal(a.trial[j], a.trial[i])
        np.testing.assert_array_equal(a.r[j], a.r[i])
        allpairs.append(j)
    order = np.array(allpairs)
    sources = {k: [] for k in ["P", "C"]}
    for nm in DUET:
        m = data_dict(nm)
        for key in sources:
            v = prior(nm, key)
            for p in np.unique(m["person"]):
                z = m["person"] == p
                sources[key].append((p, v[z & ~m["query"]].reshape(16, 19, -1)))
    x = []
    for k, people in sources.items():
        v = prior(n, k)[a.ids]
        y = torch.empty_like(v)
        for i, j in enumerate(order):
            if j < i:
                continue
            pool = torch.cat([u for p, u in people if p not in a.people[[i, j]]])
            y[[i, j]] = transform(v[[i, j]].flatten(0, 1), fit_metric(pool)).reshape(2, v.size(1), -1)
        x.append(y)
    mask = np.zeros_like(a.y, bool)
    mask[np.arange(8)[:, None], s] = True
    nets = {k: getnet(k) for k in SEEDS}
    rows = []
    for donor in (False, True):
        b = replace(a, a, mask, order) if donor else a
        u = [v.clone() for v in x]
        if donor:
            for v in u:
                v[mask] = v[order][mask]
        for line in run(with_grams(b, u), s, q, nets):
            rows.append((*line, a.people[order[list(a.people).index(line[1])]], donor))
    return rows


if __name__ == "__main__":
    pd.DataFrame(pairs("NH") + pairs("CI"), columns=BASE + ["paired", "donor"]).to_csv(
        PUB / "duet_pairs.csv", index=False
    )
