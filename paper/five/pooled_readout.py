"""Training-only standardization and within-corpus fixed heads, then matched personalization."""

import sys
import numpy as np
import pandas as pd
from pooled_data import CACHE, DEST, DATASETS, array, split, groups
from selected_models import SCOPE, SEEDS
from sklearn.svm import SVC
from scipy.linalg import solve
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits


def normalize(x, s):
    x = x.astype("f8")
    x -= x[s].mean(0)
    var = x[s].var(0)
    x /= np.sqrt(var + 0.1 * var.mean() + 1e-8)
    x /= np.sqrt(np.square(x[s]).sum() / len(s)).clip(1e-12)
    return x


def svm(k, y, C):
    clf = SVC(kernel="precomputed", C=C, cache_size=800).fit(k, y)

    def output(v):
        h = clf.decision_function(v)
        return np.column_stack([-h, h]) if h.ndim == 1 else h

    return output


def head(x, s, y, c, model, param):
    t = np.eye(c)[y]
    if model == "SVM":
        return svm(x[s] @ x[s].T, y, param)(x @ x[s].T)
    if len(s) < x.shape[1]:
        k = x @ x[s].T
        return k @ solve(k[s] + param * np.eye(len(s)), t - t.mean(0), assume_a="pos") + t.mean(0)
    a = x[s]
    return x @ solve(
        a.T @ a + param * np.eye(x.shape[1]), a.T @ (t - t.mean(0)), assume_a="pos"
    ) + t.mean(0)


def ce(z, y):
    return float(-log_softmax(z, axis=1)[np.arange(len(y)), y].mean())


def temperature(z, y):
    return min((0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0), key=lambda v: ce(z / v, y))


def linear(n, model, t):
    raw = array(n, model) if model == "SVM" else np.load(CACHE / f"{n}_labram.npy")
    assert len(raw) == len(t) and np.isfinite(raw).all()
    x = np.empty(raw.shape, dtype=float)
    for _, b in t.groupby("person"):
        x[b.index] = normalize(raw[b.index], np.flatnonzero(b.role == "train"))
    train = np.flatnonzero(t.role == "train")
    val = np.flatnonzero(t.role == "valid")
    y = t.y.to_numpy()
    c = int(y[train].max() + 1)
    best = np.inf
    hist = []
    for param in [0.1, 1.0, 10.0] if model == "SVM" else [0.01, 0.1, 1.0]:
        z = head(x, train, y[train], c, model, param)
        tau = temperature(z[val], y[val])
        score = ce(z[val] / tau, y[val])
        hist.append(
            dict(
                model=model,
                corpus=n,
                seed=0,
                parameter=param,
                train_count=len(train),
                val_loss=score,
            )
        )
        if score < best:
            best = score
            logits = z.copy()
            chosen = param
        print(n, model, param, round(score, 4), flush=True)
    pd.DataFrame(hist).to_csv(CACHE / f"{model}_{n}_0.csv", index=False)
    return logits, raw, chosen


def personal(t, x, name, nrep, validation):
    c = int(t.loc[t.role == "train", "y"].max() + 1)
    z = np.zeros((len(t) * nrep, c))
    for _, b in t.groupby("person"):
        if validation:
            # Use early windows exclusively for the validation-stage support set.
            pool = b[b.role == "train"]
            rng = np.random.default_rng(2026)
            ids = (
                np.concatenate(
                    [rng.choice(d.index, 120 // c, replace=False) for _, d in pool.groupby("y")]
                )
                if pool.groupby("y").size().min() >= 120 // c
                else rng.choice(pool.index, 120, replace=False)
            )
            q = b.index[b.role == "valid"].to_numpy()
        else:
            ids = b.index[b.support].to_numpy()
            q = b.index[b.role == "test"].to_numpy()
        assert len(ids) == 120 and not np.intersect1d(ids, q).size
        s = (ids[:, None] * nrep + np.arange(nrep)).ravel()
        k = (q[:, None] * nrep + np.arange(nrep)).ravel()
        data = normalize(x[np.r_[s, k]], np.arange(len(s)))
        y = np.repeat(t.y.to_numpy()[ids], nrep)
        z[k] = head(data, np.arange(len(s)), y, c, name, 1 if name == "SVM" else 0.1)[len(s) :]
    return z


def readout(n, name, seed, t, logits, x, chosen):
    reps = 5 if name == "PCRNet" else 1
    assert len(x) == len(logits) == len(t) * reps
    assert np.isfinite(x).all() and np.isfinite(logits).all()
    vi = np.repeat((t.role == "valid").to_numpy(), reps)
    qi = np.repeat((t.role == "test").to_numpy(), reps)
    y = t.y[t.role == "valid"].to_numpy().repeat(reps)
    z = personal(t, x, name, reps, True)[vi]
    a = temperature(logits[vi], y)
    b = temperature(z, y)
    # Retain a contribution from the dataset head, even if a personal-only
    # SVM or linear probe would otherwise be selected on validation.
    grid = [0, 0.25, 0.5, 0.75, 0.9]

    def blend(w, f, p):
        return (1 - w) * f / a + w * p / b

    scores = [ce(blend(w, logits[vi], z), y) for w in grid]
    w = grid[int(np.argmin(scores))]
    test = t[t.role == "test"]
    adapted = personal(t, x, name, reps, False)[qi]
    mapped = np.repeat(test.route.to_numpy() < 0, reps)
    df = test.loc[test.index.repeat(reps), ["dataset", "person", "row", "label"]].rename(
        columns={"label": "truth"}
    )
    df["segment"] = np.tile(np.arange(reps), len(test))
    df["model"] = name
    df["seed"] = seed
    df["fixed"] = logits[qi].argmax(1) ^ mapped
    df["prediction"] = blend(w, logits[qi], adapted).argmax(1) ^ mapped
    detail = dict(
        model=name,
        corpus=n,
        seed=seed,
        selected=chosen,
        shared_temperature=a,
        personal_temperature=b,
        personal_weight=w,
        train_windows=int(t.role.eq("train").sum()),
        valid_windows=int(t.role.eq("valid").sum()),
        test_windows=len(test),
        val_fixed=scores[0],
        val_adapted=min(scores),
    )
    print("selected", detail, flush=True)
    return df, detail


def process(n, name):
    if name == "PredANNpp":
        from predann_long_results import publish

        assert n == "nmedt"
        return publish()
    t = split(n)
    records = []
    details = []
    linear_model = name in ["SVM", "LaBraM"]
    for seed in [0] if linear_model else SEEDS:
        if linear_model:
            logits, x, chosen = linear(n, name, t)
        else:
            with np.load(CACHE / f"{name}_{n}_{seed}.npz") as d:
                logits, x, chosen = d["logits"], d["features"], int(d["epoch"])
        df, detail = readout(n, name, seed, t, logits, x, chosen)
        records.append(df)
        details.append(detail)
    pd.DataFrame(details).to_csv(CACHE / f"{name}_{n}.selection.csv", index=False)
    for g, b in pd.concat(records).groupby("dataset"):
        b.to_csv(
            DEST / f"{name}_{g}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
        )


if __name__ == "__main__":
    with threadpool_limits(4):
        for name in sys.argv[1:]:
            for n in DATASETS:
                if not all(g in SCOPE[name] for g in groups(n)):
                    continue
                process(n, name)
