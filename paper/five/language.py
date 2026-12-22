from study import *
from p0_bart import fit_tokens, attributes, time_split
from p0_evaluate import operator, apply


@torch.no_grad()
def encode_song(n):
    net = getnet(2026)
    band = gpu(array(n, "P")[:, :800].copy()).reshape(-1, 5, 160)
    return torch.cat([net.features(b, b.new_zeros(len(b), 950), 0)[0] for b in band.split(128)]).reshape(
        -1, 5, 128
    )


def main(n):
    d = np.load(DATA / f"{n}.npz")
    tr, va, te = time_split(n, d)
    truth, names = attributes(n)
    tokens = encode_song(n)
    path = WEIGHTS / "joint_2026.pt"
    if "--score" not in sys.argv:
        torch.manual_seed(17)
        fit_tokens(
            n,
            Path(os.environ.get("EEG_MODELS", "models")),
            tokens,
            path,
            WORK,
            PUB,
            tr,
            va,
            te,
            truth,
            names,
        )
        return
    obj = json.loads((PUB / f"{n}_beams.json").read_text())
    assert obj["meta"]["checkpoint"] == sha(path)
    beam = obj["rows"]
    np.testing.assert_array_equal(te, [v["row"] for v in beam])
    codes = np.asarray([v["codes"] for v in beam])
    df = pd.read_csv(WORK / f"{n}_windows.csv", dtype={"person": str})
    df = df[(df.seed == 2026) & (df.budget == GRIDS[n][-1])].set_index("row")
    labels = d["label"]
    who = d["person"]
    metrics = []
    examples = []
    x = tokens.flatten(1).cpu().numpy()
    for person in np.unique(who):
        s = np.flatnonzero((who == person) & (d["slot"] < test_start(n)))
        ix = np.flatnonzero(who[te] == person)
        q = te[ix]
        assert not np.intersect1d(q, s).size
        direct = apply(operator(x[s], x[q]), truth[s])
        pair = codes[ix]
        choose = ((pair * 2 - 1) * (direct[:, None] - 0.5)).sum(2).argmax(1)
        selected = pair[np.arange(len(q)), choose]
        lookup = np.stack([truth[s[labels[s] == i][0]] for i in range(labels.max() + 1)])
        for k, pred in dict(
            majority=truth[s].mean(0) >= 0.5,
            direct=direct >= 0.5,
            bart=pair[:, 0],
            reranked=selected,
            song_lookup=lookup[df.loc[q, "prediction"]],
        ).items():
            ok = pred == truth[q]
            metrics.append(
                dict(
                    dataset=n,
                    person=person,
                    method=k,
                    mean=ok.mean(),
                    exact=ok.all(1).mean(),
                    **dict(zip(names, ok.mean(0))),
                )
            )
        for j, r in enumerate(q):
            examples.append(
                [
                    n,
                    person,
                    r,
                    labels[r],
                    *[
                        "".join(map(str, v.astype(int)))
                        for v in (truth[r], direct[j] >= 0.5, selected[j])
                    ],
                    choose[j],
                    beam[ix[j]]["beams"][choose[j]],
                ]
            )
    return pd.DataFrame(metrics), pd.DataFrame(
        examples, columns="dataset person row song truth direct reranked beam description".split()
    )


if __name__ == "__main__":
    frames = [main(n) for n in ORDER[:2]]
    if "--score" in sys.argv:
        for items, k in zip(zip(*frames), ["attributes", "examples"]):
            pd.concat(items).to_csv(PUB / f"{k}.csv", index=False)
