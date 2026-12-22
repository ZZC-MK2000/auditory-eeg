from study import *
import score
from fit import VARIANTS


def main(nets, n):
    windows = []
    manifest = []

    def collect(a, cols, i, v, q, keys, z):
        for j, (dataset, person, m, rep) in enumerate(cols):
            if n == "kul":
                manifest.append(
                    (
                        person,
                        m,
                        rep,
                        " ".join(map(str, a.ids[i[j], v[j]])),
                        " ".join(map(str, a.ids[i[j], q[j]])),
                    )
                )
        if cols[0][2] not in (120, a.ids.shape[1] - q.shape[1]):
            return
        pred = z[:, :, 0].argmax(-1).cpu().numpy()
        for h, (seed, k) in enumerate(keys):
            if k != "joint":
                continue
            for j, (_, p, m, rep) in enumerate(cols):
                ix = i[j]
                t = q[j]
                windows.append(
                    pd.DataFrame(
                        dict(
                            dataset=n,
                            person=p,
                            budget=m,
                            draw=rep,
                            seed=seed,
                            row=a.ids[ix, t],
                            trial=a.trial[ix, t],
                            slot=a.slot[ix, t],
                            route=a.r[ix, t],
                            truth=a.y[ix, t],
                            prediction=pred[j, h],
                        )
                    )
                )

    score.run(n, nets, False, load(n), draws, collect, WORK)
    pd.concat(windows).to_csv(WORK / f"{n}_windows.csv", index=False)
    if manifest:
        pd.DataFrame(manifest, columns="person budget draw support query".split()).to_csv(
            PUB / "kul_draws.csv.gz", index=False
        )


if __name__ == "__main__":
    init_check()
    nets = {(v, s): getnet(s, v) for v in ["joint"] for s in SEEDS}
    for n in sys.argv[1:] or FIVE:
        main(nets, n)
    for k in ["scores", "gates", "windows"]:
        pd.concat([pd.read_csv(WORK / f"{n}_{k}.csv", dtype={"person": str}) for n in FIVE]).to_csv(
            PUB / f"{k}.csv.gz", index=False, float_format="%.8g"
        )
