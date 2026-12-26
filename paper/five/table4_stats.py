"""Check the Table 4 archive against the locked split and Table 3, then compute paired effects."""
import numpy as np
import pandas as pd

SEEDS = (2026, 2027, 2028)
NAMES = ["kul", "NH", "CI"]
COLS = [f"pred_{s}" for s in SEEDS]


def check(split, ref, pred, plan):
    assert ref.budget.eq(120).all() and ref.draw.eq(0).all()
    assert not pred.duplicated(["dataset", "person", "fold", "row"]).any()
    assert len(plan) == 128 and len(pred) == 3840
    assert not plan.duplicated(["dataset", "person", "fold"]).any()
    assert set(pred.dataset) == set(plan.dataset) == set(NAMES)
    assert pred[COLS].isin([0, 1]).all().all()
    assert len(ref[ref.dataset.isin(NAMES)]) == 5760
    ref = ref.pivot(index=["dataset", "person", "row", "truth"], columns="seed", values="prediction")
    for (n, p), plans in plan.groupby(["dataset", "person"]):
        z = split[(split.dataset == n) & (split.person == p)].set_index("row")
        x = pred[(pred.dataset == n) & (pred.person == p)]
        targets = z.index[z.role == "test"]
        assert set(plans.fold) == set(x.fold) == set(range(3 if n == "kul" else 5))
        for across in (False, True):
            sub = x[x.fold.gt(0) == across].sort_values("row")
            np.testing.assert_array_equal(sub.row, targets.sort_values())
            np.testing.assert_array_equal(sub.truth, z.loc[sub.row, "label"])
            if not across:
                keys = pd.MultiIndex.from_frame(sub[["dataset", "person", "row", "truth"]])
                np.testing.assert_array_equal(sub[COLS], ref.loc[keys, list(SEEDS)])
        for record in plans.itertuples():
            ids = np.fromstring(record.support, dtype=int, sep=" ")
            assert len(ids) == len(set(ids)) == 120
            s = z.loc[ids]
            q = z.loc[x.row[x.fold == record.fold]]
            assert s.role.ne("test").all() and q.role.eq("test").all()
            assert q.label.nunique() == 2 and q.label.value_counts().nunique() == 1
            assert s.groupby(["route", "label"]).size().eq(60 if n == "kul" else 30).all()
            if not record.fold:
                assert set(ids) == set(z.index[z.support])
                assert set(s.trial) == set(q.trial)
            else:
                assert set(s.trial).isdisjoint(q.trial) and q.trial.nunique() == 4
                if n == "kul":
                    assert set(q.trial) == ({0, 1, 4, 5} if record.fold == 1 else {2, 3, 6, 7})
                else:
                    assert (q.trial % 4 == record.fold - 1).all()


def summarize(split, ref, pred, plan, test, holm):
    check(split, ref, pred, plan)
    ids = ["dataset", "person"]
    hit = pred[COLS].eq(pred.truth, axis=0)
    # Pool the out-of-fold predictions before computing balanced accuracy per listener/seed.
    acc = hit.groupby([pred.dataset, pred.person, pred.fold.gt(0).rename("across"), pred.truth]).mean()
    acc = acc.groupby(level=[0, 1, 2]).mean() * 100
    people = acc.mean(axis=1).unstack("across")
    people.columns = ["within_pct", "across_pct"]
    people["drop_pp"] = people.within_pct - people.across_pct
    rows = []
    for n in NAMES:
        df = people.loc[n]
        assert len(df) == (16 if n == "kul" else 8)
        within, across = df.within_pct.mean(), df.across_pct.mean()
        delta, lo, hi, p = test(df.drop_pp.to_numpy())
        rows.append([n, len(df), 120, within, across, delta, lo, hi, p])
    results = pd.DataFrame(rows, columns="dataset listeners budget within_pct across_pct drop_pp low high p".split())
    results["p_holm"] = holm(results.p)
    return results, people.reset_index(), acc.rename_axis(index=ids + ["across"]).reset_index()
