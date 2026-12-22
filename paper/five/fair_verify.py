"""Verify physical timing and disjoint support/query provenance before publishing A/B results."""

from fair_prepare import *
import pandas as pd


def verify():
    d = pd.read_csv(OUT / "nmed_windows.csv", dtype={"person": str})
    a = pd.read_csv(OUT / "nmed_onsets.csv")
    assert len(a) == 200 and not a.duplicated(["session", "song"]).any()
    assert (a.onset_sample == a.click_sample - 1000).all()
    delta = a.onset_sample - a.trigger_sample
    assert tuple(delta.quantile([0, 0.5, 1])) == (48, 77, 96)
    assert len(d) == 9600 and not d.duplicated(["person", "truth", "slot"]).any()
    assert (d.groupby(["person", "truth"]).size() == 48).all()
    assert (d.start_s == 15 + 5 * d.slot).all()
    onsets = a.set_index(["session", "song"]).onset_sample
    np.testing.assert_array_equal(
        d.onset_sample, [onsets[s, y + 21] for s, y in zip(d.session, d.truth)]
    )
    source = json.loads((OUT / "inputs.json").read_text())
    for name, digest in source["input_hashes"].items():
        with (WORK / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    from task_models import manifest

    for r in manifest("nmedt").itertuples():
        s, q = [np.fromstring(v, sep=" ", dtype=int) for v in [r.support, r.query]]
        assert len(s) == 120 and len(q) == 60 and not np.intersect1d(s, q).size
        assert (d.iloc[np.r_[s, q]].person == r.person).all()
        assert d.iloc[s].slot.max() < 42 and d.iloc[q].slot.min() == 42
        assert (d.iloc[s].truth.value_counts() == 12).all()
        assert (d.iloc[q].truth.value_counts() == 6).all()
    print(
        "Verified 200 physical onsets, 9600 corrected windows and 20 matched 120/60-window splits."
    )


if __name__ == "__main__":
    verify()
