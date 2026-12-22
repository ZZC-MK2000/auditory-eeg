"""Untrained timing offset for late evaluation. Candidate order never changes."""

from config import *
from unified_music import acoustic_bank, locate
from attention_data import bandpass
from scipy.signal import resample_poly

for n in ORDER[:2]:
    with np.load(DATA / f"{n}.npz") as a:
        q = np.flatnonzero(meta(n)["query"])
        slots = a["slot"][q]
        slow = bandpass(resample_poly(a["raw"][q], 1, 4, axis=-1), 25, (1, 4))[:, :, 12:113]
    slow -= slow.mean(-1, keepdims=True)
    slow /= np.maximum(slow.std((1, 2), keepdims=True), 1e-6)
    _, _, m = locate(n)
    songs = np.array([x["song"] for x in m["clips"]])
    catalog = np.array([np.flatnonzero(songs == s) for s in np.unique(songs)]).T
    starts = np.array([x["start_s"] for x in m["clips"]])[catalog]
    assert np.all(starts[slots] - starts[slots - 2] == 10)
    bank = acoustic_bank(m, Path(sys.argv[1]))
    for s in (1, 2):
        h = (
            np.einsum(
                "nct,nktl->nkcl", slow.astype("f4"), bank[catalog[slots - s]], optimize=True
            ).reshape(len(q), -1)
            / 101
        )
        if s == 1:
            np.testing.assert_allclose(h, array(n, "T", "shift")[:, :-128], atol=2e-6)
        else:
            np.save(TMP / f"{n}_other.npy", h)
    print(n, len(q), flush=True)
