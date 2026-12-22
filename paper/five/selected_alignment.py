"""Check native speech timestamps against 19-channel parent windows before slicing into seconds."""

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly
from selected_models import D, TMP, ROOT, DEST, cases, manifest

CHANNELS = "FP1 FP2 F7 F3 FZ F4 F8 T7 C3 CZ C4 T8 P7 P3 PZ P4 P8 O1 O2".split()


def main():
    rows = []
    for n in ["dtu", "kul"]:
        if n == "kul":
            channels = json.loads((D / "kul_sources.json").read_text())["channels"]
            data = TMP / "kul.npz"
        else:
            data = ROOT / "tmp/unified/joint_four_v1/dtu.npz"
        with np.load(data) as d:
            raw = d["raw"]
        for (who, x, _, _, q, _), r in zip(
            cases(n, "PCRNet"), manifest(n).itertuples(), strict=True
        ):
            assert who == r.person
            if n == "dtu":
                base = Path(
                    os.getenv("DTU_PREPROC", "raw/DTU/DATA_preproc")
                )
                info = loadmat(
                    base / f"{who}_data_preproc.mat", squeeze_me=True, struct_as_record=False
                )["data"]
                channels = [v.upper() for v in info.dim.chan.eeg[0][:64]]
            subset = x[:, [channels.index(c) for c in CHANNELS]]
            common = resample_poly(subset, 100, x.shape[-1] // 5, axis=-1).astype("f4")
            common -= common.mean(axis=1, keepdims=True)
            expected = raw[np.r_[np.fromstring(r.support, dtype=int, sep=" "), q]]
            error = float(np.abs(common - expected).max())
            np.testing.assert_allclose(common, expected, atol=1e-4, rtol=1e-5)
            rows.append((n, who, x.shape[-1] // 5, 120, len(q), 5 * len(q), error))
            print(rows[-1], flush=True)
    assert len(rows) == 34
    pd.DataFrame(
        rows, columns="dataset person rate support query decisions max_abs_error".split()
    ).to_csv(DEST / "speech_alignment.csv", index=False)


if __name__ == "__main__":
    main()
