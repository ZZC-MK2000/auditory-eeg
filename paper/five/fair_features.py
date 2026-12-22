"""Recompute every NMED-T feature from corrected windows, preserving the release architecture."""

from fair_prepare import *
import torch
import pandas as pd
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(ROOT / "ci_transfer"))
from attention_data import CHANNELS, bandpass
from evaluate import montage, _make_interpolation_matrix, MusicCaptionEncoder
from joint_four_data import extract
from unified_music import acoustic_bank
from unified_spatial_moe import UnifiedSpatialMoE
from p0_features import covariances, blocks
from complete_spatial_model import CompleteSpatialDecoder
from joint_adaptation import log_bandpower
from probe_native_spatial import covariance_features
from instrument_spatial import BROAD


@torch.no_grad()
def prepare():
    source = ROOT / "results/music_caption_pilot/nmedt_5s_block_moe_audio_3seed/regional_csp_s0.pt"
    ck = torch.load(source, map_location="cpu", weights_only=True)
    teacher = MusicCaptionEncoder(ck["state_dict"]["spatial_filters"], **ck["model"])
    teacher.load_state_dict(ck["state_dict"])
    teacher.eval()
    parent = ROOT / "results/unified_benchmark/joint_four/known_listeners/complete_spatial/model.pt"
    ck = torch.load(parent, map_location="cpu", weights_only=True)
    base = CompleteSpatialDecoder(ck["model"]["encoder.spatial_filters"])
    base.load_state_dict(ck["model"])
    base.eval()
    m = json.loads((ROOT / "tmp/music_caption/nmedt/manifest.json").read_text(encoding="utf8"))
    native = np.load(WORK / "eeg82_200.npy", mmap_mode="r")
    egi, standard = montage("GSN-HydroCel-128"), montage("standard_1005")
    projection = _make_interpolation_matrix(
        np.array([egi[k] for k in m["electrode_order"]]), np.array([standard[k] for k in CHANNELS])
    ).astype("f4")
    old = np.load(ROOT / "tmp/unified/joint_four_v1/nmedt.npz")
    lag = acoustic_bank(m, Path(os.environ["NMED_SONGS"]).parent)
    # acoustic_bank expects the dataset directory containing NMED-T.
    catalog = np.array(
        [[i for i, c in enumerate(m["clips"]) if c["song"] == s] for s in range(21, 31)]
    )
    chunks = {
        k: []
        for k in [
            "P",
            "band",
            "full",
            "space",
            "timing",
            "negative",
            "raw",
            "native_full",
            "native_csp",
        ]
    }
    filters = teacher.spatial_filters.numpy().astype("f8")
    for i in range(0, len(native), 32):
        x = np.array(native[i : i + 32])
        slot = old["slot"][i : i + len(x)]
        take = catalog.T[slot]
        d = extract(
            projection @ x, 200, take, np.load(ROOT / "tmp/music_caption/nmedt/audio.npy"), lag
        )
        negative = extract(
            projection @ x,
            200,
            catalog.T[np.maximum(slot - 1, 0)],
            np.load(ROOT / "tmp/music_caption/nmedt/audio.npy"),
            lag,
        )["timing"]
        _, full = covariances(d["raw"])
        bands = teacher.standardize(teacher.band_features(torch.from_numpy(x)))
        native_power = log_bandpower(x)
        ins = [
            bands,
            torch.from_numpy(d["space"]),
            torch.from_numpy(d["timing"]),
            torch.from_numpy(d["audio"]),
            torch.ones(len(x)),
            torch.from_numpy(native_power),
            torch.from_numpy(full),
        ]
        p = blocks(base, "nmedt", ins, ["P"])["P"]
        vals = dict(
            P=p,
            band=bands.numpy(),
            full=full,
            space=d["space"],
            timing=d["timing"],
            negative=negative,
            raw=d["raw"],
        )
        native_cov = {k: [] for k in ["native_full", "native_csp"]}
        ref = x - x.mean(1, keepdims=True)
        for band in BROAD:
            v = bandpass(ref, 200, band)
            v -= v.mean(-1, keepdims=True)
            cov = v @ v.transpose(0, 2, 1)
            native_cov["native_full"].append(covariance_features(cov))
            native_cov["native_csp"].append(covariance_features(filters @ cov @ filters.T))
        vals.update({k: np.concatenate(v, 1) for k, v in native_cov.items()})
        for k, v in vals.items():
            chunks[k].append(v)
        if i % 960 == 0:
            print(i, flush=True)
    for k, v in chunks.items():
        np.save(WORK / ("nmed_" + k + ".npy"), np.concatenate(v).astype("f4"))
    (OUT / "feature_inputs.json").write_text(
        json.dumps(
            dict(
                inputs=json.loads((OUT / "inputs.json").read_text()),
                initial_weights={
                    str(p.relative_to(ROOT)): hashlib.file_digest(
                        p.open("rb"), "sha256"
                    ).hexdigest()
                    for p in [source, parent]
                },
                note="Early-window pretrained initialization retained; every evaluation feature regenerated on the corrected clock.",
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    print("feature preparation complete", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        prepare()
