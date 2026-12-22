"""Physical NMED-T audio onset from the first timing click after each song code."""

from pathlib import Path
import h5py


def audio_onsets(dataset):
    dataset = Path(dataset)
    records = {}
    provenance = []
    for path in sorted(dataset.glob("*_raw.mat")):
        session = path.stem.removesuffix("_raw")
        with h5py.File(path, "r") as f:
            assert float(f["fs"][0, 0]) == 1000
            events = [
                ("".join(map(chr, f[a][()].ravel())), int(f[b][()].item()))
                for a, b, *_ in f["DIN_1"][()]
            ]
            for i, (code, trigger) in enumerate(events):
                if code not in {f"DI{s}" for s in range(21, 31)}:
                    continue
                click_code, click = events[i + 1]
                if click_code != "D128" or not 1000 <= click - trigger <= 1200:
                    raise ValueError(f"Invalid timing click in {session}, {code}")
                song = int(code[2:])
                key = (session.split("_")[0], song)
                if key in records:
                    raise ValueError(f"Duplicate playback {key}")
                records[key] = (session, (click - 1000) / 1000)
                provenance.append(
                    dict(
                        session=session,
                        song=song,
                        trigger_sample=trigger,
                        click_sample=click,
                        onset_sample=click - 1000,
                    )
                )
    if len(records) != 200 or len({k[0] for k in records}) != 20:
        raise ValueError(f"Expected 200 complete playbacks, found {len(records)}")
    return records, provenance
