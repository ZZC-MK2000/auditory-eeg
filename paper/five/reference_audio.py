"""Confirm that locally supplied NMED-T reference waveforms match the comparison."""
import csv, hashlib, json
from pathlib import Path

def reference_files(base):
    protocol = Path(__file__).resolve().parents[2]/"protocol"
    path = base/"song_mapping.json"
    mapping = json.loads((path if path.exists() else protocol/"nmedt/song_mapping.json").read_text(encoding="utf8"))
    with (protocol/"task_audio_sources.csv").open(encoding="utf8") as stream:
        expected = {int(r["stimulus"])-21:r["sha256"] for r in csv.DictReader(stream) if r["dataset"]=="nmedt"}
    assert set(expected)==set(range(10))
    for i,digest in expected.items():
        path = base/"Music"/mapping[str(i)]["file"]
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Missing or different reference MP3 for song {i+21}: {path}")
    return mapping
