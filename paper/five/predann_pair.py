"""Paired EEG and waveform training. Never present query audio to the classifier."""

from task_models import (
    ROOT,
    SEEDS,
    cases,
    module,
    source,
    encoder,
    archive,
    np,
    torch,
    nn,
    resample_poly,
    threadpool_limits,
)
from pathlib import Path
import soundfile as sf
import os, json


def waveform_bank():
    base = Path(os.environ["NMED_SONGS"])
    from reference_audio import reference_files
    mapping = reference_files(base)
    clips = json.loads((ROOT / "tmp/music_caption/nmedt/manifest.json").read_text(encoding="utf8"))[
        "clips"
    ]
    songs = []
    for i in range(10):
        x, rate = sf.read(base / "Music" / mapping[str(i)]["file"], always_2d=True, dtype="float32")
        assert rate == 44100 and x.shape[1] == 2
        starts = sorted([c["start_s"] for c in clips if c["song"] == i + 21])
        assert len(starts) == 48 and np.diff(starts).min() >= 5
        # Resample each raw segment separately to keep split boundaries intact.
        songs.append(
            np.stack([resample_poly(x[s * rate : (s + 5) * rate].T, 80, 441, axis=-1) for s in starts])
        )
    bank = np.stack(songs)
    assert bank.shape == (10, 48, 2, 40000)
    return bank


def run():
    factory = encoder("pa")
    criterion = module(source("predann_loss.py"), "predann_loss").PredANN_Loss(24, 0.5, 0, 1)
    criterion.mask = criterion.mask.cuda()
    bank = waveform_bank()
    for p, x, y, slot, _, record in cases("nmedt"):
        a = torch.tensor(resample_poly(x, 5, 4, axis=-1).copy(), device="cuda", dtype=torch.float32)
        z = (a - a[:120].mean((0, 2), keepdim=True)) / a[:120].std((0, 2), keepdim=True).clamp_min(1e-6)
        target = torch.as_tensor(y, device="cuda", dtype=torch.long)
        audio = torch.as_tensor(bank[y, slot[:120]], device="cuda")
        for seed in SEEDS:
            torch.manual_seed(seed)
            eeg_net = factory().cuda()
            wav_net = factory().cuda().to(memory_format=torch.channels_last)
            opt = torch.optim.Adam([*eeg_net.parameters(), *wav_net.parameters()], lr=0.003, fused=True)
            for _ in range(25):
                for ix in torch.randperm(120, device="cuda").split(24):
                    opt.zero_grad(set_to_none=True)
                    e, ze = eeg_net(z[ix])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        w, zw = wav_net(audio[ix])
                    ce = nn.functional.cross_entropy
                    loss = (
                        ce(e, target[ix]) + ce(w.float(), target[ix]) + 0.5 * criterion(ze, zw.float())
                    )
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                logits = eeg_net.eval()(z[120:])[0]
                assert torch.isfinite(logits).all() and torch.isfinite(loss)
                yield record("PredANN_pair", seed, logits.argmax(1).cpu().numpy())
            print(p, seed, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        archive("pair", run())
