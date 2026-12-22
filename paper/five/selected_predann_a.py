"""NMED-T, 30 s stratified split. Reference-audio adaptation, not original WAV training."""

from selected_models import WORK, DEST
import os, torch
from torch import nn
from report import read, np, pd
from pathlib import Path
from predann_audit import design, PEOPLE, CACHE
from selected_encoder import robust, atomic_save
from scipy.signal import resample_poly
import soundfile as sf
import json
from functools import lru_cache
from task_models import source, module, encoder


@lru_cache(maxsize=200)
def raw(p, s):
    return np.load(CACHE / f"{p}_{s+21}_1.npy", mmap_mode="r")


def audio_bank():
    base = Path(os.environ["NMED_SONGS"])
    from reference_audio import reference_files
    mapping = reference_files(base)
    songs = []
    for i in range(10):
        x, rate = sf.read(base / "Music" / mapping[str(i)]["file"], always_2d=True, dtype="float32")
        assert rate == 44100 and x.shape[1] == 2
        # Resample per 30 s block. The reference waveform cannot be certified sample-aligned.
        songs.append(
            np.stack(
                [
                    resample_poly(x[j * rate : (j + 30) * rate].T, 80, 441, axis=-1)
                    for j in range(0, 240, 30)
                ]
            )
        )
    return np.stack(songs)


def main():
    valid = design().query("subset=='validation'").copy()
    archive = read("audit_original.csv.gz").query("subset=='validation'")
    np.testing.assert_array_equal(
        archive[valid.columns].to_numpy(dtype=str), valid.to_numpy(dtype=str)
    )
    held = set(zip(valid.person, valid.truth, valid.chunk))
    train = np.array(
        [(p, s, b) for p in PEOPLE for s in range(10) for b in range(8) if (p, s, b) not in held]
    )
    assert len(train) == 1200 and len(held) == 400 and len(valid) == 5600
    torch.manual_seed(42)
    factory = encoder("pa")
    eeg = factory().cuda().to(memory_format=torch.channels_last)
    wav = factory().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.Adam([*eeg.parameters(), *wav.parameters()], lr=0.003, fused=True)
    lossfn = module(source("predann_loss.py"), "a_loss").PredANN_Loss(24, 0.5, 1, 1)
    lossfn.mask = lossfn.mask.cuda()
    path = WORK / "selected_pa_A.pt"
    history = []
    if path.exists():
        ck = torch.load(path, weights_only=True, map_location="cuda")
        eeg.load_state_dict(ck["eeg"])
        wav.load_state_dict(ck["wav"])
        opt.load_state_dict(ck["opt"])
        torch.cuda.set_rng_state(ck["rng"].cpu())
        history = ck["hist"]
    bank = audio_bank()
    for epoch in range(len(history) + 1, 26):
        rng = np.random.default_rng([42, epoch])
        total = 0.0
        for batch in np.split(rng.permutation(train), 50):
            eeg_rows = []
            aud_rows = []
            for (p, s, b), off in zip(batch, rng.integers(0, 3375, len(batch))):
                j = b * 3750 + 25 + off
                eeg_rows.append(raw(p, s)[:, j : j + 375])
                aud_rows.append(bank[s, b, :, off * 64 : off * 64 + 24000])
            z = robust(torch.tensor(np.stack(eeg_rows), device="cuda"))
            a = torch.tensor(np.stack(aud_rows), device="cuda")
            target = torch.tensor(batch[:, 1], device="cuda", dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e, ze = eeg(nn.functional.pad(z, (177, 177)))
                w, zw = wav(nn.functional.pad(a, (4067, 4068)))
            loss = (
                nn.functional.cross_entropy(e.float(), target)
                + nn.functional.cross_entropy(w.float(), target)
                + 0.05 * lossfn(ze.float(), zw.float())
            )
            loss.backward()
            opt.step()
            total += loss.item() / 50
        assert np.isfinite(total)
        history.append(dict(epoch=epoch, train_loss=total))
        atomic_save(
            dict(
                eeg=eeg.state_dict(),
                wav=wav.state_dict(),
                opt=opt.state_dict(),
                rng=torch.cuda.get_rng_state(),
                hist=history,
            ),
            path,
        )
        pd.DataFrame(history).to_csv(DEST / "A_PredANN_training.csv", index=False)
        print(epoch, total, flush=True)
    preds = []
    eeg.eval()
    with torch.no_grad():
        for j in range(0, len(valid), 12):
            rows = valid.iloc[j : j + 12]
            clips = np.stack(
                [
                    raw(r.person, r.truth)[:, r.start125 : r.start125 + 375]
                    for r in rows.itertuples()
                ]
            )
            z = robust(torch.tensor(clips, device="cuda"))
            score = eeg(nn.functional.pad(z, (177, 177)))[0]
            assert score.isfinite().all()
            preds.extend(score.argmax(1).cpu().tolist())
    valid["prediction"] = preds
    valid.to_csv(DEST / "A_PredANN.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print("A: PredANN, 3s", len(valid), (valid.truth == valid.prediction).mean(), flush=True)


if __name__ == "__main__":
    main()
