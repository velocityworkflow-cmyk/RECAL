"""Train, export to ONNX, check parity.  python -m train.train_wakeword"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly
from sklearn.model_selection import train_test_split
from torch.nn import functional as F

from src.detector import WakeWordDetector, make_session
from src.features import (INPUT_SHAPE, SAMPLE_RATE, STREAM_HOP_SAMPLES,
                          WINDOW_SAMPLES, fix_length, log_mel)
from train.model import DSCNN
from train.wavio import load_wav

JITTER = int(0.2 * SAMPLE_RATE)
SPEEDS = range(90, 111, 4)          # percent; changes tempo and pitch together
CLASS_WEIGHTS = (1.5, 1.0)          # [negative, positive]: false positives cost more
PARITY_TOLERANCE = 1e-4


def trim_to_speech(x: np.ndarray) -> np.ndarray:
    """Cut leading and trailing silence so the phrase can be centered."""
    frame = 320
    n = len(x) // frame
    if n == 0:
        return x
    rms = x[: n * frame].reshape(n, frame).std(axis=1)
    floor = np.percentile(rms, 10)
    active = np.flatnonzero(rms > floor + 0.1 * (rms.max() - floor))
    if len(active) == 0:
        return x
    return x[max(0, active[0] - 3) * frame : (active[-1] + 4) * frame]


def speed_variants(x: np.ndarray) -> list:
    return [resample_poly(x, 100, s).astype(np.float32) for s in SPEEDS]


def random_crop(x: np.ndarray, rng) -> np.ndarray:
    if len(x) <= WINDOW_SAMPLES:
        return fix_length(x)
    start = rng.integers(0, len(x) - WINDOW_SAMPLES + 1)
    return x[start : start + WINDOW_SAMPLES]


def add_noise(clean, noise, snr_db, speech_rms):
    noise_rms = np.std(noise)
    if noise_rms < 1e-6:
        return clean
    return clean + noise * (speech_rms / (noise_rms * 10 ** (snr_db / 20)))


def place(segment: np.ndarray, shift: int) -> np.ndarray:
    """Center `segment` in a 1.5 s window, then move it by `shift` samples."""
    out = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    start = (WINDOW_SAMPLES - len(segment)) // 2 + shift
    src_from, dst_from = max(0, -start), max(0, start)
    n = min(len(segment) - src_from, WINDOW_SAMPLES - dst_from)
    out[dst_from : dst_from + n] = segment[src_from : src_from + n]
    return out


def augment_positive(variants, noises, rng) -> np.ndarray:
    segment = variants[rng.integers(len(variants))]
    x = place(segment, int(rng.integers(-JITTER, JITTER + 1)))
    speech_rms = np.std(segment)
    if rng.random() < 0.9:
        noise = random_crop(noises[rng.integers(len(noises))], rng)
        x = add_noise(x, noise, rng.uniform(5, 20), speech_rms)
    x = x + rng.normal(0, rng.uniform(1e-4, 2e-3), WINDOW_SAMPLES)   # mic noise floor
    return np.clip(x * rng.uniform(0.7, 1.3), -1, 1).astype(np.float32)


def augment_negative(noises, rng) -> np.ndarray:
    x = random_crop(noises[rng.integers(len(noises))], rng)
    if rng.random() < 0.5:
        other = random_crop(noises[rng.integers(len(noises))], rng)
        x = add_noise(x, other, rng.uniform(5, 20), max(np.std(x), 1e-3))
    x = x + rng.normal(0, rng.uniform(1e-4, 2e-3), WINDOW_SAMPLES)
    return np.clip(x * rng.uniform(0.7, 1.3), -1, 1).astype(np.float32)


def to_batch(windows) -> torch.Tensor:
    return torch.from_numpy(np.concatenate([log_mel(w) for w in windows]))


def focal_loss(logits, target, gamma=2.0):
    logp = F.log_softmax(logits, dim=1).gather(1, target[:, None]).squeeze(1)
    weight = torch.tensor(CLASS_WEIGHTS, device=logits.device)[target]
    return (weight * (1 - logp.exp()) ** gamma * -logp).mean()


def build_validation(pos, neg, noises, rng):
    windows, labels = [], []
    for variants in pos:
        for _ in range(8):
            windows.append(augment_positive(variants, noises, rng))
            labels.append(1)
    negatives = []
    for x in neg:
        for start in range(0, max(1, len(x) - WINDOW_SAMPLES + 1), SAMPLE_RATE // 2):
            negatives.append(fix_length(x[start : start + WINDOW_SAMPLES]))
    for i in rng.permutation(len(negatives))[:1500]:
        windows.append(negatives[i])
        labels.append(0)
    return to_batch(windows), torch.tensor(labels)


def stream_report(model_path, pos_raw, neg_raw, rng):
    """Replay held-out audio through the real detector, 200 ms at a time."""
    detector = WakeWordDetector(model_path, min_rms=0.003)

    def scores(audio):
        return [detector.score(audio[s : s + WINDOW_SAMPLES])
                for s in range(0, len(audio) - WINDOW_SAMPLES + 1, STREAM_HOP_SAMPLES)]

    def pad():
        return rng.normal(0, 1e-3, WINDOW_SAMPLES).astype(np.float32)

    def count(seq, threshold):
        detector.threshold = threshold
        detector.reset()
        return sum(detector.update(s) for s in seq)

    pos_scores = [scores(np.concatenate([pad(), x, pad()])) for x in pos_raw]
    neg_scores = scores(np.concatenate(neg_raw))
    hours = sum(map(len, neg_raw)) / SAMPLE_RATE / 3600
    print(f"\nHeld-out streaming test ({len(pos_raw)} phrases, {hours * 60:.1f} min negatives)")
    print("threshold  detected  false triggers")
    for t in (0.5, 0.7, 0.85, 0.95):
        hit = sum(count(s, t) > 0 for s in pos_scores)
        print(f"{t:9.2f}  {hit:3d}/{len(pos_scores):<4d}  {count(neg_scores, t):4d}")


def export_onnx(model, path: Path, sample: torch.Tensor):
    model.eval().cpu()
    tmp = path.with_suffix(".tmp.onnx")
    torch.onnx.export(
        model, torch.zeros(INPUT_SHAPE), str(tmp), opset_version=17, dynamo=False,
        input_names=["features"], output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
    )
    session = make_session(str(tmp))
    for batch in (sample[:1], sample[:16]):
        with torch.no_grad():
            expected = model(batch).numpy()
        actual = session.run(None, {"features": batch.numpy()})[0]
        diff = float(np.abs(expected - actual).max())
        if diff > PARITY_TOLERANCE:
            tmp.unlink()
            raise SystemExit(f"ONNX parity failed: max difference {diff:.2e}")
        print(f"Parity OK (batch {len(batch)}): max difference {diff:.2e}")
    tmp.replace(path)
    print(f"Exported {path} ({path.stat().st_size / 1024:.0f} KB)")


def main():
    parser = argparse.ArgumentParser(description="Train the RECAL wake-word model")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="models/recall_that.onnx")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--samples-per-epoch", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = Path(args.data_dir)
    pos_files = sorted((data / "positive").glob("*.wav"))
    neg_files = sorted((data / "negative").rglob("*.wav"))
    if len(pos_files) < 10 or len(neg_files) < 10:
        raise SystemExit(f"Need at least 10 positive and 10 negative files, "
                         f"found {len(pos_files)} and {len(neg_files)}.")

    # Split by file before augmenting, so no recording appears on both sides.
    pos_train, pos_val = train_test_split(pos_files, test_size=0.2, random_state=args.seed)
    neg_train, neg_val = train_test_split(neg_files, test_size=0.2, random_state=args.seed)

    train_pos = [speed_variants(trim_to_speech(load_wav(p))) for p in pos_train]
    val_pos_raw = [load_wav(p) for p in pos_val]
    val_pos = [speed_variants(trim_to_speech(x)) for x in val_pos_raw]
    train_neg = [load_wav(p) for p in neg_train]
    hard_neg = [x for x, p in zip(train_neg, neg_train) if p.name.startswith("nearmiss")]
    val_neg = [load_wav(p) for p in neg_val]

    val_x, val_y = build_validation(val_pos, val_neg, train_neg, rng)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DSCNN().to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,} | device: {device} | "
          f"train files: {len(pos_train)} pos, {len(neg_train)} neg")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = max(1, args.samples_per_epoch // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=3e-3, total_steps=steps * args.epochs)

    best_loss, best_state = float("inf"), None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for _ in range(steps):
            labels = (rng.random(args.batch_size) < 0.3).astype(np.int64)
            x = to_batch([augment_positive(train_pos[rng.integers(len(train_pos))], train_neg, rng)
                          if y else augment_negative(hard_neg if hard_neg and rng.random() < 0.35 else train_neg, rng) for y in labels])
            loss = focal_loss(model(x.to(device)), torch.from_numpy(labels).to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()

        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(b.to(device)).cpu() for b in val_x.split(128)])
        val_loss = focal_loss(logits, val_y).item()
        fired = logits.softmax(1)[:, 1] >= 0.85
        recall = fired[val_y == 1].float().mean().item()
        fpr = fired[val_y == 0].float().mean().item()
        print(f"epoch {epoch:3d}  train {total / steps:.4f}  val {val_loss:.4f}  "
              f"recall@0.85 {recall:.2f}  fpr@0.85 {fpr:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(model, output, val_x[torch.randperm(len(val_x))[:16]])
    stream_report(str(output), val_pos_raw, val_neg, rng)


if __name__ == "__main__":
    main()
