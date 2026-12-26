"""تجهيز داتا TTS: تحويل الـ WAV لـ 22050 Hz mono، وتطبيع الصوت، وكتابة metadata بصيغة LJSpeech."""
import argparse
import csv
import re
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

TARGET_SR = 22050
MIN_SEC, MAX_SEC = 1.0, 15.0


def normalize_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    # إزالة الحروف الخفية الشائعة في النصوص العربية
    text = text.replace("\u200f", "").replace("\u200e", "").replace("\ufeff", "")
    return text


def process(src: Path, dst: Path) -> float:
    audio, sr = sf.read(str(src), always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
    peak = np.max(np.abs(audio)) if audio.size else 0.0
    if peak > 0:
        audio = audio / peak * 0.95  # تطبيع الذروة
    sf.write(str(dst), audio, TARGET_SR, subtype="PCM_16")
    return len(audio) / TARGET_SR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="ملف CSV: path|text (بدون هيدر)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    wav_dir = out / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    base = Path(args.manifest).parent

    rows = []
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            if "|" not in line:
                continue
            rel, text = line.rstrip("\n").split("|", 1)
            rows.append((rel.strip(), normalize_text(text)))

    kept, skipped = [], 0
    for i, (rel, text) in enumerate(tqdm(rows, desc="processing")):
        src = (base / rel) if not Path(rel).is_absolute() else Path(rel)
        if not src.exists() or not text:
            skipped += 1
            continue
        name = f"male_{i:05d}"
        dst = wav_dir / f"{name}.wav"
        dur = process(src, dst)
        if not (MIN_SEC <= dur <= MAX_SEC):
            dst.unlink(missing_ok=True)
            skipped += 1
            continue
        kept.append((name, text))

    with open(out / "metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="|", lineterminator="\n")
        for name, text in kept:
            w.writerow([name, text, text])

    total_h = sum(sf.info(str(wav_dir / f"{n}.wav")).duration for n, _ in kept) / 3600
    print(f"kept={len(kept)} skipped={skipped} total_hours={total_h:.2f}")


if __name__ == "__main__":
    main()
