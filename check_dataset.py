"""فحص سريع للداتا المجهزة: الملفات الناقصة، والنصوص الفاضية، والنسبة المئوية للمدة."""
import sys
from pathlib import Path

import soundfile as sf

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed")
meta = root / "metadata.csv"
assert meta.exists(), f"missing {meta}"
bad = 0
n = 0
for line in meta.read_text(encoding="utf-8").splitlines():
    name, text, _ = line.split("|")
    n += 1
    wav = root / "wavs" / f"{name}.wav"
    if not wav.exists() or not text.strip():
        bad += 1
        continue
    info = sf.info(str(wav))
    if info.samplerate != 22050 or info.channels != 1:
        bad += 1
print(f"checked={n} bad={bad}")
sys.exit(1 if bad else 0)
