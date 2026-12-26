"""
سكريبت واحد يعمل كل حاجة على Kaggle بدون تدخل:
1) يلاقي داتا Arabic Speech Corpus في /kaggle/input
2) يحوّل النصوص من Buckwalter للعربي
3) يجهز الداتا (22050 Hz mono)
4) يثبّت Piper ويدرّب (fine-tuning من checkpoint إنجليزي)
5) يحفظ كل حاجة في /kaggle/working

التشغيل: Notebook جديد → Settings: GPU + Internet ON → Add Input (الداتا) → شغّل السطر:
    !python kaggle/train_all.py
"""
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/<YOUR_GITHUB_USER>/arabic-tts-voice.git"  # غيّرها لاسم حسابك
WORK = Path("/kaggle/working")
RAW = WORK / "raw"
PROC = WORK / "processed"
PIPER_DIR = WORK / "piper1-gpl"
CACHE = WORK / "cache"
CONFIG = WORK / "ar_male_config.json"
VOICE_NAME = "arabic_male_msa"
ESPEAK_VOICE = "ar"
MAX_EPOCHS = 300  # عدّله حسب وقت الجلسة؛ الـ checkpoints بتتحفظ دايمًا
WARMSTART_REPO = "rhasspy/piper-checkpoints"
WARMSTART_FILE = "en/en_US/lessac/medium/epoch=2164-step=1355540.ckpt"

# خريطة Buckwalter → عربي (تحويل الحروف اللاتينية للعربي)
BW2AR = {
    "'": "ء", "|": "آ", ">": "أ", "&": "ؤ", "<": "إ", "}": "ئ", "A": "ا",
    "b": "ب", "p": "ة", "t": "ت", "v": "ث", "j": "ج", "H": "ح", "x": "خ",
    "d": "د", "*": "ذ", "r": "ر", "z": "ز", "s": "س", "$": "ش", "S": "ص",
    "D": "ض", "T": "ط", "Z": "ظ", "E": "ع", "g": "غ", "_": "ـ", "f": "ف",
    "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و",
    "Y": "ى", "y": "ي", "F": "ً", "N": "ٌ", "K": "ٍ", "a": "َ", "u": "ُ",
    "i": "ِ", "~": "ّ", "o": "ْ",
}


def buckwalter_to_arabic(s: str) -> str:
    return "".join(BW2AR.get(ch, ch) for ch in s)


def run(cmd, **kw):
    print(">>", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


def find_corpus():
    """يرجع (مجلد الـ wav, ملف النصوص أو None)."""
    wavs = glob.glob("/kaggle/input/**/*.wav", recursive=True)
    if not wavs:
        sys.exit("ERROR: ما لقيتش ملفات wav. اتأكد إنك عملت Add Input للداتا.")
    wav_dir = Path(os.path.commonpath(wavs))
    if wav_dir.is_file():
        wav_dir = wav_dir.parent
    trans = glob.glob("/kaggle/input/**/orthographic-transcript*.txt", recursive=True)
    print(f"found {len(wavs)} wav files in {wav_dir}; transcript={trans[:1]}")
    return wavs, trans[0] if trans else None


def build_manifest(wavs, trans_file):
    """يكتب manifest.csv بصيغة: مسار_الـ_wav|النص_العربي"""
    RAW.mkdir(parents=True, exist_ok=True)
    texts = {}
    if trans_file:
        # صيغة الملف: "[wav_filename]" "[transcript]" في كل سطر
        for line in Path(trans_file).read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.replace('"', "").strip().split(None, 1)
            if len(parts) == 2:
                texts[Path(parts[0]).stem] = parts[1]
    rows = []
    for w in sorted(wavs):
        stem = Path(w).stem
        text = texts.get(stem)
        if text is None:  # احتياطي: ملف .lab بجانب الـ wav
            lab = Path(w).with_suffix(".lab")
            if lab.exists():
                text = lab.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        rows.append(f"{w}|{buckwalter_to_arabic(text)}")
    manifest = RAW / "manifest.csv"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"manifest rows: {len(rows)}")
    if not rows:
        sys.exit("ERROR: ما اتعملش أي سطر في الـ manifest. اتأكد من ملفات النصوص.")
    return manifest


def install_piper():
    run("apt-get update -qq && apt-get install -y -qq espeak-ng build-essential cmake ninja-build")
    if not PIPER_DIR.exists():
        run(f"git clone --depth 1 https://github.com/OHF-Voice/piper1-gpl.git {PIPER_DIR}")
    run(f"cd {PIPER_DIR} && pip install -q -e '.[train]' && ./build_monotonic_align.sh")


def download_warmstart():
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=WARMSTART_REPO, filename=WARMSTART_FILE, repo_type="dataset",
                           local_dir=WORK / "base")


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    wavs, trans = find_corpus()
    manifest = build_manifest(wavs, trans)

    run(f"cd {WORK} && (test -d arabic-tts-voice || git clone --depth 1 {REPO_URL} arabic-tts-voice)")
    run(f"cd {WORK}/arabic-tts-voice && python scripts/prepare_dataset.py --manifest {manifest} --out {PROC}")
    run(f"python {WORK}/arabic-tts-voice/scripts/check_dataset.py {PROC}")

    install_piper()
    ckpt = download_warmstart()

    # التدريب: بيحفظ checkpoints في CACHE دايمًا، فلو الجلسة وقفت بنكمل من آخر واحد
    train_cmd = (
        f"cd {PIPER_DIR} && python3 -m piper_tts.train fit "
        f"--data.voice_name {VOICE_NAME} "
        f"--data.csv_path {PROC}/metadata.csv "
        f"--data.audio_dir {PROC}/wavs/ "
        f"--model.sample_rate 22050 "
        f"--data.espeak_voice {ESPEAK_VOICE} "
        f"--data.cache_dir {CACHE} "
        f"--data.config_path {CONFIG} "
        f"--data.batch_size 16 "
        f"--trainer.max_epochs {MAX_EPOCHS} "
        f"--model.warmstart_ckpt {ckpt}"
    )
    run(train_cmd)

    # حفظ النتائج في Output
    out = WORK / "output"
    out.mkdir(exist_ok=True)
    shutil.copy(CONFIG, out / CONFIG.name) if CONFIG.exists() else None
    for c in glob.glob(str(CACHE / "**" / "*.ckpt"), recursive=True):
        shutil.copy(c, out)
    print("DONE. الملفات في /kaggle/working/output")


if __name__ == "__main__":
    main()
