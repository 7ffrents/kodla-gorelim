"""Turkce TTS: CC0 piper sesleri (fettah, fahrettin). Kullanim:
   python tts.py "metin" cikti.wav [fettah|fahrettin]
On kosul: pip install piper-tts. Model yoksa GitHub releases'ten indirilir (~67 MB, /tmp/tts).
NOT: dfki sesi CC BY-NC-SA (ticari yasak) -> KULLANMA."""
import subprocess
import sys
from pathlib import Path

CACHE = Path("/tmp/tts")
BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"


# "Dolgun" ses: piper ciktisi ince ve robotik; sakin uretim + ffmpeg ile sicak/dolgun mastering.
FX = ("highpass=f=65,"
      "equalizer=f=140:t=q:w=0.9:g=4.5,"       # govde / dolgunluk
      "equalizer=f=320:t=q:w=1.2:g=-2.0,"      # camurlasmayi al
      "equalizer=f=2800:t=q:w=1.0:g=2.5,"      # netlik
      "equalizer=f=7200:t=q:w=2.0:g=-3.0,"     # tislamayi yumusat
      "acompressor=threshold=-24dB:ratio=3.2:attack=6:release=120:makeup=5,"
      "aecho=0.85:0.9:28|55:0.16|0.08,"        # hafif oda yankisi
      "loudnorm=I=-15:TP=-1.5:LRA=7,"
      "aresample=44100")


def synth(text, out_wav, voice="fahrettin", style="dolgun"):
    if voice not in ("fettah", "fahrettin"):
        raise SystemExit("Yalniz CC0 sesler: fettah, fahrettin")
    name = f"vits-piper-tr_TR-{voice}-medium"
    model = CACHE / name / f"tr_TR-{voice}-medium.onnx"
    if not model.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tar = CACHE / f"{name}.tar.bz2"
        subprocess.run(["curl", "-sL", "-o", str(tar), f"{BASE}{name}.tar.bz2"], check=True)
        subprocess.run(["tar", "xjf", str(tar), "-C", str(CACHE)], check=True)
    out_wav = Path(out_wav)
    if style == "ham":
        subprocess.run([sys.executable, "-m", "piper", "-m", str(model), "-f", str(out_wav)],
                       input=text.encode("utf-8"), check=True)
        return
    raw = out_wav.with_suffix(".raw.wav")
    subprocess.run(
        [sys.executable, "-m", "piper", "-m", str(model), "-f", str(raw),
         "--length-scale", "1.04", "--noise-scale", "0.5", "--noise-w-scale", "0.6",
         "--sentence-silence", "0.3"],
        input=text.encode("utf-8"), check=True,
    )
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-af", FX,
                    "-ac", "1", str(out_wav)], check=True)
    raw.unlink()


if __name__ == "__main__":
    synth(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "fahrettin")
