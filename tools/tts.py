"""Turkce TTS. Varsayilan ses (2026-12-27, Muhammed onayi: "S1 guzel"): Chatterbox Multilingual
(MIT lisansli, modelin kendi hazir sesi, yavas/dogal okuma: exaggeration 0.45, cfg_weight 0.25).
Kullanim:
   python tts.py "metin" cikti.wav            # chatterbox (varsayilan)
   python tts.py "metin" cikti.wav fahrettin  # eski piper sesi (yedek)
On kosul: pip install chatterbox-tts (modeli huggingface.co / hf.co alan adlarindan indirir; erisim izni gerekir).
CPU'da yaklasik 10x gerceklikten yavas (6-7 sn ses ~ 1 dk); ilk yukleme ~30 sn. Cok cumle icin synth_many kullan (model bir kez yuklenir).
Cikti sese insan kulaginin duymadigi PerTh filigrani gomulur (model varsayilani, kapatma).
NOT: piper dfki sesi ticari yasak -> KULLANMA. Piper fettah/fahrettin lisansi dogrulanmadi, yalniz yedek."""
import subprocess
import sys
from pathlib import Path

EXAG, CFG, SEED = 0.45, 0.25, 7
_model = None


def _load():
    global _model
    if _model is None:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        _model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
    return _model


def synth_many(items):
    """items: [(metin, cikti_wav), ...]. Model bir kez yuklenir; cikti 44.1 kHz mono wav."""
    import torch, torchaudio as ta
    m = _load()
    for text, out in items:
        torch.manual_seed(SEED)
        w = m.generate(text, language_id="tr", exaggeration=EXAG, cfg_weight=CFG)
        raw = Path(out).with_suffix(".raw.wav")
        ta.save(str(raw), w, m.sr)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ac", "1", "-ar", "44100", str(out)], check=True)
        raw.unlink()


def synth(text, out_wav, voice="chatterbox", style="dolgun"):
    if voice == "chatterbox":
        return synth_many([(text, out_wav)])
    return _piper(text, out_wav, voice, style)


# ---- yedek: piper (fettah / fahrettin) ----
CACHE = Path("/tmp/tts")
BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
FX = ("highpass=f=65,equalizer=f=140:t=q:w=0.9:g=4.5,equalizer=f=320:t=q:w=1.2:g=-2.0,"
      "equalizer=f=2800:t=q:w=1.0:g=2.5,equalizer=f=7200:t=q:w=2.0:g=-3.0,"
      "acompressor=threshold=-24dB:ratio=3.2:attack=6:release=120:makeup=5,"
      "aecho=0.85:0.9:28|55:0.16|0.08,loudnorm=I=-15:TP=-1.5:LRA=7,aresample=44100")


def _piper(text, out_wav, voice, style):
    if voice not in ("fettah", "fahrettin"):
        raise SystemExit("Sesler: chatterbox (varsayilan), fettah, fahrettin")
    name = f"vits-piper-tr_TR-{voice}-medium"
    model = CACHE / name / f"tr_TR-{voice}-medium.onnx"
    if not model.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tar = CACHE / f"{name}.tar.bz2"
        subprocess.run(["curl", "-sL", "-o", str(tar), f"{BASE}{name}.tar.bz2"], check=True)
        subprocess.run(["tar", "xjf", str(tar), "-C", str(CACHE)], check=True)
    out_wav = Path(out_wav)
    raw = out_wav.with_suffix(".raw.wav")
    subprocess.run([sys.executable, "-m", "piper", "-m", str(model), "-f", str(raw),
                    "--length-scale", "1.04", "--noise-scale", "0.5", "--noise-w-scale", "0.6",
                    "--sentence-silence", "0.3"], input=text.encode("utf-8"), check=True)
    if style == "ham":
        raw.rename(out_wav); return
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-af", FX, "-ac", "1", str(out_wav)], check=True)
    raw.unlink()


if __name__ == "__main__":
    synth(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "chatterbox")
