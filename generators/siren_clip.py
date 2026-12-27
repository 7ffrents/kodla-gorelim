"""Siren calisirken: kafa doner, ufleyici kanatlari doner, korna ses halkalari yayar. Cikti: mp4 (sentezlenmis siren sesiyle)."""
import sys, math, subprocess, os, numpy as np
sys.path.insert(0, '/home/claude/kodla-gorelim/generators')
from engine3d import Engine, T, S, Rx, Ry, Rz, post
from siren3d import Siren
W, H, FPS, DUR = 1280, 720, 24, 8.0
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/siren/siren_calisiyor.mp4"
eng = Engine(W, H, samples=4, shadow_res=2048); siren = Siren(eng)
POLE = 3.4; HEADC = POLE + 1.6
def scene(t, rings):
    eng.draw("cyl", T(0, -0.15, 0) @ S(90, 0.3, 90), "#6f9a4a", mat=7, spec=0.05)
    eng.draw("cyl", T(0, 0.15, 0) @ S(1.6, 0.3, 1.6), "#9a9a96", spec=0.1)
    eng.draw("cyl", T(0, 0.3 + (POLE - 0.3) / 2, 0) @ S(0.34, POLE - 0.3, 0.34), "#8e867c", spec=0.1)
    eng.draw("cyl", T(0, 0.42, 0) @ S(0.52, 0.24, 0.52), "#7d7a74", spec=0.1)
    head = 2 * math.pi * (t / DUR) * 0.9
    jit = 0.004 * math.sin(t * 90)
    siren.draw(T(jit, POLE, 0), head=head, fan=t * 38.0)
    if rings:
        # korna agzindan yayilan ses halkalari (yari saydam), kafayla birlikte doner
        Hm = T(0, POLE + 0.34, 0) @ Ry(head) @ T(0, 1.24 + 0.02, 0.02) @ T(0, 0, 2.2)
        for k in range(5):
            ph = ((t * 1.6) + k / 5.0) % 1.0
            sc = 0.9 + ph * 5.0
            eng.draw("torus", Hm @ T(0, 0, ph * 4.0) @ Rx(math.pi / 2) @ S(sc, sc, sc * 0.55), "#ffe9a8", emissive=1.0, alpha=0.5 * (1 - ph), depth_write=False, cast=False)
def frame(i):
    t = i / FPS
    a = -0.9 + 1.6 * (t / DUR)                   # kamera yavasca etrafta doner
    ex, ez = 9.0 * math.sin(a + 0.5), 9.0 * math.cos(a + 0.5)
    eye = (ex, HEADC + 0.6 + 0.5 * math.sin(t * 0.5), ez); tgt = (0.0, HEADC - 0.1, 0.4)
    eng.shadow_begin((0, POLE, 0), 7.0); scene(t, False)
    eng.begin(eye, tgt, 36, "#9cc3e6"); scene(t, True)
    return post(eng.end())
# ses: yukselip alcalan "wail" (kodla sentez)
n = int(44100 * DUR); tt = np.arange(n) / 44100
f = 420 + 360 * (0.5 - 0.5 * np.cos(2 * math.pi * tt / 4.0))
ph = 2 * math.pi * np.cumsum(f) / 44100
env = np.clip(tt / 0.6, 0, 1) * np.clip((DUR - tt) / 0.8, 0, 1)
sig = (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph) + 0.15 * np.sin(5 * ph)) * env * 0.25
sig += (np.random.RandomState(1).randn(n) * 0.01) * env
wav = "/tmp/siren/wail.wav"
import wave
with wave.open(wav, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100); w.writeframes((np.clip(sig, -1, 1) * 32767).astype("<i2").tobytes())
p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
                      "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", OUT], stdin=subprocess.PIPE)
for i in range(int(DUR * FPS)):
    p.stdin.write(np.ascontiguousarray(frame(i)).tobytes())
p.stdin.close(); p.wait(); print("ok", OUT)
