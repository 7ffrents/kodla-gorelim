"""Ozgun arka plan muzigi (numpy sentezi, ornek/kayit/telifli parca YOK).
Kullanim:  python music.py cikti.wav sure_sn [stil]        (stil: rahat | merak | gerilim)
Modul:     make_music(sure, stil) -> (2, N) float32 @44100
           duck(music, voice_mono) -> sesin altinda muzigi kisar
"""
import sys
import wave
import numpy as np

SR = 44100


def _env(n, a, d, s=0.0, r=0.0):
    """Basit AD(S)R zarfi."""
    t = np.arange(n) / SR
    e = np.minimum(t / max(a, 1e-4), 1.0) * np.exp(-t / max(d, 1e-4))
    return e


def _midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _pad(freqs, n):
    """Hafif detune'lu testere + alcak gecirgen -> sicak pad."""
    t = np.arange(n) / SR
    out = np.zeros(n)
    for f in freqs:
        for det in (-0.004, 0.0, 0.004):
            ph = (f * (1 + det) * t) % 1.0
            out += (2 * ph - 1)
    out /= len(freqs) * 3
    k = 400  # basit hareketli ortalama ~ alcak gecirgen
    out = np.convolve(out, np.ones(k) / k, mode="same")
    fade = np.minimum(np.minimum(t / 0.25, (n / SR - t) / 0.4), 1.0)
    return out * fade


def _pluck(f, n):
    t = np.arange(n) / SR
    tone = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t)
            + 0.15 * np.sin(2 * np.pi * 3 * f * t))
    return tone * _env(n, 0.004, 0.16)


def _bass(f, n):
    t = np.arange(n) / SR
    tone = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t)
    return tone * _env(n, 0.01, 0.35)


def _kick(n=int(0.28 * SR)):
    t = np.arange(n) / SR
    f = 45 + 110 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t * 12)


def _hat(rng, n=int(0.06 * SR)):
    t = np.arange(n) / SR
    x = rng.standard_normal(n)
    x = x - np.concatenate([[0], x[:-1]])  # yuksek geciren
    return x * np.exp(-t * 70) * 0.5


def _reverb(x, amount=0.22):
    out = x.copy()
    for d, g in ((0.037, 0.42), (0.061, 0.32), (0.097, 0.24), (0.141, 0.16)):
        s = int(d * SR)
        out[s:] += x[:-s] * g
    return x * (1 - amount) + out * amount


def _hall(x, sec=2.6, wet=0.38, seed=3):
    """Sentetik gurultu-IR ile uzun, yumusak salon yankisi (FFT evrisimi)."""
    rng = np.random.default_rng(seed)
    n = int(sec * SR)
    ir = rng.standard_normal(n) * np.exp(-np.arange(n) / SR * 2.6)
    ir[: int(0.02 * SR)] *= np.linspace(0, 1, int(0.02 * SR))
    k = 24  # IR'yi biraz yumusat (karanlik salon)
    ir = np.convolve(ir, np.ones(k) / k, mode="same")
    ir /= np.abs(ir).sum() ** 0.5 * 12
    m = len(x) + n
    nf = 1 << (m - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nf) * np.fft.rfft(ir, nf), nf)[: len(x)]
    return x * (1 - wet) + y * wet * 6


def _bell(f, n):
    """Cam/cin cin: harmonik olmayan ust tonlar, uzun sonum."""
    t = np.arange(n) / SR
    tone = (np.sin(2 * np.pi * f * t) + 0.42 * np.sin(2 * np.pi * f * 2.76 * t)
            + 0.18 * np.sin(2 * np.pi * f * 5.4 * t))
    return tone * _env(n, 0.003, 0.9)


def make_rahat(sure, seed=11):
    """Rahatlatici ambient v2: duzenli yumusak nabiz + tekrar eden kucuk motif + pad (ritimli ama sakin)."""
    rng = np.random.default_rng(seed)
    bpm = 84; beat = 60.0 / bpm; bar = 4 * beat
    prog = [(57, 60, 64, 67), (53, 57, 60, 64), (48, 52, 55, 59), (55, 59, 62, 66)]
    roots = [45, 41, 36, 43]
    # her akor icin sabit motif: (sekizlik konumu, nota) -> 4 barda ayni, ezgi gibi hatirlanir
    motif = [[(0, 81), (3, 79), (5, 76)],
             [(0, 77), (3, 76), (5, 72)],
             [(0, 79), (3, 76), (6, 72)],
             [(0, 79), (3, 83), (5, 81)]]
    n = int((sure + 3.0) * SR)
    pad = np.zeros(n); bell = np.zeros(n); arp = np.zeros(n); bas = np.zeros(n); kick = np.zeros(n)
    nbar = int(np.ceil(sure / bar)) + 1
    for b in range(nbar):
        s0 = int(b * bar * SR)
        if s0 >= n:
            break
        ci = b % 4; chord = prog[ci]
        ln = min(int((bar + 1.2) * SR), n - s0)
        t = np.arange(ln) / SR
        swell = np.minimum(t / 0.8, 1.0) * np.minimum((ln / SR - t) / 1.2, 1.0)
        pad[s0:s0 + ln] += _pad([_midi(m) for m in chord], ln) * np.clip(swell, 0, 1)
        seg = min(int((bar + 0.3) * SR), n - s0)
        bas[s0:s0 + seg] += _bass(_midi(roots[ci]), seg)
        # yumusak nabiz: sekizlik arpej (cam), akor notalarinin uzerinde yukselip alcalir
        order = [0, 2, 1, 3, 2, 1, 3, 1]
        for q in range(8):
            sq = s0 + int(q * beat / 2 * SR)
            sg = min(int(0.45 * SR), n - sq)
            if sg > 0:
                arp[sq:sq + sg] += _pluck(_midi(chord[order[q]] + 12), sg) * (0.8 if q % 2 == 0 else 0.5)
        # tekrar eden motif (cam tini)
        for pos, note in motif[ci]:
            sq = s0 + int(pos * beat / 2 * SR)
            sg = min(int(2.0 * SR), n - sq)
            if sg > 0:
                bell[sq:sq + sg] += _bell(_midi(note), sg)
        # cok yumusak kick 1. ve 3. vurusta
        for q in (0, 2):
            sq = s0 + int(q * beat * SR); k = _kick(); sg = min(len(k), n - sq)
            if sg > 0:
                kick[sq:sq + sg] += k[:sg] * 0.45
    d = int(0.75 * beat * SR)                      # noktali sekizlik yanki
    bl = bell.copy(); bl[d:] += bell[:-d] * 0.35
    h = d // 2
    br = np.concatenate([np.zeros(h), bell[:-h]]) + np.concatenate([np.zeros(d), bell[:-d]]) * 0.35
    ar = np.concatenate([np.zeros(int(0.012 * SR)), arp[:-int(0.012 * SR)]])
    left = 0.8 * pad + 0.3 * bl + 0.22 * arp + 0.5 * bas + 0.5 * kick
    right = 0.8 * pad + 0.3 * br + 0.22 * ar + 0.5 * bas + 0.5 * kick
    st = np.stack([_hall(left, wet=0.3), _hall(right, wet=0.3, seed=5)])[:, : int(sure * SR)]
    f = int(1.0 * SR)
    ramp = np.ones(st.shape[1]); ramp[:f] = np.linspace(0, 1, f); ramp[-f:] = np.linspace(1, 0, f)
    st = st * ramp
    st /= max(np.abs(st).max(), 1e-6)
    return (st * 0.9).astype(np.float32)


def make_music(sure, stil="rahat", seed=7):
    if stil == "rahat":
        return make_rahat(sure)
    rng = np.random.default_rng(seed)
    if stil == "gerilim":
        bpm, prog, base = 92, [(57, 60, 64), (53, 57, 60), (55, 59, 62), (52, 56, 59)], 33
        arp_pat = [0, 2, 1, 2, 0, 2, 1, 2]
    else:  # merak: A minor, ilerleyen, hafif
        bpm, prog, base = 104, [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)], 33
        arp_pat = [0, 1, 2, 1, 2, 1, 0, 1]
    beat = 60.0 / bpm
    bar = 4 * beat
    n = int((sure + 2.0) * SR)
    pad = np.zeros(n); arp = np.zeros(n); bas = np.zeros(n); drum = np.zeros(n)
    roots = [57, 53, 48, 55]
    nbar = int(np.ceil(sure / bar)) + 1
    for b in range(nbar):
        chord = prog[b % 4]
        s0 = int(b * bar * SR)
        if s0 >= n:
            break
        ln = min(int(bar * SR), n - s0)
        pad[s0:s0 + ln] += _pad([_midi(m) for m in chord], ln)
        # bas: her vurusta kok (2. vurusta oktav)
        for q in range(4):
            sq = s0 + int(q * beat * SR)
            m = roots[b % 4] - 24 + (12 if q == 2 else 0)
            seg = min(int(beat * SR), n - sq)
            if seg > 0:
                bas[sq:sq + seg] += _bass(_midi(m), seg)
        # arpej: sekizlikler
        for q in range(8):
            sq = s0 + int(q * beat / 2 * SR)
            note = chord[arp_pat[q]] + 12
            seg = min(int(0.35 * SR), n - sq)
            if seg > 0:
                arp[sq:sq + seg] += _pluck(_midi(note), seg) * (0.9 if q % 2 == 0 else 0.6)
        # davul: kick 1-3, hat her sekizlik
        for q in range(4):
            sq = s0 + int(q * beat * SR)
            k = _kick()
            seg = min(len(k), n - sq)
            if seg > 0 and q in (0, 2):
                drum[sq:sq + seg] += k[:seg] * 0.9
        for q in range(8):
            sq = s0 + int((q * 0.5 + 0.25) * beat * SR) if False else s0 + int(q * beat / 2 * SR)
            h = _hat(rng)
            seg = min(len(h), n - sq)
            if seg > 0 and q % 2 == 1:
                drum[sq:sq + seg] += h[:seg] * 0.7
    arp_l = arp; arp_r = np.concatenate([np.zeros(int(0.012 * SR)), arp[:-int(0.012 * SR)]])
    left = 0.55 * pad + 0.45 * arp_l + 0.55 * bas + 0.5 * drum
    right = 0.55 * pad + 0.45 * arp_r + 0.55 * bas + 0.5 * drum
    st = np.stack([_reverb(left), _reverb(right)])
    st = st[:, : int(sure * SR)]
    # giris/cikis
    f = int(0.5 * SR)
    ramp = np.ones(st.shape[1]); ramp[:f] = np.linspace(0, 1, f); ramp[-f:] = np.linspace(1, 0, f)
    st = st * ramp
    st /= max(np.abs(st).max(), 1e-6)
    return (st * 0.9).astype(np.float32)


def duck(music, voice, depth=0.45, smooth=0.12):
    """Ses varken muzik seviyesini 'depth' carpanina indirir (yumusak)."""
    n = music.shape[1]
    v = np.zeros(n, dtype=np.float32)
    m = min(n, len(voice)); v[:m] = np.abs(voice[:m])
    k = int(smooth * SR)
    env = np.convolve(v, np.ones(k) / k, mode="same")
    env = np.clip(env / 0.05, 0, 1)
    gain = 1.0 - (1.0 - depth) * env
    return music * gain


def write_wav(path, x):
    x = np.clip(x, -1, 1)
    data = (x.T * 32767).astype(np.int16) if x.ndim == 2 else (x * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[0] if x.ndim == 2 else 1)
        w.setsampwidth(2); w.setframerate(SR); w.writeframes(data.tobytes())


if __name__ == "__main__":
    out, sure = sys.argv[1], float(sys.argv[2])
    stil = sys.argv[3] if len(sys.argv) > 3 else "rahat"
    write_wav(out, make_music(sure, stil))
