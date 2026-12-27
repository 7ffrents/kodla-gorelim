"""Dashcam sesi: yagmur, motor, kapi, silecek, korna, sicrama, simsek-gok gurultusu, carpisma, hortum, bip. Hepsi numpy ile sentez (oz.)."""
import sys, os, math, wave
import numpy as np
from scipy import signal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dashcam_video as V

SR = 44100


def bp(x, lo, hi, order=2):
    sos = signal.butter(order, [lo, hi], btype="band", fs=SR, output="sos"); return signal.sosfilt(sos, x)


def lp(x, fc, order=2):
    sos = signal.butter(order, fc, btype="low", fs=SR, output="sos"); return signal.sosfilt(sos, x)


def hp(x, fc, order=2):
    sos = signal.butter(order, fc, btype="high", fs=SR, output="sos"); return signal.sosfilt(sos, x)


def build(out):
    V.init()
    TL = V.TLN
    dur = TL.t_end
    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = np.random.RandomState(5)
    mix = np.zeros(n)

    def add(sig, t0, gain=1.0):
        a = int(t0 * SR)
        if a >= n: return
        b = min(n, a + len(sig))
        if a < 0:
            sig = sig[-a:]; a = 0; b = min(n, a + len(sig))
        mix[a:b] += sig[:b - a] * gain

    def env(x, tt, kind="exp", k=10.0):
        return x * np.exp(-tt * k)

    # arac hizi (m/s) ornekleri
    ts_ = TL.rows[:, 0]; vs_ = TL.rows[:, 2]
    vt = np.interp(t, ts_, vs_, left=vs_[0], right=40.0)
    vt[t >= TL.t_lift] = 40.0
    vt = lp(vt, 4.0, 1)

    # --- yagmur
    wn = rng.randn(n)
    rain = bp(wn, 1800, 7000) * (0.05 + 0.0015 * vt)
    roof = lp(rng.randn(n), 500) * (0.10 + 0.002 * vt) * (0.6 + 0.4 * np.sin(t * 27) ** 2)
    k = np.clip((t - TL.t_tz) / 25.0, 0, 1)
    mix += rain * (1 + 1.5 * k) + roof * (1 + 1.2 * k)

    # --- motor
    on = (t >= TL.t_start_engine + 0.9).astype(float)
    amp = on * np.clip((t - (TL.t_start_engine + 0.9)) / 0.4, 0, 1)
    gear = np.floor(vt / 13.0)
    f0 = 26.0 + (vt - gear * 13.0) * 4.2 + gear * 7.0
    
    ph = 2 * np.pi * np.cumsum(f0) / SR
    eng = sum(np.sin(h * ph + h) / (h ** 1.15) for h in range(1, 8))
    eng += 0.5 * lp(rng.randn(n), 260)
    eng = lp(eng, 1400)
    thr = 0.18 + 0.5 * np.clip(vt / 66.0, 0, 1)
    mix += eng * amp * thr * 0.35
    # marş
    ts0 = TL.t_start_engine
    tt = np.arange(int(0.95 * SR)) / SR
    crank = np.sin(2 * np.pi * (70 + 40 * np.sin(2 * np.pi * 6.5 * tt)) * tt) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 6.5 * tt))) + 0.6 * lp(rng.randn(len(tt)), 500)
    add(crank * 0.5 * np.minimum(1, tt / 0.1), ts0, 0.55)

    # --- kapilar
    def thump(L=0.5, f=85.0, g=1.0):
        tt = np.arange(int(L * SR)) / SR
        return (np.sin(2 * np.pi * f * tt) * np.exp(-tt * 22) + 0.9 * lp(rng.randn(len(tt)), 900) * np.exp(-tt * 30) + 0.3 * hp(rng.randn(len(tt)), 2500) * np.exp(-tt * 90)) * g
    for k_, ts in enumerate(TL.slams):
        add(thump(0.5, 80 + 12 * k_, 1.0), ts, 0.7)

    # --- silecek (Scene ile ayni program)
    for tw in np.arange(TL.t_wipe, TL.t_end, 0.41):
        tt = np.arange(int(0.22 * SR)) / SR
        sw = bp(rng.randn(len(tt)), 1200, 4200) * np.hanning(len(tt))
        add(sw, tw, 0.14)
        add(thump(0.12, 160, 0.35), tw + (0.0 if int(round((tw - TL.t_wipe) / 0.41)) % 2 == 0 else 0.0), 0.25)

    # --- su sicramasi + korna
    tt = np.arange(int(1.3 * SR)) / SR
    wh = lp(rng.randn(len(tt)), 3000) * np.hanning(len(tt)) ** 0.6 + 0.7 * bp(rng.randn(len(tt)), 300, 1500) * np.exp(-tt * 5)
    add(wh, TL.t_c + 0.35, 0.9)
    tt = np.arange(int(0.85 * SR)) / SR
    horn = (np.sign(np.sin(2 * np.pi * 415 * tt)) * 0.5 + np.sign(np.sin(2 * np.pi * 522 * tt)) * 0.5) * 0.25 + 0.4 * (np.sin(2 * np.pi * 415 * tt) + np.sin(2 * np.pi * 522 * tt)) * 0.5
    horn = lp(horn, 3500) * np.minimum(1, tt / 0.02) * np.minimum(1, (0.85 - tt) / 0.06)
    add(horn, TL.t_honk, 0.9)

    # --- karsidan gelen araclar
    cars = V.oncoming_cars()
    for c in cars:
        # gecis zamani: s_c(t) = s_car(t)
        s_c = c["s0"] - c["v"] * ts_
        d = s_c - TL.rows[:, 1]
        idx = np.where((d[:-1] > 0) & (d[1:] <= 0))[0]
        if len(idx) == 0: continue
        tp = ts_[idx[0]]
        rel = c["v"] + vs_[idx[0]]
        lat = abs(c["x"] - V.LANE)
        tt = np.arange(int(0.9 * SR)) / SR
        w = bp(rng.randn(len(tt)), 250, 2600) * (np.hanning(len(tt)) ** 1.5)
        add(w, tp - 0.45, 0.35 * min(1.5, rel / 40.0) / (1 + 0.25 * lat))

    # --- simsek + gok gurultusu
    for (t0, a) in TL.flashes:
        tt = np.arange(int(0.08 * SR)) / SR
        add(hp(rng.randn(len(tt)), 1500) * np.exp(-tt * 40), t0, 0.15 * a)
        dl = 0.25 + (1.0 - a) * 1.6
        tt = np.arange(int(3.0 * SR)) / SR
        th = lp(rng.randn(len(tt)), 140) * np.exp(-tt * 1.3) * np.minimum(1, tt / 0.15)
        th = th + 0.4 * lp(rng.randn(len(tt)), 400) * np.exp(-tt * 2.5)
        add(th, t0 + dl, 0.9 * a)

    # --- carpisma (sol serit araba)
    tk = TL.t_k
    tt = np.arange(int(1.5 * SR)) / SR
    skid = bp(rng.randn(len(tt)), 900, 3000) * (np.sin(2 * np.pi * 7 * tt) * 0.3 + 0.7) * np.minimum(1, tt / 0.3)
    add(skid, tk, 0.28)
    ti = tk + 1.45
    tt = np.arange(int(2.2 * SR)) / SR
    boom = np.sin(2 * np.pi * 52 * tt) * np.exp(-tt * 3.5) + lp(rng.randn(len(tt)), 400) * np.exp(-tt * 5)
    metal = bp(rng.randn(len(tt)), 400, 4500) * np.exp(-tt * 4.5) + hp(rng.randn(len(tt)), 3000) * np.exp(-tt * 12) * 0.5
    add(boom + metal * 0.7, ti, 0.75)

    # --- hortum: ugultu, ruzgar, enkaz
    tz = TL.t_tz
    kz = np.clip((t - tz) / (TL.t_sight - tz), 0, 1)
    kk = np.where(t >= TL.t_lift, 1.0, kz)
    rum = lp(rng.randn(n), 70) * (0.04 + 0.9 * kk ** 1.5) * (t > tz - 3)
    rum += 0.6 * np.sin(2 * np.pi * np.cumsum(34 + 8 * np.sin(t * 0.7)) / SR) * (0.03 + 0.5 * kk ** 1.6) * (t > tz - 3)
    wind = bp(rng.randn(n), 140, 900) * (0.02 + 0.9 * kk ** 1.7) * (0.8 + 0.2 * np.sin(t * 3.1))
    mix += (rum + wind) * 0.8
    # enkaz carpmasi
    tt = np.arange(int(0.2 * SR)) / SR
    tcur = tz + 6
    while tcur < TL.T_IMP:
        k2 = np.clip((tcur - tz) / (TL.t_sight - tz), 0, 1)
        rate = 0.8 + 9.0 * k2 + (14 if tcur > TL.t_sight else 0)
        tcur += rng.exponential(1.0 / rate)
        if tcur >= TL.T_IMP: break
        f = rng.uniform(300, 3000)
        clk = bp(rng.randn(len(tt)), f, min(f * 1.8, 9000)) * np.exp(-tt * rng.uniform(25, 70))
        add(clk, tcur, rng.uniform(0.05, 0.3) * (0.3 + k2))

    # --- fren / kayma
    tt = np.arange(int(2.6 * SR)) / SR
    scr = bp(rng.randn(len(tt)), 800, 3200) * (0.6 + 0.4 * np.sin(2 * np.pi * 11 * tt)) * np.minimum(1, tt / 0.15) * np.minimum(1, (2.6 - tt) / 0.5)
    add(scr, TL.t_sight, 0.45)

    # --- ucus
    tl_ = TL.t_lift
    tt = np.arange(int(6.8 * SR)) / SR
    groan = np.sin(2 * np.pi * np.cumsum(90 - 40 * (tt / 6.8) + 6 * np.sin(tt * 9)) / SR) * np.minimum(1, tt / 0.5) * (1 - 0.5 * tt / 6.8)
    whis = bp(rng.randn(len(tt)), 500, 3000) * (tt / 6.8)
    add(groan * 0.35 + whis * 0.5, tl_, 0.7)
    # dusus ciglik
    tt = np.arange(int((TL.T_IMP - (tl_ + 6.8)) * SR)) / SR
    fall = np.sin(2 * np.pi * np.cumsum(260 + 1500 * (tt / tt[-1]) ** 2) / SR) * 0.35 + bp(rng.randn(len(tt)), 800, 6000) * 0.6
    add(fall * np.minimum(1, tt / 0.6), tl_ + 6.8, 0.4)

    # --- carpma + bip
    ti = TL.T_IMP
    tt = np.arange(int(2.0 * SR)) / SR
    bang = np.sin(2 * np.pi * 48 * tt) * np.exp(-tt * 3) + lp(rng.randn(len(tt)), 500) * np.exp(-tt * 4) + bp(rng.randn(len(tt)), 400, 6000) * np.exp(-tt * 6) * 0.8
    add(bang, ti, 1.0)
    # sesin kesilmesi (kamera bozuldu): sesi kisa surede alcalt
    cut = np.ones(n)
    cut[t >= ti + 0.15] = np.exp(-(t[t >= ti + 0.15] - (ti + 0.15)) * 7.0)
    mix *= cut
    tb0, tb1 = ti + 0.10, ti + 2.8
    tt = np.arange(int((tb1 - tb0) * SR)) / SR
    beep = np.sin(2 * np.pi * 1000 * tt) * 0.9 + 0.15 * np.sign(np.sin(2 * np.pi * 1000 * tt))
    beep *= np.minimum(1, tt / 0.01) * np.minimum(1, (tb1 - tb0 - tt) / 0.03)
    # glitch catirdilari
    g = (rng.rand(len(tt) // 700 + 1) > 0.8).astype(float)
    gl = np.repeat(g, 700)[:len(tt)]
    add(beep * 0.33 + rng.randn(len(tt)) * 0.06 * gl, tb0, 1.0)
    # NO SIGNAL: hafif cizirti
    tn = ti + 2.8
    a = int(tn * SR)
    mix[a:] += hp(rng.randn(n - a), 4000) * 0.004

    # kabin mikrofonu: hafif lp, sert limit
    mix = lp(mix, 9000, 1)
    mix = np.tanh(mix * 1.2) * 0.9
    pk = np.abs(mix).max(); print("tepe", pk)
    pcm = (np.clip(mix, -1, 1) * 32000).astype("<i2")
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())


if __name__ == "__main__":
    build(sys.argv[1])
