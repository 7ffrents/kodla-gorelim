"""Dashcam 2B katmanlari: yagmur cizgileri, on cam damlalari, silecek, su sicramasi, bloom, mercek bozulmasi, gurultu, glitch, NO SIGNAL."""
import math
import numpy as np
import cv2

W, H = 1280, 720
FONT = cv2.FONT_HERSHEY_DUPLEX


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


class Rain:
    def __init__(self, n=520, seed=3):
        r = np.random.RandomState(seed)
        self.X = r.uniform(-14, 14, n); self.Y = r.uniform(-0.5, 12, n); self.Z = r.uniform(1.5, 48, n)
        self.a = r.uniform(0.5, 1.0, n)

    def layer(self, t, v, f_px, wind=0.0, gain=0.5):
        """t sn; v arac hizi m/s; sahte: arac-yerel uzayda dusen damlalar, ekrana izdusum."""
        lay = np.zeros((H, W), np.uint8)
        Z0 = (self.Z - v * t) % 48.0 + 1.2
        Y0 = (self.Y - 9.0 * t) % 12.0 - 0.4
        dt = 1 / 24.0 * 1.5
        Z1 = Z0 + v * dt; Y1 = Y0 + 9.0 * dt
        X0 = self.X + wind * (t % 5.0); 
        cx, cy = W / 2, H / 2
        ycam = 1.25
        for i in range(len(Z0)):
            if Z0[i] < 1.5: continue
            x0 = cx + f_px * X0[i] / Z0[i]; y0 = cy - f_px * (Y0[i] - ycam) / Z0[i]
            x1 = cx + f_px * X0[i] / Z1[i]; y1 = cy - f_px * (Y1[i] - ycam) / Z1[i]
            if -50 < x0 < W + 50 and -50 < y0 < H + 50:
                cv2.line(lay, (int(x0), int(y0)), (int(x1), int(y1)), int(255 * self.a[i] * gain), 1, cv2.LINE_AA)
        return lay


class Windshield:
    """Deterministik: tum zaman cizelgesi onceden simule edilir (kareleri paralel render edebilelim diye)."""

    def __init__(self, nframes, fps, theta, rain_rate, splashes, seed=11, preseed=220):
        r = np.random.RandomState(seed)
        self.n = nframes
        self.frames = []        # her kare: (N,3) x,y,r
        drops = [[r.uniform(0, W), r.uniform(0, H * 0.95), r.choice([2.2, 3, 4, 5, 6.5, 9, 13], p=[0.22, 0.26, 0.2, 0.14, 0.1, 0.06, 0.02]), 0.0] for _ in range(preseed)]
        theta_prev = theta[0]
        self.film = np.zeros(nframes)
        piv = [(0.30 * W, 1.06 * H, 0.95 * H), (0.74 * W, 1.06 * H, 0.90 * H)]
        film = 0.0
        for i in range(nframes):
            t = i / fps
            # yeni damlalar
            k = rain_rate[i]
            for _ in range(np.random.RandomState(i * 7 + seed).poisson(k)):
                rr = r.choice([2.2, 3, 4, 5, 6.5, 9, 13], p=[0.22, 0.26, 0.2, 0.14, 0.1, 0.06, 0.02])
                drops.append([r.uniform(0, W), r.uniform(0, H * 0.96), rr, 0.0])
            for (ts, amt) in splashes:
                if i == int(ts * fps):
                    film = 1.0
                    for _ in range(int(amt)):
                        drops.append([r.uniform(0, W), r.uniform(0, H * 0.9), r.choice([5, 8, 11, 15, 20]), 0.0])
            # akis
            for d in drops:
                if d[2] > 4.5 and r.rand() < 0.05 * d[2] / 8: d[3] = r.uniform(1.5, 7) * d[2] / 8
                d[1] += d[3]; d[3] *= 0.97
                if d[3] > 0.1 and d[2] > 3: d[2] *= 0.998
            # silecek
            th = theta[i]
            lo, hi = min(th, theta_prev), max(th, theta_prev)
            if hi - lo > 1e-4:
                keep = []
                for d in drops:
                    cl = False
                    for (px, py, L) in piv:
                        dx, dy = d[0] - px, py - d[1]
                        rad = math.hypot(dx, dy)
                        if rad < L:
                            ang = math.atan2(dy, dx)
                            if lo - 0.04 <= ang <= hi + 0.04: cl = True; break
                    if not cl: keep.append(d)
                drops = keep
                if hi - lo > 0.05: film *= (1.0 - min(1.0, (hi - lo) * 1.3))
            theta_prev = th
            drops = [d for d in drops if d[1] < H + 20][-420:]
            self.frames.append(np.array([[d[0], d[1], d[2]] for d in drops], "f4") if drops else np.zeros((0, 3), "f4"))
            self.film[i] = film
            film *= 0.985

    def apply(self, img, i, theta_i, blur_img=None):
        out = img
        d = self.frames[i]
        film = self.film[i]
        if blur_img is None:
            blur_img = cv2.GaussianBlur(cv2.resize(img, (W // 4, H // 4)), (0, 0), 3)
            blur_img = cv2.resize(blur_img, (W, H))
        if film > 0.02:
            bl2 = cv2.GaussianBlur(cv2.resize(img, (W // 8, H // 8)), (0, 0), 2)
            bl2 = cv2.resize(bl2, (W, H), interpolation=cv2.INTER_CUBIC)
            a = min(0.9, film)
            out = cv2.addWeighted(out, 1 - a, bl2, a, 0)
        if len(d):
            mask = np.zeros((H, W), np.uint8); rim = np.zeros((H, W), np.uint8); hl = np.zeros((H, W), np.uint8)
            for x, y, r in d:
                cv2.circle(mask, (int(x), int(y)), int(r), 255, -1, cv2.LINE_AA)
                cv2.circle(rim, (int(x), int(y)), int(r), 255, 1, cv2.LINE_AA)
                cv2.circle(hl, (int(x - r * 0.35), int(y - r * 0.4)), max(1, int(r * 0.28)), 255, -1)
            lens = cv2.addWeighted(blur_img, 1.25, blur_img, 0, 6)
            m3 = (mask > 0)[..., None]
            out = np.where(m3, lens, out)
            rimf = (cv2.GaussianBlur(rim, (0, 0), 0.6) / 255.0)[..., None]
            out = (out * (1 - 0.38 * rimf)).astype(np.uint8)
            hlf = (cv2.GaussianBlur(hl, (0, 0), 0.8) / 255.0)[..., None]
            out = np.clip(out + 70 * hlf, 0, 255).astype(np.uint8)
        return out


def draw_wipers(img, theta):
    piv = [(0.30 * W, 1.06 * H, 0.95 * H), (0.74 * W, 1.06 * H, 0.90 * H)]
    for px, py, L in piv:
        ex, ey = px + L * math.cos(theta), py - L * math.sin(theta)
        cv2.line(img, (int(px), int(py)), (int(ex), int(ey)), (8, 8, 9), 9, cv2.LINE_AA)
        mx, my = px + L * 0.12 * math.cos(theta), py - L * 0.12 * math.sin(theta)
        cv2.line(img, (int(mx), int(my)), (int(ex), int(ey)), (16, 17, 19), 6, cv2.LINE_AA)
    return img


_dist_maps = {}


def barrel(img, k=0.10):
    if k not in _dist_maps:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        nx = (xx - W / 2) / (W / 2); ny = (yy - H / 2) / (H / 2)
        r2 = nx * nx + ny * ny
        f = 1.0 - k * r2
        _dist_maps[k] = (((nx * f) * (W / 2) + W / 2).astype(np.float32), ((ny * f) * (H / 2) + H / 2).astype(np.float32))
    mx, my = _dist_maps[k]
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


_vig = None


def dash_post(img, t, bloom=0.5, flick=1.0, grain=7.0, seed=0, dash=True, exp=1.0):
    global _vig
    f = img
    # bloom (yari cozunurluk)
    sm = cv2.resize(f, (W // 2, H // 2)).astype(np.float32) / 255.0
    lum = sm.max(axis=2)
    bright = np.clip((sm - 0.55) / 0.45, 0, 1) * (lum > 0.55)[..., None]
    b = cv2.GaussianBlur(bright, (0, 0), 7) * 0.9 + cv2.GaussianBlur(bright, (0, 0), 22) * 1.1
    b = cv2.resize(b, (W, H))
    ff = f.astype(np.float32) / 255.0 + b * bloom
    ff *= exp * flick
    # kontrast / hafif soluk (dashcam)
    ff = (ff - 0.5) * 1.08 + 0.5 + 0.015
    if _vig is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        _vig = (1.0 - 0.38 * np.clip(r - 0.5, 0, 1) ** 1.4)[..., None]
    ff *= _vig
    rs = np.random.RandomState(seed)
    nz = rs.randn(H // 2, W // 2, 1).astype(np.float32) * (grain / 255.0)
    nz = cv2.resize(nz, (W, H))[..., None] if nz.ndim == 3 else nz
    ff = ff + nz.reshape(H, W, 1)
    return np.clip(ff * 255, 0, 255).astype(np.uint8)


def glitch(img, amt, seed):
    """amt 0..1: satir kaymasi, RGB ayrimi, blok bozulmasi."""
    rs = np.random.RandomState(seed)
    out = img.copy()
    nb = int(6 + 40 * amt)
    for _ in range(nb):
        y0 = rs.randint(0, H - 4); h = rs.randint(3, int(10 + 90 * amt)); dx = int(rs.randn() * (20 + 220 * amt))
        out[y0:y0 + h] = np.roll(out[y0:y0 + h], dx, axis=1)
    sh = int(4 + 30 * amt)
    out[..., 0] = np.roll(out[..., 0], sh, axis=1); out[..., 2] = np.roll(out[..., 2], -sh, axis=1)
    for _ in range(int(3 + 14 * amt)):
        bw = rs.randint(40, 220); bh = rs.randint(10, 70); x0 = rs.randint(0, W - bw); y0 = rs.randint(0, H - bh)
        blk = out[y0:y0 + bh, x0:x0 + bw]
        if rs.rand() < 0.6:
            out[y0:y0 + bh, x0:x0 + bw] = cv2.resize(cv2.resize(blk, (6, 4)), (bw, bh), interpolation=cv2.INTER_NEAREST)
        else:
            tint = np.array([rs.randint(0, 2) * 90, rs.randint(0, 2) * 90, rs.randint(0, 2) * 90], np.int16)
            out[y0:y0 + bh, x0:x0 + bw] = np.clip(blk.astype(np.int16) // 2 + tint, 0, 255).astype(np.uint8)
    nz = (rs.rand(H, W, 1) * 255 * amt * 0.5).astype(np.uint8)
    out = np.clip(out.astype(np.int16) + nz, 0, 255).astype(np.uint8)
    return out


def nosignal(i, seed=1, show_text=True):
    rs = np.random.RandomState(seed + i // 2)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (14, 14, 18)
    # hafif sinyal gurultusu
    nz = (rs.rand(H // 3, W // 3) * 40).astype(np.uint8)
    nz = cv2.resize(nz, (W, H), interpolation=cv2.INTER_NEAREST)
    img = np.clip(img + nz[..., None], 0, 255)
    img = img.astype(np.uint8)
    # kayan bant
    y = int((i * 5) % (H + 80)) - 40
    img[max(0, y):max(0, y + 36)] = np.clip(img[max(0, y):max(0, y + 36)].astype(np.int16) + 18, 0, 255).astype(np.uint8)
    if show_text:
        txt = "NO SIGNAL"
        # Turkce I noktali: DUPLEX Ä°'yi desteklemez; metni PIL ile ciz
        from PIL import Image, ImageDraw, ImageFont
        pim = Image.fromarray(img)
        d = ImageDraw.Draw(pim)
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 84)
        t = "NO SİGNAL"
        tw = d.textlength(t, font=f)
        d.text(((W - tw) / 2, H / 2 - 60), t, font=f, fill=(235, 235, 235))
        f2 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 26)
        img = np.array(pim)
    return img
