"""16 km'lik dunya (gece, yagmur): s=0..8000 sehir merkezi, s=8000..16000 duz asfalt yol + tarlalar, son 6 km hortum.
Koordinat: ileri = -z (s = -z), x saga. Her sey blok (120 m) bazli, tohumlu rastgele; kareden kareye ayni."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from engine3d import T, S, Rx, Ry, Rz
from siren3d import lathe

BLK = 120.0
SM = 7000.0            # market onu (s)
CITY_END = 8000.0
TORN_START = 10000.0
TORN_S = 14400.0       # hortumun baslangic s konumu

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def P(x, y, s):
    return (x, y, -s)


def box(x, y, s, sx, sy, sz, col, **kw):
    return ("box", T(x, y, -s) @ S(sx, sy, sz), col, kw)


def cyl(x, y, s, d, h, col, **kw):
    return ("cyl", T(x, y, -s) @ S(d, h, d), col, kw)


def sph(x, y, s, sx, sy, sz, col, **kw):
    return ("sphere", T(x, y, -s) @ S(sx, sy, sz), col, kw)


def sign_part(text, w_px=512, h_px=128, fg="#ffffff", bg="#b01020"):
    im = Image.new("RGB", (w_px, h_px), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([4, 4, w_px - 5, h_px - 5], outline=fg, width=5)
    f = ImageFont.truetype(FONT, 78)
    tw = d.textlength(text, font=f)
    while tw > w_px - 40:
        f = ImageFont.truetype(FONT, f.size - 4); tw = d.textlength(text, font=f)
    d.text(((w_px - tw) / 2, h_px / 2 - f.size * 0.62), text, font=f, fill=fg)
    v = np.array([[-.5, -.5, 0], [.5, -.5, 0], [.5, .5, 0], [-.5, -.5, 0], [.5, .5, 0], [-.5, .5, 0]], "f4")
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]], "f4")
    n = np.tile(np.array([0, 0, 1], "f4"), (6, 1))
    return dict(v=v, n=n, uv=uv, tex=im, col=np.array([1, 1, 1, 1.0]))


SIGNS = [("MARKET", "#ffffff", "#c8102e"), ("BAKKAL", "#ffe9a8", "#1d4e89"), ("ECZANE", "#ffffff", "#0a8f3c"),
         ("SÜPERMARKET", "#ffffff", "#e8590c"), ("FIRIN", "#2b1a05", "#f2b134"), ("KAFE", "#ffffff", "#5b2a86"),
         ("GIDA", "#ffffff", "#0b7285"), ("OTO", "#ffffff", "#343a40")]

FACADE = ["#9a8f7e", "#9a7a68", "#8b9096", "#aa9878", "#7d8a8f", "#957a74", "#8c9a86", "#6f7684", "#b3a58b", "#83604e"]
CARCOL = ["#8d1c1c", "#1d3f6e", "#c9c9c9", "#202225", "#5b5f66", "#7a5c1e", "#236b3a", "#d8d3c4"]


def centrality(s):
    return math.exp(-((s - 3500.0) / 2600.0) ** 2)


class World:
    def __init__(self, eng):
        self.eng = eng
        self.cache = {}
        self.lamps = {}          # blok -> [(x, y, s)]
        self.fields_seed = 7
        for i, (t, fg, bg) in enumerate(SIGNS):
            eng.add_mesh("sign%d" % i, [sign_part(t, fg=fg, bg=bg)])
        eng.add_mesh("signsm", [sign_part("SÜPER MARKET", 512, 128, "#ffffff", "#c8102e")])
        # hortum + bulut kati
        prof = [(0, 0), (105, 0), (112, 40), (125, 150), (160, 320), (215, 560), (310, 880), (520, 1230), (860, 1560), (1350, 1820),
                (2000, 1950), (0, 1950)]
        eng.add_mesh("funnel", [lathe(prof, "#5a6068", seg=96, sharp=70)])
        prof2 = [(0, 0), (420, 0), (440, 90), (380, 200), (0, 230)]
        eng.add_mesh("skirt", [lathe(prof2, "#555046", seg=72, sharp=70)])
        prof3 = [(0, 1850), (3200, 1880), (3600, 2020), (3000, 2140), (0, 2180)]
        eng.add_mesh("wallcloud", [lathe(prof3, "#2a2d33", seg=72, sharp=70)])
        eng.add_mesh("sky", [lathe([(0, -1), (9000, -1), (9000, 4000), (0, 4000)], "#000000", seg=24, sharp=40)])
        # gokyuzu: kubbe
        prof4 = []
        for k in range(0, 31):
            a = math.pi / 2 * k / 30
            prof4.append((math.cos(a) * 8000, math.sin(a) * 8000 - 600))
        prof4[-1] = (0, prof4[-1][1])
        eng.add_mesh("dome", [lathe([(0, -600)] + prof4, "#000000", seg=48, sharp=80)])

    # ---------------- bloklar ----------------
    def block(self, b):
        if b in self.cache: return self.cache[b]
        rng = np.random.RandomState(5000 + b)
        s0 = b * BLK
        objs = []; lamps = []; lights_tl = []
        city = s0 + 60 < CITY_END + 150
        suburb = s0 + 60 > CITY_END - 400
        if city:
            self._city_block(b, s0, rng, objs, lamps)
        else:
            self._field_block(b, s0, rng, objs)
        self.cache[b] = objs; self.lamps[b] = lamps
        if len(self.cache) > 60:
            for k in sorted(self.cache)[:-50]: self.cache.pop(k); self.lamps.pop(k, None)
        return objs

    def _city_block(self, b, s0, rng, objs, lamps):
        cen = centrality(s0 + 50)
        edge = s0 > CITY_END - 400
        # kaldirim
        for sd in (1, -1):
            objs.append(box(sd * 9.5, 0.08, s0 + 50, 4.6, 0.16, 100, "#464a50", mat=16))
        # yan sokak (kavsak)
        objs.append(box(0, -0.085, s0 + 110, 150, 0.23, 20, "#3b3d42", mat=9, p1=0.0))
        # yaya gecidi
        for k in range(-6, 7):
            objs.append(box(k * 1.05, 0.03, s0 + 97.2, 0.55, 0.02, 3.0, "#c9c9c4"))
        # sokak lambalari: her 40 m, iki yanda
        for sd in (1, -1):
            for k, ds in enumerate((12, 52, 92)):
                ss = s0 + ds + (0 if sd == 1 else 20 if ds != 92 else -12)
                hx = sd * 6.2
                lamps.append((hx, 8.2, ss))
                objs.append(cyl(sd * 8.6, 4.2, ss, 0.2, 8.4, "#2a2d31"))
                objs.append(box(sd * 7.4, 8.3, ss, 2.6, 0.12, 0.12, "#2a2d31"))
                objs.append(box(hx, 8.2, ss, 1.0, 0.14, 0.45, "#ffe2b0", emissive=1.0))
        # trafik isigi
        for sd in (1, -1):
            objs.append(cyl(sd * 8.4, 2.3, s0 + 99.0, 0.14, 4.6, "#24272b"))
            objs.append(box(sd * 8.4, 4.9, s0 + 99.0, 0.5, 1.5, 0.4, "#15171a"))
            col = rng.choice(["#ff2a1a", "#27ff5a"], p=[0.35, 0.65])
            objs.append(sph(sd * 8.4, 5.35 if col == "#ff2a1a" else 4.45, s0 + 98.78, 0.32, 0.32, 0.12, col, emissive=1.0))
            lamps.append((sd * 8.4, 5.0, s0 + 99.0, 'tl', col))
        # binalar
        for sd in (1, -1):
            s = s0 + 2.0
            while s < s0 + 98.0:
                if edge and rng.rand() < min(0.85, (s0 - CITY_END + 400) / 500.0):
                    s += rng.uniform(25, 60); continue
                w = min(rng.uniform(15, 36), s0 + 98.0 - s)
                if w < 10: break
                if sd == 1 and s + w > SM - 24 and s < SM + 30:
                    s = SM + 30; continue
                dpt = rng.uniform(16, 30)
                h = rng.uniform(9, 20) + cen * rng.uniform(0, 60) * (rng.rand() ** 1.5)
                if edge: h = min(h, rng.uniform(7, 14))
                col = FACADE[rng.randint(len(FACADE))]
                p1 = rng.rand()
                cx = sd * (11.9 + dpt / 2); cs = s + w / 2
                self._building(objs, rng, sd, cx, cs, dpt, w, h, col, p1)
                # tente
                if rng.rand() < 0.6:
                    ac = ["#7a1f1f", "#1f3f7a", "#1f6b3f", "#6b5a1f", "#4a1f6b"][rng.randint(5)]
                    objs.append(box(sd * (11.9 - 0.95), 3.55, cs, 2.0, 0.14, w * 0.8, ac))
                # tabela
                if rng.rand() < 0.55:
                    objs.append(("sign", rng.randint(len(SIGNS)), sd, cs + rng.uniform(-w * 0.25, w * 0.25), 5.9, 11.88 * sd, False))
                s += w + rng.uniform(0, 3)
        if s0 <= SM < s0 + BLK:
            self._market(objs, lamps)
        # kaldirimda duran kisiler
        for _ in range(rng.randint(0, 3)):
            sd = rng.choice([1, -1]); ss = s0 + rng.uniform(5, 95)
            objs.append(("ped", sd * rng.uniform(8.2, 10.8), ss, rng.randint(4)))


    def _building(self, objs, rng, sd, cx, cs, dpt, w, h, col, p1):
        """Detayli bina: ana kutle, geri cekilmeli ust katlar, korniş, parapet, balkon, pilastr, klima, cati ekipmani."""
        fx = sd * 11.9                      # sokak cephesi x
        gf = 4.6
        tiers = h > 30
        h1 = h * 0.62 if tiers else h
        objs.append(box(cx, h1 / 2, cs, dpt, h1, w, col, mat=12, p1=p1))
        top_cx, top_dpt, top_w, top_cs = cx, dpt, w, cs
        if tiers:
            top_dpt = dpt * 0.72; top_w = w * 0.74
            top_cx = fx + sd * (top_dpt / 2 + 1.2)
            top_cs = cs + rng.uniform(-1.0, 1.0)
            objs.append(box(top_cx, (h1 + h) / 2, top_cs, top_dpt, h - h1, top_w, col, mat=12, p1=(p1 + 0.37) % 1.0))
            # alt tepenin teras parapeti
            for (px, ps, sx, sz) in ((cx, cs + w / 2 - 0.2, dpt, 0.4), (cx, cs - w / 2 + 0.2, dpt, 0.4), (fx + sd * 0.2, cs, 0.4, w), (cx + sd * (dpt / 2 - 0.2), cs, 0.4, w)):
                objs.append(box(px, h1 + 0.5, ps, sx, 1.0, sz, "#2b2e33"))
        # korniş + parapet (cati)
        light = "#7b7a74"
        objs.append(box(top_cx, h + 0.22, top_cs, top_dpt + 0.7, 0.45, top_w + 0.7, light))
        for (px, ps, sx, sz) in ((top_cx, top_cs + top_w / 2, top_dpt + 0.4, 0.3), (top_cx, top_cs - top_w / 2, top_dpt + 0.4, 0.3),
                                 (top_cx - sd * top_dpt / 2, top_cs, 0.3, top_w), (top_cx + sd * top_dpt / 2, top_cs, 0.3, top_w)):
            objs.append(box(px, h + 0.85, ps, sx, 0.85, sz, "#3a3c40"))
        # zemin kat ustu cikinti (tente plagi)
        objs.append(box(fx - sd * 0.25, gf + 0.12, cs, 0.7, 0.28, w + 0.5, "#6e6c66", det=1))
        # sokak cephesi pilastrlari
        npil = max(2, int(w // 6.5))
        for k in range(npil + 1):
            ps = cs - w / 2 + 0.25 + k * (w - 0.5) / npil
            hh = min(h1, 60.0)
            objs.append(box(fx - sd * 0.17, gf + (hh - gf) / 2, ps, 0.38, hh - gf, 0.5, "#6a6962", det=1))
        # balkonlar (orta boy binalar)
        if h < 40 and p1 > 0.5:
            nfl = int((min(h, 24) - gf) // 3.5)
            for fl in range(1, nfl + 1, 1 if p1 > 0.75 else 2):
                by = gf + fl * 3.5 - 0.05
                objs.append(box(fx - sd * 0.65, by, cs, 1.3, 0.14, w * 0.86, "#5d5c58", det=1))
                objs.append(box(fx - sd * 1.25, by + 0.5, cs, 0.08, 0.9, w * 0.86, "#1d1f23", det=1))
                objs.append(box(fx - sd * 1.25, by + 0.97, cs, 0.12, 0.07, w * 0.86, "#8a8a86", det=1))
        # klima unitesi
        for _ in range(rng.randint(2, 7)):
            ay = gf + 1.0 + rng.randint(0, max(1, int((min(h, 28) - gf) // 3.4))) * 3.4 + rng.uniform(0, 0.4)
            ps = cs + rng.uniform(-w * 0.4, w * 0.4)
            objs.append(box(fx - sd * 0.38, ay, ps, 0.7, 0.5, 0.9, "#b9bbbd", det=1))
            objs.append(box(fx - sd * 0.74, ay, ps, 0.02, 0.35, 0.7, "#2a2c30", det=1))
        # cati ekipmani
        if rng.rand() < 0.8:
            objs.append(box(top_cx + rng.uniform(-2, 2), h + 1.6, top_cs + rng.uniform(-3, 3), rng.uniform(2.5, 4.5), 2.2, rng.uniform(2.5, 4.5), "#4a4d52", det=1))
        if rng.rand() < 0.7:
            tx = top_cx + rng.uniform(-top_dpt * 0.3, top_dpt * 0.3); ts = top_cs + rng.uniform(-top_w * 0.3, top_w * 0.3)
            objs.append(cyl(tx, h + 1.8, ts, 2.0, 2.6, "#3a3e44", det=1))
            for dxx, dzz in ((-0.7, -0.7), (0.7, 0.7)):
                objs.append(box(tx + dxx, h + 0.6, ts + dzz, 0.12, 1.2, 0.12, "#25282c", det=1))
        for k in range(rng.randint(1, 4)):
            ax = top_cx + rng.uniform(-top_dpt * 0.4, top_dpt * 0.4); asd = top_cs + rng.uniform(-top_w * 0.4, top_w * 0.4)
            objs.append(cyl(ax, h + 2.4, asd, 0.08, 3.6, "#2a2c30", det=1))
            objs.append(box(ax, h + 3.4, asd, 1.4, 0.05, 0.05, "#2a2c30", det=1))
        if h > 32:
            objs.append(cyl(top_cx, h + 7, top_cs, 0.35, 12, "#25282c", det=1))
            objs.append(sph(top_cx, h + 13.2, top_cs, 0.7, 0.7, 0.7, "#ff1a1a", emissive=1.0, kind='beacon'))

    def _market(self, objs, lamps):
        s0, s1 = SM - 22.0, SM + 28.0; w = s1 - s0; cs = (s0 + s1) / 2
        objs.append(box(11.9 + 11, 5.0, cs, 22, 10.0, w, "#3b4048", mat=12, p1=0.9))
        objs.append(box(11.86, 1.7, SM + 11, 0.2, 2.8, 9.0, "#ffe9c0", emissive=0.75))        # giris vitrini
        objs.append(box(11.86, 1.7, SM - 6, 0.2, 2.6, 14.0, "#ffe2b0", emissive=0.6))       # sol vitrin
        objs.append(box(11.86, 1.7, SM + 21, 0.2, 2.6, 8.0, "#ffe2b0", emissive=0.6))
        for k in range(-20, 28, 2):
            objs.append(box(11.8, 1.7, SM + k, 0.3, 3.0, 0.18, "#1b1d21"))
        objs.append(box(11.8, 3.2, cs, 0.3, 0.2, w, "#1b1d21"))
        objs.append(box(10.4, 3.5, cs, 3.4, 0.2, w, "#e8e8e8"))                               # saçak
        objs.append(box(8.7, 3.4, SM + 11, 0.12, 0.7, 9.0, "#c8102e", emissive=0.9))
        objs.append(("sign", "m", 1, SM + 3.0, 6.3, 11.9, True))
        for k in (-18, -8, 2, 12, 20):
            objs.append(box(8.75, 1.75, SM + k, 0.14, 3.5, 0.14, "#d8d8d8"))
        lamps.append((9.5, 3.2, SM + 8.0, 'market'))

    def _field_block(self, b, s0, rng, objs):
        # tarlalar
        for sd in (1, -1):
            for seg in range(2):
                col = ["#3d5a2e", "#4d5a2a", "#5a4a2a", "#38552f", "#4e6330"][rng.randint(5)]
                x0 = 9.4 + seg * 150.0
                objs.append(box(sd * (x0 + 75), -0.17, s0 + 60, 150, 0.1, 120, col, mat=13))
        for sd in (1, -1):
            objs.append(box(sd * 8.2, -0.05, s0 + 60, 2.0, 0.1, 120, "#2c2a26", mat=14))
        # delinatorler (her 40 m)
        for sd in (1, -1):
            for k in range(3):
                ss = s0 + 8 + k * 40
                objs.append(cyl(sd * 7.5, 0.55, ss, 0.12, 1.1, "#e8e8e8", mat=15))
                objs.append(cyl(sd * 7.5, 0.95, ss, 0.13, 0.18, "#e22b2b" if sd < 0 else "#e8c428", mat=15))
        # elektrik direkleri (sag) her 60 m + teller
        for k in range(2):
            ss = s0 + 10 + k * 60
            objs.append(cyl(13.5, 5.4, ss, 0.28, 10.8, "#3a2f26"))
            objs.append(box(13.5, 10.2, ss, 2.8, 0.14, 0.14, "#3a2f26"))
            for dx in (-1.1, 0, 1.1):
                objs.append(box(13.5 + dx, 9.9, ss + 30, 0.04, 0.04, 60.0, "#101214"))
        # bagimsiz agac sirasi veya ciftlik
        r = rng.rand()
        if r < 0.22:
            sd = rng.choice([1, -1]); hx = sd * rng.uniform(35, 120); ss = s0 + rng.uniform(20, 100)
            col = ["#7a6a5a", "#8a8378", "#6a5a52"][rng.randint(3)]
            objs.append(box(hx, 2.8, ss, 10, 5.6, 8, col, mat=17, p1=0.2))
            objs.append(("roof", hx, 5.6, ss, 10.6, 8.6))
            objs.append(box(hx - sd * 5.06, 2.0, ss, 0.1, 1.1, 1.5, "#ffc66b", emissive=1.0))
            objs.append(box(hx - sd * 5.06, 2.0, ss + 2.6, 0.1, 1.1, 1.5, "#ffc66b", emissive=0.9))
            objs.append(cyl(hx - sd * 13, 4.5, ss + 6, 4.2, 9.0, "#6b6f73"))
            objs.append(box(hx - sd * 14, 4.0, ss - 7, 12, 8, 14, "#5a2a22", mat=17, p1=0.1))
            lamps_pos = (hx - sd * 8.0, 4.2, ss - 3.0)
            objs.append(cyl(lamps_pos[0], 2.2, lamps_pos[2] * 0 + ss - 3.0, 0.14, 4.4, "#2a2a2a"))
            objs.append(sph(lamps_pos[0], 4.5, ss - 3.0, 0.5, 0.3, 0.5, "#ffe0a0", emissive=1.0))
        elif r < 0.5:
            sd = rng.choice([1, -1]); ss = s0 + rng.uniform(20, 100)
            for i in range(rng.randint(5, 10)):
                tx = sd * (28 + i * 11 + rng.uniform(-2, 2)); ts = ss + rng.uniform(-3, 3)
                th = rng.uniform(6, 10)
                objs.append(cyl(tx, th * 0.3, ts, 0.5, th * 0.6, "#2b231c"))
                objs.append(sph(tx, th * 0.75, ts, rng.uniform(4, 6), th * 0.55, rng.uniform(4, 6), "#18281a"))
        # levha (her 4. blok) sag yan
        if b % 4 == 0:
            objs.append(cyl(10.5, 1.9, s0 + 30, 0.12, 3.8, "#6b6b6b"))
            objs.append(box(10.5, 4.3, s0 + 30, 0.12, 1.4, 3.6, "#0b5a2a", mat=15))
            objs.append(box(10.5, 4.3, s0 + 30, 0.13, 1.1, 3.2, "#0f7a38", mat=15))

    # ---------------- arac / insan ----------------
    @staticmethod
    def car_items(M, body, head=False, tail=True, brake=False, wheel_spin=0.0):
        """arabanin parcalari (shape, matris, renk, kw). Araba +(-z) yonune bakar (on = -z)."""
        it = []
        it.append(("rbox", M @ T(0, 0.62, 0) @ S(1.85, 0.75, 4.5), body, dict(spec=0.35)))
        it.append(("rbox", M @ T(0, 1.18, 0.1) @ S(1.6, 0.6, 2.3), "#10141a", dict(spec=0.5)))
        it.append(("rbox", M @ T(0, 1.2, 0.1) @ S(1.62, 0.5, 2.1), body, dict(spec=0.3)))
        for sx in (-0.88, 0.88):
            for sz in (-1.35, 1.4):
                it.append(("cyl", M @ T(sx, 0.34, sz) @ Rz(math.pi / 2) @ S(0.68, 0.26, 0.68), "#0c0c0e", {}))
        if head:
            for sx in (-0.65, 0.65):
                it.append(("box", M @ T(sx, 0.72, -2.26) @ S(0.42, 0.18, 0.08), "#fff6d8", dict(emissive=1.0, kind='head')))
        if tail:
            tc = "#ff1010" if brake else "#9a0a0a"
            for sx in (-0.7, 0.7):
                it.append(("box", M @ T(sx, 0.78, 2.27) @ S(0.45, 0.14, 0.08), tc, dict(emissive=1.0 if brake else 0.8, kind='tail')))
        return it

    @staticmethod
    def ped_items(M, col="#2a4a7a", umb="#222831", t=0.0, run=0.0):
        it = []
        it.append(("cyl", M @ T(0, 0.9, 0) @ S(0.42, 1.0, 0.3), col, {}))
        it.append(("sphere", M @ T(0, 1.65, 0) @ S(0.24, 0.26, 0.24), "#d9b08c", {}))
        for sx in (-0.1, 0.1):
            it.append(("cyl", M @ T(sx, 0.38, 0.1 * math.sin(t * 6 + sx * 20) * run) @ S(0.15, 0.75, 0.15), "#1a1c22", {}))
        it.append(("sphere", M @ T(0, 2.2, 0) @ S(1.0, 0.28, 1.0), umb, {}))
        it.append(("cyl", M @ T(0, 1.9, 0) @ S(0.03, 0.7, 0.03), "#111111", {}))
        return it

    # ---------------- cizim ----------------
    def draw_objs(self, objs, s_lo, s_hi):
        e = self.eng
        for o in objs:
            k = o[0]
            if k == "sign":
                _, idx, sd, ss, yy, xx, big = o
                if big:
                    M = T(xx, yy, -ss) @ Ry(-sd * math.pi / 2) @ S(22.0, 4.4, 1.0)
                    e.draw_mesh("signsm", M, emissive=0.9, spec=0.0)
                else:
                    M = T(xx, yy, -ss) @ Ry(-sd * math.pi / 2) @ S(9.0, 2.2, 1.0)
                    e.draw_mesh("sign%d" % idx, M, emissive=0.85, spec=0.0)
            elif k == "ped":
                _, x, ss, v = o
                PL = getattr(self, "people", None)
                if PL is not None:
                    if abs(ss - getattr(self, "cam_s", ss)) > 90: continue
                    M = T(x, 0, -ss) @ Ry(v * 1.57 + 0.4)
                    PL.draw(v % 4, M, self.t + v * 0.37, anim="idle", rate=1.0)
                    um = ["#222831", "#7a1f1f", "#1f3f7a", "#1f6b3f"][v]
                    e.draw("sphere", M @ T(0, 2.25, 0) @ S(1.0, 0.28, 1.0), um)
                    e.draw("cyl", M @ T(0, 1.95, 0) @ S(0.03, 0.7, 0.03), "#111111")
                    continue
                for q in self.ped_items(T(x, 0, -ss) @ Ry(v * 1.57), ["#2a4a7a", "#7a2a2a", "#3a6a3a", "#6a6a2a"][v], ["#222831", "#7a1f1f", "#1f3f7a", "#1f6b3f"][v], self.t):
                    e.draw(q[0], q[1], q[2], **q[3])
            elif k == "roof":
                _, hx, hy, ss, w, l = o
                a = w * 0.5 * 1.0
                e.draw("box", T(hx, hy + a * 0.5, -ss) @ Rz(math.pi / 4) @ S(a * 0.9, a * 0.9, l), "#3a2a26")
            else:
                shape, M, col, kw = o
                if "det" in kw:
                    if e.reflecting or abs(-M[2, 3] - getattr(self, "cam_s", -M[2, 3])) > 85: continue
                    kw = {k2: v2 for k2, v2 in kw.items() if k2 != "det"}
                if e.reflecting and kw.get("mat") in (9, 13, 14, 16): continue
                kw = dict(kw); kw.pop("kind", None)
                e.draw(shape, M, col, **kw)
