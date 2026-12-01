"""Erkek karakter (CC0 'Male Base Mesh', iskeletli) + yuz/bere donanimi. Kodla Gorelim serisinin ana karakteri.
Model GitHub'dan indirilir (BoQsc/Godot-Male-Base-Mesh release, CC0): bkz. fetch_man()."""
import math, subprocess, zipfile, numpy as np
from pathlib import Path
from engine3d import T, S, Rx, Ry, Rz
from rigchar import RigChar, axis_angle

URL = "https://github.com/BoQsc/Godot-Male-Base-Mesh/releases/latest/download/male_base_mesh.zip"
F = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)   # model +x ileri -> karakter +z ileri (sol = +x)

def fetch_man(dst="/tmp/rig/MaleBase.glb"):
    p = Path(dst)
    if p.exists(): return str(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    z = p.parent / "mbm.zip"
    subprocess.run(["curl", "-sL", "-o", str(z), URL], check=True)
    with zipfile.ZipFile(z) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".glb"))
        p.write_bytes(zf.read(name))
    return str(p)

SKIN, SWEATER, PANTS, SHOE = "#ffcf9e", "#d62839", "#3d5a80", "#1f2433"
def _hex(c, a=1.0):
    c = c.lstrip("#"); return [int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)] + [a]

class Man:
    def __init__(self, eng, key="man", path=None, height=1.78, sweater=SWEATER, pants=PANTS):
        self.eng = eng; self.key = key
        self.rc = RigChar(path or fetch_man(), height=height, fix=F)
        rc = self.rc
        # renk: dinlenme pozundaki konuma gore yapay doku (keskin, ucgen boyundan bagimsiz sinirlar)
        nf = 1.78 / height
        yy = (rc.v0[:, 1] - rc.foot_y) * rc.k * nf; zz = np.abs(rc.v0[:, 2]) * rc.k * nf
        rc.uv = np.stack([zz / 0.6, yy / 1.8], axis=1).astype("f4")
        H = 512
        px = np.arange(H)[None, :] / (H - 1) * 0.6          # |z| (m)
        py = (1.0 - np.arange(H)[:, None] / (H - 1)) * 1.8   # y (m)
        img = np.zeros((H, H, 3), np.uint8)
        def paint(mask, c):
            col = np.array([int(c.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)], np.uint8)
            img[np.broadcast_to(mask, (H, H))] = col
        paint(np.ones((H, H), bool) & (py > -1), sweater)
        paint(py < 0.86, pants)
        paint(py < 0.085, SHOE)
        paint((px > 0.43) & (py > 0.86), SKIN)
        paint(py > 1.485, SKIN)
        from PIL import Image as _I
        rc.tex = _I.fromarray(img).convert("RGBA")
        rc.col = np.array([1, 1, 1, 1.0])
        self.rc.reset(); self.rc.update()
        eng.add_mesh(key, [rc.part()], np.eye(4))
        self.scale = height / 1.75
        self.head0 = self.rc.wpos("spine.005")

    # ---- pozlar ----
    def stand(self):
        self.rc.reset(); self.rc.update()

    def arms_down(self):
        """A-pozdan kollari govdeye yaklastir (kol dogal sarksin)."""
        rc = self.rc
        for sg, sd in (("L", 1), ("R", -1)):
            rc.ik2("upper_arm." + sg, "forearm." + sg, "hand." + sg,
                   rc.to_model(rc.wpos("upper_arm." + sg) + np.array([sd * 0.04, -0.58, 0.04])), pole=(0, 0, -1))

    def sit(self, seat_y, hip_z=0.0, knee_open=0.10):
        rc = self.rc; self.stand()
        h0 = rc.wpos("pelvis.L"); 
        rc.move_char("spine", np.array([0.0, seat_y - h0[1], hip_z - h0[2]]))
        for sg, sd in (("L", 1), ("R", -1)):
            rc.rot_char("thigh." + sg, axis_angle([1, 0, 0], -math.pi / 2 + 0.04))
            rc.rot_char("thigh." + sg, axis_angle([0, 1, 0], sd * knee_open))
            rc.rot_char("shin." + sg, axis_angle([1, 0, 0], math.pi / 2 - 0.08))
            rc.rot_char("foot." + sg, axis_angle([1, 0, 0], -0.2))
        rc.rot_char("spine.001", axis_angle([1, 0, 0], 0.06))

    def reach(self, side, target, pole=None):
        rc = self.rc; sg = side
        sd = 1 if sg == "L" else -1
        rc.ik2("upper_arm." + sg, "forearm." + sg, "hand." + sg, rc.to_model(target), pole=pole or (sd * 0.6, -1.0, -0.2))


    def walk(self, ph, amp=0.5, bounce=0.035):
        """Yuruyus dongusu (ph: radyan faz). Kol-bacak dunya uzayinda."""
        rc = self.rc; self.stand()
        rc.move_char("spine", np.array([0.0, -bounce * abs(math.cos(ph)), 0.0]))
        for sg, off in (("L", 0.0), ("R", math.pi)):
            p = ph + off
            th = -amp * math.sin(p)
            sh = 0.12 + 0.95 * max(0.0, math.cos(p))
            rc.rot_char("thigh." + sg, axis_angle([1, 0, 0], th))
            rc.rot_char("shin." + sg, axis_angle([1, 0, 0], sh))
            rc.rot_char("foot." + sg, axis_angle([1, 0, 0], -(th + sh) * 0.85))
        for sg, sd, off in (("L", 1, math.pi), ("R", -1, 0.0)):
            p = ph + off
            base = rc.wpos("upper_arm." + sg)
            self.reach(sg, base + np.array([sd * 0.05, -0.56, 0.30 * math.sin(p)]), pole=(sd * 0.6, -1.0, -0.4))

    def pose_arms(self, left=None, right=None):
        """Kol hedefleri (karakter uzayi, ust kol eklemine gore ofset) ile: ornek left=(0.3,-0.2,0.5)."""
        rc = self.rc
        for sg, tgt in (("L", left), ("R", right)):
            if tgt is None: continue
            base = rc.wpos("upper_arm." + sg)
            self.reach(sg, base + np.asarray(tgt, float))

    def look(self, yaw=0.0, pitch=0.0):
        self.rc.rot_char("spine.004", axis_angle([0, 1, 0], yaw * 0.5) @ axis_angle([1, 0, 0], pitch * 0.5))
        self.rc.rot_char("spine.005", axis_angle([0, 1, 0], yaw * 0.5) @ axis_angle([1, 0, 0], pitch * 0.5))

    def anim_clip(self, name, t):
        self.rc.pose_anim(name, t)

    # ---- cizim ----
    def push(self):
        v, n, uv = self.rc.skin()
        self.eng.update_mesh(self.key, 0, v, n, uv)

    def face(self, expr=0.0, eyes=1.0, look=(0, 0)):
        """Yuz ve bere donanimi: (sekil, matris-karakter-uzayi, renk, emissive) listesi."""
        rc = self.rc
        pos, R = rc.head_frame("spine.005")
        sc = self.scale
        def at(off):
            return pos + R @ (np.asarray(off, float) * sc)
        def M(off, sx, sy, sz, extra=None):
            m = np.eye(4); m[:3, :3] = R; m[:3, 3] = at(off)
            if extra is not None: m = m @ extra
            return m @ S(sx * sc, sy * sc, sz * sc)
        items = []
        # gozler (beyaz + bebek), kasi, agiz, burun, bere
        ey = 0.11 * eyes + 0.01
        for sd in (1, -1):
            items.append(("sphere", M((sd * 0.037, 0.115, 0.075), 0.034, 0.040 * max(eyes, 0.25), 0.026), "#ffffff", 0.0))
            items.append(("sphere", M((sd * 0.037 + look[0] * 0.008, 0.115 + look[1] * 0.008, 0.094), 0.017, 0.020 * max(eyes, 0.25), 0.012), "#15151c", 0.0))
            items.append(("box", M((sd * 0.037, 0.158 - 0.012 * expr * 0 + 0.012 * (1 - eyes), 0.088), 0.045, 0.010, 0.012, Rz(-sd * (0.25 - 0.5 * (expr - 0.0)) * 0.6 if expr < 0 else -sd * 0.0)), "#2b2118", 0.0))
        items.append(("sphere", M((0, 0.082, 0.098), 0.020, 0.022, 0.024), SKIN, 0.0))
        w = 0.04 + 0.025 * abs(expr); hgt = 0.006 + 0.032 * max(0.0, expr)
        items.append(("rbox", M((0, 0.030 - 0.01 * max(0, expr), 0.088), w, hgt, 0.014), "#5a1020" if expr > 0.15 else "#8a3b3b", 0.0))
        # bere (karakterin kimligi)
        items.append(("sphere", M((0.0, 0.185, -0.012), 0.27, 0.10, 0.27), "#2b2118", 0.0))
        items.append(("sphere", M((0.0, 0.235, -0.012), 0.025, 0.035, 0.025), "#2b2118", 0.0))
        return items

    def draw(self, M, expr=0.0, eyes=1.0, look=(0, 0), cast=True):
        e = self.eng
        e.draw_mesh(self.key, M, spec=0.08, cast=cast)
        for shape, m, col, em in self.face(expr, eyes, look):
            e.draw(shape, M @ m, col, em, cast=False)
