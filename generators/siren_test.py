import sys, math, numpy as np
sys.path.insert(0, '/home/claude/kodla-gorelim/generators')
from PIL import Image
from engine3d import Engine, T, S, Rx, Ry, Rz, post
from siren3d import Siren
from man3d import Man
import os
W, H = (1280, 720) if os.environ.get("LAND") else (540, 960)
eng = Engine(W, H, samples=4, shadow_res=2048)
siren = Siren(eng)
man = Man(eng)
man.stand(); man.arms_down(); man.look(0.3, -0.1); man.push()
POLE = 3.4
WITH_MAN = False
def scene(head=0.0):
    eng.draw("cyl", T(0, -0.15, 0) @ S(90, 0.3, 90), "#6f9a4a", mat=7, spec=0.05)
    eng.draw("cyl", T(0, 0.15, 0) @ S(1.6, 0.3, 1.6), "#9a9a96", spec=0.1)          # beton taban
    eng.draw("cyl", T(0, 0.3 + (POLE - 0.3) / 2, 0) @ S(0.34, POLE - 0.3, 0.34), "#8e867c", spec=0.1)   # direk
    eng.draw("cyl", T(0, 0.42, 0) @ S(0.52, 0.24, 0.52), "#7d7a74", spec=0.1)
    eng.draw("cyl", T(0, POLE - 0.02, 0) @ S(0.62, 0.06, 0.62), "#3a3f44", spec=0.2)
    siren.draw(T(0, POLE, 0), head=head)
    if WITH_MAN: man.draw(T(-1.6, 0, 1.2) @ Ry(0.9), expr=0.6, eyes=1.0)
def shot(name, eye, tgt, fov=45, head=0.0, center=(0, POLE, 0), ext=6.0):
    eng.shadow_begin(center, ext); scene(head)
    eng.begin(eye, tgt, fov, "#9cc3e6"); scene(head)
    Image.fromarray(post(eng.end())).save(name)
OUT = "/tmp/siren/L_" if os.environ.get("LAND") else "/tmp/siren/"
if __name__ == "__main__":
    os.makedirs("/tmp/siren", exist_ok=True)
    c = POLE + 1.45
    shot(OUT + "a_onuc.png", (4.6, c + 0.9, 6.4), (0.0, c - 0.25, 0.7), 40, ext=7.0)
    shot(OUT + "b_yan.png", (8.0, c + 0.2, 0.9), (0, c - 0.15, 0.55), 34, ext=7.0)
    shot(OUT + "c_arka.png", (-4.0, c + 1.3, -5.6), (0, c - 0.3, 0.5), 40, ext=7.0)
    shot(OUT + "d_agiz.png", (1.2, c + 0.3, 6.8), (0, c + 0.05, 1.4), 38, ext=7.0)
    WITH_MAN = True
    shot(OUT + "f_adam.png", (5.5, 2.3, 7.0), (-0.3, 2.2, 0.3), 50, ext=8.0, center=(0, 2, 0))
    shot(OUT + "g_adam_yakin.png", (-0.6, 1.6, 4.6), (-1.5, 1.2, 1.3), 38, ext=6.0, center=(-1, 1.5, 1))
    print("ok")
