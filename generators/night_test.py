import sys, math, numpy as np
sys.path.insert(0, '.')
from PIL import Image
from engine_night import Engine, T, S, Ry
import world16 as w16
from world16 import World, BLK

def render(eng, W, s, x=5.3, y=1.3, yaw=0.0, pitch=-0.02, t=0.0, fov=62, hl=0.0, flash=0.0, fogk=1/180., expo=1.0):
    eng.U.update(tm=t, flash=flash, hlOn=hl, fogk=fogk, expo=expo)
    fwd = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)])
    eye = np.array([x, y, -s]); tgt = eye + fwd * 50
    eng.U["hlPos"] = tuple(eye + fwd * 1.0 + np.array([0, -0.5, 0])); eng.U["hlDir"] = tuple(fwd + np.array([0, -0.04, 0]))
    # isiklar
    b0 = int((s - 40) // BLK); lamps = []
    for b in range(b0, b0 + 6):
        W.block(b)
        for l in W.lamps[b]:
            if len(l) == 3: lamps.append(l)
    lamps = [l for l in lamps if s - 12 < l[2] < s + 150]
    lamps.sort(key=lambda l: l[2] - s)
    lamps = lamps[:8]
    eng.set_lights([(l[0], l[1] - 0.3, -l[2], 36.0) for l in lamps], [(2.4, 1.7, 0.95)] * len(lamps))
    def scene(refl):
        eng.draw_mesh("dome", T(eye[0], eye[1], eye[2]), mat=10, cull=False, ccw=True, fm=1.0, fk=0.0)
        if not refl:
            eng.draw("box", T(0, -0.1, -s) @ S(14.4, 0.2, 1400), "#34363a", mat=9, p1=1.0, spec=0.0)
            eng.draw("box", T(0, -0.35, -s) @ S(1500, 0.2, 1500), "#1c1e1a", mat=14)
        for b in range(b0 - 1, b0 + 7):
            W.t = t
            W.draw_objs(W.block(b), 0, 0)
    eng.begin_reflect(eye, tgt, fov); scene(True)
    eng.begin(eye, tgt, fov); scene(False)
    return eng.end()

if __name__ == "__main__":
    eng = Engine(1280, 720, samples=2)
    W = World(eng)
    s = float(sys.argv[1]); out = sys.argv[2]
    kw = {}
    for a in sys.argv[3:]:
        k, v = a.split("="); kw[k] = float(v)
    import time; t0 = time.time()
    img = render(eng, W, s, **kw)
    print("sec", time.time() - t0)
    Image.fromarray(img).save(out)
