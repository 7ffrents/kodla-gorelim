import sys, math, numpy as np
sys.path.insert(0, '/home/claude/kodla-gorelim/generators')
from PIL import Image
from engine3d import Engine, T, S, Rx, Ry, Rz, post
from man3d import Man
eng = Engine(1080, 1920)
man = Man(eng)
def scene(M):
    eng.draw("rbox", T(0, -0.15, 0) @ S(14, 0.3, 14), "#b98a5e", mat=1, spec=0.2)
    eng.draw("rbox", T(0, 0.225, -0.15) @ S(2.2, 0.45, 1.0), "#4a6fa5", spec=0.15)
    eng.draw("rbox", T(0, 0.9, -0.75) @ S(2.2, 1.2, 0.3), "#4a6fa5", spec=0.15)
    man.draw(M, expr=SH[0], eyes=SH[1])
def shot(name, M, eye, tgt, fov=45):
    eng.shadow_begin((0, 1.0, 0), 5.0); scene(M)
    eng.begin(eye, tgt, fov, "#202540"); scene(M)
    Image.fromarray(post(eng.end())).save(name)
SH = (0.6, 1.0)
man.sit(0.50, hip_z=-0.05); man.reach("R", np.array([-0.25, 1.15, 0.75])); man.reach("L", np.array([0.25, 0.80, 0.30])); man.push()
shot("/tmp/rig/m1.png", T(0, 0, 0.05), (1.4, 1.35, 2.4), (0, 0.95, 0.1))
shot("/tmp/rig/m2.png", T(0, 0, 0.05), (0.2, 1.5, 1.6), (0, 1.35, 0.1), 38)
SH = (0.0, 1.0)
man.stand(); man.arms_down(); man.push()
shot("/tmp/rig/m3.png", T(0, 0, 1.0) @ Ry(0.5), (1.8, 1.4, 4.2), (0, 0.9, 1.0), 42)
print("ok")
