import sys, math, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image
from engine3d import Engine, T, S, Rx, Ry, Rz, post
from rigchar import RigChar, axis_angle

rc = RigChar("/tmp/rig/Michelle.glb", height=1.75)
eng = Engine(1080, 1920)
eng.add_mesh("mich", [rc.part()], np.eye(4))
JN = lambda s: "mixamorig:" + s

def pose_sit(rc, hand_target=None):
    rc.reset(); rc.update()
    k = rc.k
    seat = 0.58
    hips0 = rc.wpos(JN("Hips"))[1]
    hp = rc.pos(JN("Hips")); hp[1] += (seat - hips0) / k; hp[2] -= 0.05 / k
    rc.set_world_pos(JN("Hips"), hp)
    for side in ("Left", "Right"):
        rc.rotate_world(JN(side + "UpLeg"), axis_angle([1, 0, 0], -math.pi / 2 + 0.05))
        rc.rotate_world(JN(side + "Leg"), axis_angle([1, 0, 0], math.pi / 2 - 0.1))
        rc.rotate_world(JN(side + "Foot"), axis_angle([1, 0, 0], -0.1))
    rc.rotate_world(JN("Spine"), axis_angle([1, 0, 0], 0.08))
    for side, sg in (("Left", 1), ("Right", -1)):
        tgt = rc.to_model(np.array([sg * 0.28, 0.80, 0.30]))
        if side == "Right" and hand_target is not None: tgt = rc.to_model(hand_target)
        rc.ik2(JN(side + "Arm"), JN(side + "ForeArm"), JN(side + "Hand"), tgt, pole=(sg * 0.5, -1, -0.3))

def push(rc, key):
    v, n, uv = rc.skin(); eng.update_mesh(key, 0, v, n, uv)

def world(M):
    eng.draw("rbox", T(0, -0.15, 0) @ S(14, 0.3, 14), "#b98a5e", mat=1, spec=0.2)
    eng.draw("rbox", T(0, 0.225, -0.15) @ S(2.2, 0.45, 1.0), "#4a6fa5", spec=0.15)   # koltuk oturagi
    eng.draw("rbox", T(0, 0.9, -0.75) @ S(2.2, 1.2, 0.3), "#4a6fa5", spec=0.15)
    eng.draw_mesh("mich", M, spec=0.1)

def shot(name, M, eye, tgt, fov=50):
    eng.shadow_begin((0, 1.0, 0), 5.0); world(M)
    eng.begin(eye, tgt, fov, "#202540"); world(M)
    Image.fromarray(post(eng.end())).save(name)

# 1) oturan, sag el ileri uzanmis
pose_sit(rc, hand_target=np.array([-0.25, 1.15, 0.75])); push(rc, "mich")
M = T(0, 0.0, 0.05)
shot("/tmp/rig/r1.png", M, (1.3, 1.3, 2.4), (0, 0.9, 0.1), 45)
shot("/tmp/rig/r2.png", M, (0.0, 1.35, 1.7), (0, 1.05, 0.1), 40)
# 2) samba
rc.pose_anim("SambaDance", 0.6); push(rc, "mich")
shot("/tmp/rig/r3.png", T(0, 0, 0.8), (2.4, 1.6, 4.0), (0, 0.9, 0.8))
rc.pose_anim("SambaDance", 1.4); push(rc, "mich")
shot("/tmp/rig/r4.png", T(0, 0, 0.8) @ Ry(0.6), (-2.4, 1.2, 3.5), (0, 0.9, 0.8))
print("ok")
