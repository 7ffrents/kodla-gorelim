"""Hazir (indirilen) glTF araba ve insan modelleri -> engine_night.
Modeller depoda YOK, calisma aninda GitHub'dan indirilir (fetch_models):
  three.js ornekleri: ferrari.glb (Ferrari 458, mrdoob/three.js; kaynak: Ferrari 458 Italia modeli), Soldier.glb, Xbot.glb, Michelle.glb (Mixamo)
  Khronos glTF-Sample-Assets: CarConcept (Eric Chadwick / Wayfair? CC-BY), CesiumMilkTruck, CesiumMan (Cesium, CC-BY)
Logo/plaka kaldirilir (License Plate, emblem vb. atilir)."""
import os, math, subprocess
import numpy as np, trimesh
from PIL import Image
from engine3d import T, S, Ry
import glbload
from rigchar import RigChar

MD = "/tmp/models"
URLS = {
    "ferrari": "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/ferrari.glb",
    "Soldier": "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Soldier.glb",
    "Xbot": "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Xbot.glb",
    "Michelle": "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Michelle.glb",
    "CarConcept": "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/CarConcept/glTF-Binary/CarConcept.glb",
    "CesiumMilkTruck": "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/CesiumMilkTruck/glTF-Binary/CesiumMilkTruck.glb",
    "CesiumMan": "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/CesiumMan/glTF-Binary/CesiumMan.glb",
}


def fetch_models():
    os.makedirs(MD, exist_ok=True)
    for k, u in URLS.items():
        p = "%s/%s.glb" % (MD, k)
        if not os.path.exists(p) or os.path.getsize(p) < 1000:
            subprocess.run(["curl", "-sL", "-o", p, u], check=True)


# ------------------------------------------------------------------ arabalar
GLASS_COL = np.array([0.02, 0.03, 0.04, 1.0])

SPECS = {
    # ad: (dosya, atilacak parca adlari, govde rengi esigi, on yonu duzelt (Ry), uzunluk metre)
    "ferrari": dict(drop=["steering", "interior", "leather", "yellow", "blue", "centre", "nuts", "brake", "carbon", "wipers", "carpet", "grills", "leds"],
                    glass=["glass"], body=lambda c: c[0] > 0.4 and c[1] < 0.15 and c[2] < 0.15 and c[3] > 0.9,
                    rot=0.0, length=4.55, bodynames=["body"]),
    "CarConcept": dict(drop=["License", "Emblem", "Interior", "Pedal", "Engine", "Wipers", "WipersBase", "Axles", "BrakePad", "BrakeDisc", "Underside"],
                       glass=["Window", "Windshield", "Rearwindow"], body=lambda c: c[0] > 0.5 and c[1] < 0.1 and c[2] < 0.1,
                       rot=math.pi, length=4.35, bodynames=[]),
    "CesiumMilkTruck": dict(drop=[], glass=[], body=lambda c: c[0] > 0.8 and c[1] > 0.8 and c[2] > 0.8, rot=math.pi, length=4.9, bodynames=[]),
}


def _decimate(g, target):
    if len(g.faces) <= target: return g
    try:
        import fast_simplification as fs
        v, f = fs.simplify(np.asarray(g.vertices, "f4"), np.asarray(g.faces, "i4"), target_reduction=1.0 - target / len(g.faces))
        return trimesh.Trimesh(v, f, process=False)
    except Exception:
        return g


def _load_car(name, tris):
    """-> dict(body=[parts], rest=[parts], dims)"""
    sp = SPECS[name]
    sc = trimesh.load("%s/%s.glb" % (MD, name))
    items = []
    for node in sc.graph.nodes_geometry:
        Tm, gn = sc.graph[node]
        g = sc.geometry[gn].copy(); g.apply_transform(Tm)
        if any(k.lower() in gn.lower() for k in sp["drop"]): continue
        mat = getattr(g.visual, "material", None)
        col = getattr(mat, "baseColorFactor", None)
        col = np.array(col if col is not None else [255, 255, 255, 255], float) / 255.0
        items.append((gn, g, col))
    # orientasyon / olcek / zemin
    allv = np.concatenate([g.vertices for _, g, _ in items])
    lo, hi = allv.min(0), allv.max(0)
    R = Ry(sp["rot"])[:3, :3]
    k = sp["length"] / (hi[2] - lo[2])
    ctr = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    total = sum(len(g.faces) for _, g, _ in items)
    body, rest = [], []
    for gn, g, col in items:
        tgt = max(60, int(tris * len(g.faces) / total))
        g = _decimate(g, tgt)
        v = ((np.asarray(g.vertices) - ctr) * k) @ R.T
        f = np.asarray(g.faces)
        if sp["rot"] != 0.0 and abs(abs(sp["rot"]) - math.pi) > 1e-6: pass
        gm = trimesh.Trimesh(v, f, process=False)
        n = gm.vertex_normals[f].reshape(-1, 3)
        vv = v[f].reshape(-1, 3)
        isglass = any(x.lower() in gn.lower() for x in sp["glass"]) or col[3] < 0.95
        isbody = (not isglass) and (gn in sp.get("bodynames", []) or sp["body"](col))
        c = GLASS_COL if isglass else (np.array([1, 1, 1, 1.0]) if isbody else col)
        part = dict(v=vv.astype("f4"), n=n.astype("f4"), uv=np.zeros((len(vv), 2), "f4"), tex=None, col=c, name=gn)
        (body if isbody else rest).append(part)
        if isglass: part["glass"] = True
    def merge(ps):
        groups = {}
        for q in ps:
            key = (tuple(np.round(q["col"], 2)),)
            groups.setdefault(key, []).append(q)
        out = []
        for key, qs in groups.items():
            out.append(dict(v=np.concatenate([q["v"] for q in qs]), n=np.concatenate([q["n"] for q in qs]),
                            uv=np.concatenate([q["uv"] for q in qs]), tex=None, col=qs[0]["col"], name="m"))
        return out
    body = merge(body); rest = merge(rest)
    lo2 = np.min([p["v"].min(0) for p in body + rest], 0); hi2 = np.max([p["v"].max(0) for p in body + rest], 0)
    return dict(body=body, rest=rest, lo=lo2, hi=hi2)


class CarLib:
    def __init__(self, eng):
        self.eng = eng
        self.m = {}
        self.names = []
        for name, tr in (("ferrari", (30000, 6000)), ("CarConcept", (30000, 6000)), ("CesiumMilkTruck", (9000, 4000))):
            for lod, tris in zip(("hi", "lo"), tr):
                d = _load_car(name, tris)
                key = "%s_%s" % (name, lod)
                eng.add_mesh(key + "_b", d["body"] or [], None) if d["body"] else None
                eng.add_mesh(key + "_r", d["rest"], None)
                self.m[key] = dict(has_body=bool(d["body"]), lo=d["lo"], hi=d["hi"])
            self.names.append(name)
            print("car", name, "dims", (d["hi"] - d["lo"]).round(2), "tris hi/lo", tr)

    def dims(self, name):
        d = self.m[name + "_hi"]; return d["hi"] - d["lo"], d["lo"]

    def draw(self, M, name, color, head=True, tail=True, brake=False, lod="hi", spec=0.45):
        """M: arabanin dunya matrisi (on = -z). color: '#rrggbb'."""
        eng = self.eng
        key = "%s_%s" % (name, lod)
        info = self.m[key]
        if info["has_body"]:
            c = np.array([int(color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]) ** 2.2
            eng.draw_mesh(key + "_b", M, tint=tuple(c ** 1.0), spec=spec)
        eng.draw_mesh(key + "_r", M, spec=0.3)
        size = info["hi"] - info["lo"]; lo = info["lo"]
        w = size[0]; zf = lo[2]; zb = info["hi"][2]
        hy = lo[1] + size[1] * 0.42
        if head:
            for sx in (-0.30 * w, 0.30 * w):
                eng.draw("box", M @ T(sx, hy, zf + 0.04) @ S(0.32, 0.10, 0.10), "#fff6d8", emissive=1.0)
        if tail:
            tc = "#ff1010" if brake else "#a00a0a"
            for sx in (-0.30 * w, 0.30 * w):
                eng.draw("box", M @ T(sx, hy + 0.06, zb - 0.04) @ S(0.42, 0.12, 0.10), tc, emissive=1.0 if brake else 0.8)


# ------------------------------------------------------------------ insanlar
def _nrm(R):
    return R / np.maximum(np.linalg.norm(R, axis=0, keepdims=True), 1e-9)


class _Retarget:
    def __init__(self, src, dst):
        self.src, self.dst = src, dst
        src.reset(); src.update(); dst.reset(); dst.update()
        self.Rs_rest = {n: _nrm(src.G[i][:3, :3]) for n, i in src.idx.items()}
        self.Gd_rest = dst.G.copy()
        self.hs = src.G[src.idx["mixamorig:Hips"]][:3, 3].copy(); self.hd = dst.G[dst.idx["mixamorig:Hips"]][:3, 3].copy()
        self.ratio = self.hd[1] / self.hs[1] if abs(self.hs[1]) > 1e-6 else 1.0

    def apply(self, anim, t):
        src, dst = self.src, self.dst
        src.pose_anim(anim, t)
        dst.reset()
        Gnew = {}
        for i in dst.order:
            nm = dst.names[i]; par = dst.parent[i]
            Rrest = _nrm(self.Gd_rest[i][:3, :3])
            if nm in src.idx:
                dR = _nrm(src.G[src.idx[nm]][:3, :3]) @ self.Rs_rest[nm].T
                Rg = dR @ Rrest
            else:
                Rg = (Gnew[par] if par >= 0 else np.eye(3)) @ (np.linalg.inv(_nrm(self.Gd_rest[par][:3, :3])) @ Rrest if par >= 0 else Rrest)
            Gnew[i] = Rg
            Rp = Gnew[par] if par >= 0 else np.eye(3)
            dst.loc_r[i] = np.linalg.inv(Rp) @ Rg
            if nm == "mixamorig:Hips":
                world = self.hd + (src.G[src.idx[nm]][:3, 3] - self.hs) * self.ratio
                if par >= 0: dst.loc_t[i] = (np.linalg.inv(self.Gd_rest[par]) @ np.append(world, 1.0))[:3]
                else: dst.loc_t[i] = world
        dst.update()


PEOPLE_SPEC = [
    dict(model="Xbot", col=(0.18, 0.42, 0.75, 1.0), h=1.78),
    dict(model="Michelle", col=None, h=1.68),
    dict(model="Soldier", col=None, h=1.82),
    dict(model="Xbot", col=(0.55, 0.40, 0.10, 1.0), h=1.72),
]


class PeopleLib:
    def __init__(self, eng):
        self.eng = eng
        self.rcs = []; self.src = {}
        for k, sp in enumerate(PEOPLE_SPEC):
            rc = RigChar("%s/%s.glb" % (MD, sp["model"]), height=sp["h"])
            if sp["col"] is not None: rc.col = np.array(sp["col"], float)
            eng.add_mesh("pp%d" % k, [rc.part()], np.eye(4))
            self.rcs.append(rc)
            if sp["model"] in ("Xbot", "Soldier") and sp["model"] not in self.src: self.src[sp["model"]] = rc
        self.run_src = self.src["Xbot"]
        self.rt = {k: _Retarget(self.run_src, rc) for k, rc in enumerate(self.rcs) if PEOPLE_SPEC[k]["model"] == "Michelle"}

    def draw(self, k, M, t, anim="run", rate=1.0):
        rc = self.rcs[k]
        if PEOPLE_SPEC[k]["model"] == "Michelle":
            self.rt[k].apply("run" if anim == "run" else "walk", (t * rate) % 0.7 if anim == "run" else t * rate)
        else:
            nm = {"run": "Run", "walk": "Walk"}[anim] if PEOPLE_SPEC[k]["model"] == "Soldier" else anim
            rc.pose_anim(nm, t * rate)
        v, n, uv = rc.skin()
        self.eng.update_mesh("pp%d" % k, 0, v, n, uv)
        self.eng.draw_mesh("pp%d" % k, M, spec=0.18)
