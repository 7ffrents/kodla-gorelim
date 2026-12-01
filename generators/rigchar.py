"""Iskeletli (skinned) glTF karakter: CPU skinning + poz + 2 kemik IK + animasyon ornekleme.
Kullanim:
    rc = RigChar(path); rc.reset(); rc.set_world_hip(...); rc.ik_arm('Left', target) ...; v, n = rc.skin()
Kemik adlari Mixamo (mixamorig:...) varsayilir. Motor tarafi: Engine.add_mesh + Engine.update_mesh."""
import numpy as np
import pygltflib
from io import BytesIO
from PIL import Image

_DT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axis_angle(ax, ang):
    ax = np.asarray(ax, float); ax = ax / np.linalg.norm(ax)
    c, s = np.cos(ang), np.sin(ang); C = 1 - c
    x, y, z = ax
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    c = float(np.dot(a, b))
    if c > 0.999999: return np.eye(3)
    if c < -0.999999:
        ax = np.cross(a, [1, 0, 0]);
        if np.linalg.norm(ax) < 1e-3: ax = np.cross(a, [0, 1, 0])
        return axis_angle(ax, np.pi)
    ax = np.cross(a, b)
    return axis_angle(ax, np.arccos(c))


def slerp(q0, q1, t):
    q0 = np.asarray(q0, float); q1 = np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0: q1 = -q1; d = -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0); return q / np.linalg.norm(q)
    th = np.arccos(d); s = np.sin(th)
    return (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / s


class RigChar:
    def __init__(self, path, scale=None, height=None, flipv=True, mesh_pick=None, fix=None):
        g = pygltflib.GLTF2().load(path); self.g = g
        self.blob = g.binary_blob()
        self.names = [n.name or f"n{i}" for i, n in enumerate(g.nodes)]
        self.idx = {n: i for i, n in enumerate(self.names)}
        N = len(g.nodes)
        self.parent = [-1] * N
        for i, n in enumerate(g.nodes):
            for c in (n.children or []): self.parent[c] = i
        self.rest_t = np.zeros((N, 3)); self.rest_r = np.zeros((N, 3, 3)); self.rest_s = np.ones((N, 3))
        self.rest_q = np.zeros((N, 4))
        for i, n in enumerate(g.nodes):
            if n.matrix:
                m = np.array(n.matrix).reshape(4, 4).T
                self.rest_t[i] = m[:3, 3]
                sc = np.linalg.norm(m[:3, :3], axis=0); self.rest_s[i] = sc
                self.rest_r[i] = m[:3, :3] / sc
            else:
                self.rest_t[i] = n.translation or [0, 0, 0]
                q = n.rotation or [0, 0, 0, 1]; self.rest_q[i] = q
                self.rest_r[i] = quat_to_mat(q); self.rest_s[i] = n.scale or [1, 1, 1]
            if not n.matrix: pass
        self.rest_q[(self.rest_q == 0).all(1)] = [0, 0, 0, 1]
        self.order = self._topo()
        sk = g.skins[0]; self.joints = list(sk.joints)
        self.ibm = self._acc(sk.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)
        # mesh
        cands = [i for i, n in enumerate(g.nodes) if n.mesh is not None and n.skin is not None]
        cands.sort(key=lambda i: -g.accessors[g.meshes[g.nodes[i].mesh].primitives[0].attributes.POSITION].count)
        mesh_node = cands[mesh_pick or 0]
        prim = g.meshes[g.nodes[mesh_node].mesh].primitives[0]
        self.skin_idx = g.nodes[mesh_node].skin
        sk = g.skins[self.skin_idx]; self.joints = list(sk.joints)
        self.ibm = self._acc(sk.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)
        A = prim.attributes
        self.v0 = self._acc(A.POSITION).astype(np.float64)
        self.n0 = self._acc(A.NORMAL).astype(np.float64)
        self.uv = self._acc(A.TEXCOORD_0).astype("f4") if A.TEXCOORD_0 is not None else np.zeros((len(self.v0), 2), "f4")
        if flipv: self.uv[:, 1] = 1.0 - self.uv[:, 1]   # motor (trimesh sirasi): V alttan baslar
        self.jidx = self._acc(A.JOINTS_0).astype(int)
        w = self._acc(A.WEIGHTS_0).astype(np.float64)
        if g.accessors[A.WEIGHTS_0].componentType != 5126:
            w = w / np.iinfo(_DT[g.accessors[A.WEIGHTS_0].componentType]).max
        self.w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
        self.faces = self._acc(prim.indices).astype(int).reshape(-1)
        # doku
        self.tex = None; self.col = np.array([1, 1, 1, 1.0])
        if prim.material is not None:
            mt = g.materials[prim.material].pbrMetallicRoughness
            if mt is not None:
                if mt.baseColorFactor: self.col = np.array(mt.baseColorFactor, float)
                if mt.baseColorTexture is not None:
                    img = g.images[g.textures[mt.baseColorTexture.index].source]
                    bv = g.bufferViews[img.bufferView]
                    off = bv.byteOffset or 0
                    self.tex = Image.open(BytesIO(self.blob[off:off + bv.byteLength])).convert("RGBA")
        # animasyonlar
        self.anims = {}
        for a in g.animations:
            ch = {}
            for c in a.channels:
                s = a.samplers[c.sampler]
                ch[(c.target.node, c.target.path)] = (self._acc(s.input).reshape(-1), self._acc(s.output))
            self.anims[a.name] = ch
        self.F = np.eye(3) if fix is None else np.asarray(fix, float)   # model -> karakter (+z on, +y yukari)
        self.groups = None
        self.reset()
        # olcek: dunya birimine (metre) cevir, ayaklar y=0
        self.update()
        self._rest_g = [self.grot(i) for i in range(len(self.parent))]
        vs = self.skin_raw()[0]
        vs = vs @ self.F.T
        lo, hi = vs.min(0), vs.max(0)
        self.k = (height / (hi[1] - lo[1])) if height else (scale or 1.0)
        self.foot_y = lo[1]

    def _acc(self, i):
        a = self.g.accessors[i]; bv = self.g.bufferViews[a.bufferView]
        dt = _DT[a.componentType]; n = _NC[a.type]; isz = np.dtype(dt).itemsize
        off = (bv.byteOffset or 0) + (a.byteOffset or 0)
        stride = bv.byteStride or n * isz
        if stride == n * isz:
            arr = np.frombuffer(self.blob, dt, a.count * n, off).reshape(a.count, n)
        else:
            arr = np.stack([np.frombuffer(self.blob, dt, n, off + k * stride) for k in range(a.count)])
        return arr.copy() if n > 1 else arr.reshape(-1).copy()

    def _topo(self):
        out = []; seen = set()
        def visit(i):
            if i in seen: return
            if self.parent[i] >= 0: visit(self.parent[i])
            seen.add(i); out.append(i)
        for i in range(len(self.parent)): visit(i)
        return out

    # ---- poz durumu ----
    def reset(self):
        self.loc_t = self.rest_t.copy(); self.loc_r = self.rest_r.copy()
        self.G = None

    def update(self):
        N = len(self.parent)
        G = np.zeros((N, 4, 4))
        for i in self.order:
            L = np.eye(4); L[:3, :3] = self.loc_r[i] * self.rest_s[i]; L[:3, 3] = self.loc_t[i]
            G[i] = L if self.parent[i] < 0 else G[self.parent[i]] @ L
        self.G = G

    def jid(self, name):
        return self.idx[name]

    def pos(self, name):
        return self.G[self.idx[name], :3, 3].copy()

    def grot(self, i):
        m = self.G[i, :3, :3]; return m / np.linalg.norm(m, axis=0)

    def set_global_rot(self, i, R):
        p = self.parent[i]
        Rp = self.grot(p) if p >= 0 else np.eye(3)
        self.loc_r[i] = Rp.T @ R

    def aim(self, joint, child, target):
        """joint kemigini, child'a giden yon target'a bakacak sekilde dondur (dunya uzayi, model birimi)."""
        j = self.idx[joint]; c = self.idx[child]
        d = self.G[c, :3, 3] - self.G[j, :3, 3]
        e = np.asarray(target, float) - self.G[j, :3, 3]
        Q = rot_between(d, e)
        self.set_global_rot(j, Q @ self.grot(j))
        self.update()

    def rotate_world(self, name, R):
        """Kemigi dunya (model) uzayinda R kadar dondur (pivot: kemigin kendisi)."""
        i = self.idx[name]; self.set_global_rot(i, R @ self.grot(i)); self.update()

    def set_world_pos(self, name, p):
        i = self.idx[name]; par = self.parent[i]
        q = np.append(np.asarray(p, float), 1.0)
        self.loc_t[i] = (np.linalg.inv(self.G[par]) @ q)[:3] if par >= 0 else q[:3]
        self.update()

    def rotate_local(self, name, R):
        i = self.idx[name]; self.loc_r[i] = R @ self.loc_r[i]; self.update()

    def ik2(self, a, b, c, target, pole=(0, 0, 1)):
        """a-b-c zinciri (omuz-dirsek-bilek). c uc nokta target'a ulasir (uzayamazsa esner)."""
        pa, pb, pc = self.pos(a), self.pos(b), self.pos(c)
        l1 = np.linalg.norm(pb - pa); l2 = np.linalg.norm(pc - pb)
        t = np.asarray(target, float) - pa
        dist = np.linalg.norm(t)
        dist = min(max(dist, abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4)
        dirt = t / np.linalg.norm(t)
        cosA = (l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist)
        ang = np.arccos(np.clip(cosA, -1, 1))
        pol = np.asarray(pole, float); pol = pol - dirt * np.dot(pol, dirt)
        if np.linalg.norm(pol) < 1e-6: pol = np.cross(dirt, [1, 0, 0])
        pol /= np.linalg.norm(pol)
        elbow = pa + (dirt * np.cos(ang) + pol * np.sin(ang)) * l1
        self.aim(a, b, elbow)
        self.aim(b, c, pa + dirt * dist)

    # ---- animasyon ----
    def pose_anim(self, name, t, loop=True):
        ch = self.anims[name]
        dur = max(inp[-1] for inp, _ in ch.values())
        if loop: t = t % dur
        t = min(t, dur)
        self.reset()
        for (node, path), (inp, out) in ch.items():
            k = int(np.searchsorted(inp, t, side="right") - 1)
            k = max(0, min(k, len(inp) - 2)); u = (t - inp[k]) / max(1e-9, inp[k + 1] - inp[k]); u = min(max(u, 0), 1)
            if path == "rotation": self.loc_r[node] = quat_to_mat(slerp(out[k], out[k + 1], u))
            elif path == "translation": self.loc_t[node] = out[k] * (1 - u) + out[k + 1] * u
        self.update()

    # ---- skinleme ----
    def skin_raw(self):
        if self.G is None: self.update()
        M = self.G[self.joints] @ self.ibm      # (J,4,4)
        Mv = M[self.jidx]                        # (V,4,4,4)
        w = self.w
        P = np.einsum("vk,vkij->vij", w, Mv)
        v = np.einsum("vij,vj->vi", P[:, :3, :3], self.v0) + P[:, :3, 3]
        n = np.einsum("vij,vj->vi", P[:, :3, :3], self.n0)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return v, n

    def skin(self, root=None):
        """Doner: genisletilmis (yuz bazli) v,n,uv (float32), model-uzayi -> metre, ayaklar y=0 (root M ile ayrica konumlanir)."""
        v, n = self.skin_raw()
        v = ((v - np.array([0, self.foot_y, 0])) * self.k) @ self.F.T
        n = n @ self.F.T
        f = self.faces
        return v[f].astype("f4"), n[f].astype("f4"), self.uv[f]

    def set_groups(self, jgroup, ngroups, default=0):
        """jgroup: kemik adi -> grup no. Yuzleri baskin kemik grubuna gore ayirir (renk icin)."""
        jn = [self.names[j] for j in self.joints]
        gj = np.array([jgroup.get(n, default) for n in jn])
        dom = self.jidx[np.arange(len(self.v0)), np.argmax(self.w, axis=1)]
        vg = gj[dom]
        fv = vg[self.faces.reshape(-1, 3)]
        fg = np.array([np.bincount(r, minlength=ngroups).argmax() for r in fv])
        self.fgroup = fg; self.ngroups = ngroups; self.groups = True

    def skin_parts(self):
        v, n, uv = self.skin()
        v3 = v.reshape(-1, 3, 3); n3 = n.reshape(-1, 3, 3); u3 = uv.reshape(-1, 3, 2)
        out = []
        for g in range(self.ngroups):
            m = self.fgroup == g
            out.append((v3[m].reshape(-1, 3), n3[m].reshape(-1, 3), u3[m].reshape(-1, 2)))
        return out

    def parts_for_engine(self, colors):
        ps = []
        for (v, n, uv), c in zip(self.skin_parts(), colors):
            ps.append(dict(v=v, n=n, uv=uv, tex=None, col=np.array(c, float), name="g"))
        return ps

    def part(self):
        v, n, uv = self.skin()
        return dict(v=v, n=n, uv=uv, tex=self.tex, col=self.col, name="rig")

    def wpos(self, name):
        """Kemik konumu: metre, ayaklar y=0 (karakter uzayi: +z on)."""
        return self.F @ ((self.pos(name) - np.array([0, self.foot_y, 0])) * self.k)

    def to_model(self, p):
        """Karakter uzayi (metre) -> kemik (model) birimi."""
        return (self.F.T @ np.asarray(p, float)) / self.k + np.array([0, self.foot_y, 0])

    def from_model(self, p):
        return self.F @ ((np.asarray(p, float) - np.array([0, self.foot_y, 0])) * self.k)

    def rot_char(self, name, R):
        """Kemigi karakter uzayinda R kadar dondur."""
        self.rotate_world(name, self.F.T @ R @ self.F)

    def move_char(self, name, dp):
        """Kemigi karakter uzayinda dp (metre) kadar kaydir."""
        p = self.pos(name) + (self.F.T @ np.asarray(dp, float)) / self.k
        self.set_world_pos(name, p)

    def head_frame(self, name):
        """Kemik konumu (karakter uzayi) + kemigin ilk poza gore donusu (karakter uzayi 3x3)."""
        i = self.idx[name]
        Rn = self.grot(i); R0 = self._rest_g[i]
        return self.wpos(name), self.F @ (Rn @ R0.T) @ self.F.T
