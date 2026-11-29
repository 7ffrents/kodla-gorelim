"""GLB -> motor icin dokulu mesh parcalari. Kullanici modelleri (sahibin verdigi dosyalar)."""
import numpy as np, trimesh


def load_parts(path, only=None, skip=None, up="y"):
    """Doner: [(verts(N,3), norms(N,3), uv(N,2), tex(PIL|None), color(rgba 0-1), name)] dunya donusumleri uygulanmis."""
    sc = trimesh.load(path)
    if isinstance(sc, trimesh.Trimesh):
        sc = trimesh.Scene(sc)
    parts = []
    for node in sc.graph.nodes_geometry:
        Tm, gname = sc.graph[node]
        if only and not any(k in gname for k in only): continue
        if skip and any(k in gname for k in skip): continue
        g = sc.geometry[gname].copy(); g.apply_transform(Tm)
        mat = getattr(g.visual, "material", None)
        tex = getattr(mat, "baseColorTexture", None)
        col = getattr(mat, "baseColorFactor", None)
        col = np.array(col if col is not None else [255, 255, 255, 255], float) / 255.0
        uv = getattr(g.visual, "uv", None)
        if uv is None: uv = np.zeros((len(g.vertices), 2))
        # duz golgeleme icin vertex'leri yuz bazinda ac
        f = g.faces
        v = g.vertices[f].reshape(-1, 3)
        n = g.vertex_normals[f].reshape(-1, 3)
        u = np.asarray(uv)[f].reshape(-1, 2)
        parts.append(dict(v=v.astype("f4"), n=n.astype("f4"), uv=u.astype("f4"), tex=tex, col=col, name=gname))
    return parts


def bounds(parts):
    lo = np.min([p["v"].min(0) for p in parts], 0); hi = np.max([p["v"].max(0) for p in parts], 0)
    return lo, hi
