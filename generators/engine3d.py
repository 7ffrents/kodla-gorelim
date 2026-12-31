"""Minik 3B motoru (moderngl + EGL/llvmpipe, GPU gerekmez). Dusuk poligon, karikatur gorunum.
Kullanim: eng = Engine(W, H); eng.begin(cam_pos, cam_target, fov, bg); eng.draw(shape, M, color, ...); frame = eng.end()
Renkler sRGB hex/tuple; isik hesabi dogrusal uzayda yapilir."""
import math
import numpy as np
import moderngl
from PIL import Image


# ---------------- matris yardimcilari (sutun vektoru: v' = M @ v) ----------------
def T(x, y, z):
    m = np.eye(4); m[:3, 3] = (x, y, z); return m
def S(x, y=None, z=None):
    if y is None: y = z = x
    return np.diag([x, y, z, 1.0])
def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])
def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.0]])
def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
def persp(fovy_deg, aspect, near=0.1, far=300.0):
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2)
    return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])
def lookat(eye, tgt, up=(0, 1, 0)):
    eye = np.array(eye, float); tgt = np.array(tgt, float)
    f = tgt - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4); m[0, :3] = r; m[1, :3] = u; m[2, :3] = -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


# ---------------- ilkel sekiller ----------------
def _box():
    P = []; N = []
    faces = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
             ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (0, 0, -1), (1, 0, 0)),
             ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0))]
    for n, u, v in faces:
        n = np.array(n, float); u = np.array(u, float); v = np.array(v, float)
        c = [n * .5 + (-u - v) * .5, n * .5 + (u - v) * .5, n * .5 + (u + v) * .5, n * .5 + (-u + v) * .5]
        for i in (0, 1, 2, 0, 2, 3):
            P.append(c[i]); N.append(n)
    return np.hstack([np.array(P), np.array(N)]).astype("f4")

def _rbox(nu=56, nv=36, m=0.16):
    """Yuvarlatilmis kutu (superelipsoid): keskin kenar yok, olcekle birlikte yumusar."""
    def c(w, p): return np.sign(math.cos(w)) * abs(math.cos(w)) ** p
    def s_(w, p): return np.sign(math.sin(w)) * abs(math.sin(w)) ** p
    def pt(i, j):
        th = -math.pi + 2 * math.pi * i / nu; ph = -math.pi / 2 + math.pi * j / nv
        pos = np.array([c(ph, m) * c(th, m), s_(ph, m), c(ph, m) * s_(th, m)]) * .5
        n = np.array([c(ph, 2 - m) * c(th, 2 - m), s_(ph, 2 - m), c(ph, 2 - m) * s_(th, 2 - m)])
        ln = np.linalg.norm(n); n = n / ln if ln > 1e-9 else np.array([0, 1.0, 0])
        return pos, n
    P = []; N = []
    for i in range(nu):
        for j in range(nv):
            a, b, c_, d = pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)
            for q in (a, c_, d, a, b, c_):
                P.append(q[0]); N.append(q[1])
    return np.hstack([np.array(P), np.array(N)]).astype("f4")

def _sphere(nu=48, nv=30):
    P = []; N = []
    def pt(i, j):
        th = 2 * math.pi * i / nu; ph = math.pi * j / nv
        n = np.array([math.sin(ph) * math.cos(th), math.cos(ph), math.sin(ph) * math.sin(th)])
        return n * .5, n
    for i in range(nu):
        for j in range(nv):
            a, b, c, d = pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)
            for q in (a, d, c, a, c, b):
                P.append(q[0]); N.append(q[1])
    return np.hstack([np.array(P), np.array(N)]).astype("f4")

def _cyl(ns=64):
    P = []; N = []
    for i in range(ns):
        a0 = 2 * math.pi * i / ns; a1 = 2 * math.pi * (i + 1) / ns
        x0, z0, x1, z1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
        for (x, z, y) in ((x0, z0, -.5), (x0, z0, .5), (x1, z1, .5), (x0, z0, -.5), (x1, z1, .5), (x1, z1, -.5)):
            P.append((x * .5, y, z * .5)); N.append((x, 0, z))
        for y, ny in ((.5, 1), (-.5, -1)):
            tri = [(0, y, 0), (x0 * .5, y, z0 * .5), (x1 * .5, y, z1 * .5)]
            if ny < 0: tri = [tri[0], tri[2], tri[1]]   # ust kapak disariya baksin (eskiden ters: ust yuz kesiliyordu)
            for q in tri:
                P.append(q); N.append((0, ny, 0))
    return np.hstack([np.array(P), np.array(N)]).astype("f4")

def _torus(R=.5, r=.085, nu=64, nv=20):
    P = []; N = []
    def pt(i, j):
        u = 2 * math.pi * i / nu; v = 2 * math.pi * j / nv
        c = np.array([math.cos(u) * R, 0, math.sin(u) * R])
        n = np.array([math.cos(u) * math.cos(v), math.sin(v), math.sin(u) * math.cos(v)])
        return c + n * r, n
    for i in range(nu):
        for j in range(nv):
            a, b, c, d = pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)
            for q in (a, b, c, a, c, d):
                P.append(q[0]); N.append(q[1])
    return np.hstack([np.array(P), np.array(N)]).astype("f4")


VS = """#version 330
in vec3 in_pos; in vec3 in_norm;
uniform mat4 mvp; uniform mat4 model; uniform mat3 nmat; uniform mat4 lvp;
out vec3 vN; out vec3 vW; out vec4 vL; out vec3 vO;
void main(){ vec4 w = model*vec4(in_pos,1.0); vW=w.xyz; vO=in_pos; vN=normalize(nmat*in_norm); vL = lvp*w; gl_Position = mvp*vec4(in_pos,1.0); }
"""
FS = """#version 330
in vec3 vN; in vec3 vW; in vec4 vL; in vec3 vO; out vec4 o;
uniform vec3 color; uniform float emissive; uniform float alpha; uniform vec3 eye; uniform vec3 fogc; uniform float fogd;
uniform vec3 key; uniform vec3 fill; uniform sampler2D sm; uniform float shadowOn; uniform int mat; uniform float spec;
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7)))*43758.5453); }
float vnoise(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x), mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x), f.y); }
float hash3(vec3 p){ return fract(sin(dot(p, vec3(127.1,311.7,74.7)))*43758.5453); }
float vnoise3(vec3 p){ vec3 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f);
  return mix(mix(mix(hash3(i),hash3(i+vec3(1,0,0)),f.x),mix(hash3(i+vec3(0,1,0)),hash3(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(hash3(i+vec3(0,0,1)),hash3(i+vec3(1,0,1)),f.x),mix(hash3(i+vec3(0,1,1)),hash3(i+vec3(1,1,1)),f.x),f.y),f.z); }
float shadow(vec3 n){
  vec3 pc = vL.xyz/vL.w*0.5+0.5;
  if(pc.x<0.0||pc.x>1.0||pc.y<0.0||pc.y>1.0||pc.z>1.0) return 1.0;
  float bias = max(0.0025*(1.0-dot(n,normalize(key))), 0.0008);
  float s=0.0; vec2 ts = 1.0/vec2(textureSize(sm,0));
  for(int x=-2;x<=2;x++) for(int y=-2;y<=2;y++){
    float d = texture(sm, pc.xy + vec2(x,y)*ts*1.3).r;
    s += (pc.z-bias > d) ? 0.0 : 1.0;
  }
  return s/25.0;
}
void main(){
  vec3 n = normalize(vN);
  vec3 base = color;
  float sp = spec;
  if(mat==1){ // ahsap parke
    float row = floor(vW.z*1.6); float off = hash(vec2(row,3.0))*5.0;
    float pl = fract((vW.x+off)*0.55);
    float edge = smoothstep(0.0,0.02,pl)*smoothstep(0.0,0.02,1.0-pl)*smoothstep(0.0,0.04,fract(vW.z*1.6))*smoothstep(0.0,0.04,1.0-fract(vW.z*1.6));
    float g = vnoise(vec2((vW.x+off)*4.0, vW.z*30.0));
    base = color*(0.82+0.3*g)*(0.55+0.45*edge)*(0.92+0.16*hash(vec2(row, floor((vW.x+off)*0.55))));
    sp = 0.25;
  } else if(mat==2){ // duvar kagidi: ince dikey seritler + leke
    float st = 0.5+0.5*sin(vW.x*22.0);
    base = color*(0.9+0.12*st)*(0.95+0.08*vnoise(vW.xy*3.0));
  } else if(mat==3){ // hali: halkalar + lif
    float r = length(vW.xz - floor(vW.xz*0.0)); 
    float nz = vnoise(vW.xz*40.0);
    base = color*(0.9+0.2*nz);
  } else if(mat==4){ // klavye tuslari
    vec2 g = fract(vO.xz*vec2(14.0,5.0)+0.5);
    float k = smoothstep(0.0,0.12,g.x)*smoothstep(0.0,0.12,1.0-g.x)*smoothstep(0.0,0.15,g.y)*smoothstep(0.0,0.15,1.0-g.y);
    base = color*(0.55+0.5*k);
  } else if(mat==5){ // tugla duvar (dunya uzayi)
    float uu = (abs(n.x)>0.5) ? vW.z : vW.x; float vv = vW.y;
    float row = floor(vv/0.22); float offb = mod(row,2.0)*0.5;
    vec2 g = vec2(fract(uu/0.55+offb), fract(vv/0.22));
    float mortar = (g.x<0.045||g.y<0.10)?1.0:0.0;
    float tone = hash(vec2(floor(uu/0.55+offb), row));
    base = mix(color*(0.78+0.38*tone), vec3(0.62,0.58,0.52), mortar);
  } else if(mat==7){ // cimen
    base = color*(0.82+0.3*vnoise(vW.xz*1.6))*(0.9+0.2*vnoise(vW.xz*0.25));
  } else if(mat==8){ // kiremit (nesne uzayi z boyunca seritler)
    float r = fract(vO.z*15.0);
    base = color*(0.78+0.28*smoothstep(0.0,0.18,r)*smoothstep(0.0,0.1,1.0-r))*(0.92+0.1*vnoise(vW.xz*6.0));
  }
  else if(mat==22){ // ahsap (nesne uzayi, damar x boyunca)
    float g = vnoise(vec2(vO.x*3.0, vO.y*38.0+vO.z*31.0)); float g2 = vnoise(vec2(vO.x*1.1+7.0, (vO.y+vO.z)*9.0));
    base = color*(0.66+0.34*g+0.22*g2);
  } else if(mat==24){ // toprak yol
    base = color*(0.74+0.30*vnoise(vW.xz*3.1)+0.18*vnoise(vW.xz*17.0));
  } else if(mat==25){ // yaprak obegi
    float q = vnoise3(vO*7.0)*0.45+vnoise3(vO*19.0)*0.35+vnoise3(vO*41.0)*0.2;
    n = normalize(n + 1.1*(vec3(vnoise3(vO*17.0),vnoise3(vO*17.0+31.0),vnoise3(vO*17.0+67.0))-0.5) + 0.5*(vec3(vnoise3(vO*43.0),vnoise3(vO*43.0+31.0),vnoise3(vO*43.0+67.0))-0.5));
    base = color*(0.35+1.25*q); sp = 0.03;
  } else if(mat==26){ // dunya
    float q = vnoise3(vO*6.0)*0.55+vnoise3(vO*13.0)*0.3+vnoise3(vO*29.0)*0.15;
    base = mix(vec3(0.02,0.13,0.42), mix(vec3(0.10,0.32,0.07),vec3(0.42,0.33,0.16),smoothstep(0.60,0.75,q)), smoothstep(0.52,0.545,q));
    float cw = vnoise3(vO*vec3(8.0,14.0,8.0)+5.0)*0.6+vnoise3(vO*27.0)*0.4; base = mix(base, vec3(0.95), smoothstep(0.55,0.75,cw));
  }
  float sh = mix(1.0, shadow(n), shadowOn);
  float k = max(dot(n, normalize(key)),0.0)*sh;
  float f = max(dot(n, normalize(fill)),0.0);
  float up = n.y*0.5+0.5;
  vec3 hemi = mix(vec3(0.15,0.13,0.20), vec3(0.46,0.50,0.62), up);
  float ao = mix(0.55, 1.0, smoothstep(0.0, 0.7, vW.y)) * mix(0.8,1.0,sh);
  vec3 lit = base*(hemi*ao + k*vec3(0.86,0.78,0.66) + f*vec3(0.24,0.28,0.40));
  vec3 vd = normalize(eye - vW); vec3 hv = normalize(normalize(key)+vd);
  lit += pow(max(dot(n,hv),0.0), 48.0)*sp*sh*vec3(1.0,0.95,0.85);
  float rim = pow(1.0-max(dot(n,vd),0.0), 3.0);
  lit += rim*0.10*vec3(0.5,0.6,1.0)*(0.4+0.6*up);
  if(mat==20||mat==21){ // metal: 20 islenmis/parlak, 21 dokum/mat boyali
    float ro = (mat==20)?0.10:0.45;
    if(mat==21) n = normalize(n + 0.10*(vec3(vnoise(vO.xy*60.0+vO.z*40.0),vnoise(vO.yz*60.0+vO.x*40.0),vnoise(vO.zx*60.0+vO.y*40.0))-0.5));
    vec3 r = reflect(-vd, n);
    vec3 sky = mix(vec3(0.90,0.92,0.95), vec3(0.30,0.42,0.62), smoothstep(0.0,0.9,r.y));
    vec3 gr = mix(vec3(0.34,0.33,0.30), vec3(0.07,0.07,0.07), smoothstep(0.0,-0.8,r.y));
    vec3 env = mix(gr, sky, smoothstep(-ro,ro,r.y));
    float st = smoothstep(0.75-ro*0.5,0.90,dot(r,normalize(vec3(0.5,0.55,0.7)))) + 0.6*smoothstep(0.80-ro*0.5,0.95,dot(r,normalize(vec3(-0.85,0.35,0.4))));
    env += st*vec3(0.75,0.72,0.66);
    float refl = (mat==20)?0.85:0.42;
    lit = base*env*refl*(0.62+0.38*sh)*mix(0.75,1.0,ao) + base*(hemi*ao + k*vec3(0.86,0.78,0.66) + f*vec3(0.24,0.28,0.40))*(1.0-refl*0.75);
    lit += pow(max(dot(n,hv),0.0), (mat==20)?90.0:26.0)*sp*sh*vec3(1.0,0.95,0.85) + pow(1.0-max(dot(n,vd),0.0),4.0)*0.22*sky;
  }
  vec3 c = mix(lit, base, emissive);
  float d = length(vW-eye);
  c = mix(c, fogc, clamp((d-fogd)/(fogd*3.0),0.0,0.7));
  float a = alpha; if(mat==30) a *= pow(max(dot(n,vd),0.0),1.7);   // yumusak kenarli puf/alev
  o = vec4(pow(c, vec3(1.0/2.2)), a);
}
"""
VS2 = VS.replace("in vec3 in_pos; in vec3 in_norm;", "in vec3 in_pos; in vec3 in_norm; in vec2 in_uv; out vec2 vUV;").replace("vN=normalize(nmat*in_norm);", "vN=normalize(nmat*in_norm); vUV=in_uv;")
FS2 = (FS.replace("in vec3 vN;", "in vec2 vUV; uniform sampler2D tex; uniform int useTex; in vec3 vN;")
         .replace("vec3 base = color;", "vec3 base = color; if(useTex==1){ vec4 tc = texture(tex, vUV); base = pow(tc.rgb, vec3(2.2))*color; if(tc.a<0.5) discard; }"))
SVS = """#version 330
in vec3 in_pos; in vec3 in_norm; uniform mat4 mvp;
void main(){ gl_Position = mvp*vec4(in_pos,1.0); }
"""
SFS = """#version 330
void main(){}
"""


def srgb(c):
    if isinstance(c, str):
        c = c.lstrip("#"); c = tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
    return tuple((np.array(c, float) / 255.0) ** 2.2)


class Engine:
    def __init__(self, W, H, samples=4, shadow_res=2048):
        self.W, self.H = W, H
        self.ctx = moderngl.create_standalone_context(backend="egl")
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.sprog = self.ctx.program(vertex_shader=SVS, fragment_shader=SFS)
        self.prog2 = self.ctx.program(vertex_shader=VS2, fragment_shader=FS2)
        self.shapes = {}; self.sshapes = {}; self.meshes = {}
        for name, data in (("box", _box()), ("rbox", _rbox()), ("sphere", _sphere()), ("cyl", _cyl()), ("torus", _torus())):
            vbo = self.ctx.buffer(data.tobytes())
            self.shapes[name] = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f", "in_pos", "in_norm")])
            self.sshapes[name] = self.ctx.vertex_array(self.sprog, [(vbo, "3f 12x", "in_pos")])
        self.msaa = self.ctx.framebuffer(self.ctx.renderbuffer((W, H), samples=samples),
                                         self.ctx.depth_renderbuffer((W, H), samples=samples))
        self.out = self.ctx.framebuffer(self.ctx.renderbuffer((W, H)))
        self.shadow_tex = self.ctx.depth_texture((shadow_res, shadow_res))
        self.shadow_tex.compare_func = ""          # ham derinlik oku
        self.shadow_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_tex)
        self.SR_ = shadow_res
        self.prog["key"].value = (0.55, 0.85, 0.65)
        self.prog["fill"].value = (-0.7, 0.2, 0.4)
        self.VP = np.eye(4); self.LVP = np.eye(4); self.mode = "main"

    def add_mesh(self, key, parts, M0):
        """parts: glbload.load_parts ciktisi; M0: normallestirme matrisi (4x4)."""
        out = []; vbos = []
        M0 = np.asarray(M0, float)
        for p in parts:
            v = (M0[:3, :3] @ p["v"].T).T + M0[:3, 3]
            nm = np.linalg.inv(M0[:3, :3]).T
            n = (nm @ p["n"].T).T; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            data = np.concatenate([v, n, p["uv"]], axis=1).astype("f4")
            vbo = self.ctx.buffer(data.tobytes())
            vao = self.ctx.vertex_array(self.prog2, [(vbo, "3f 3f 2f", "in_pos", "in_norm", "in_uv")])
            vaos = self.ctx.vertex_array(self.sprog, [(vbo, "3f 20x", "in_pos")])
            tex = None
            if p["tex"] is not None:
                im = p["tex"].convert("RGBA").transpose(Image.FLIP_TOP_BOTTOM)
                tex = self.ctx.texture(im.size, 4, im.tobytes()); tex.build_mipmaps(); tex.anisotropy = 4.0
                tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            out.append((vao, vaos, tex, p["col"]))
            vbos.append(vbo)
        self.meshes[key] = out
        self.mesh_vbos = getattr(self, 'mesh_vbos', {}); self.mesh_vbos[key] = vbos

    def update_mesh(self, key, i, v, n, uv):
        """Dinamik (skinned) mesh: i. parcanin tepe verisini yeniden yaz (ayni tepe sayisi)."""
        data = np.concatenate([v, n, uv], axis=1).astype('f4')
        self.mesh_vbos[key][i].write(data.tobytes())

    def draw_mesh(self, key, M, tint=(1, 1, 1), spec=0.12, cast=True, skip_alpha=True):
        M = np.asarray(M, float)
        for vao, vaos, tex, col in self.meshes[key]:
            if self.mode == "shadow":
                if not cast: return
                if tex is None and col[3] < 0.99: continue
                self.sprog["mvp"].write(np.ascontiguousarray((self.LVP @ M).T, dtype="f4").tobytes())
                vaos.render(); continue
            if tex is None and col[3] < 0.99 and skip_alpha: continue
            p = self.prog2
            p["mvp"].write(np.ascontiguousarray((self.VP @ M).T, dtype="f4").tobytes())
            p["model"].write(np.ascontiguousarray(M.T, dtype="f4").tobytes())
            nm = np.linalg.inv(M[:3, :3]).T
            p["nmat"].write(np.ascontiguousarray(nm.T, dtype="f4").tobytes())
            c = np.array(col[:3]) ** 2.2 if tex is None else np.ones(3)
            p["color"].value = tuple(c * np.array(tint)); p["emissive"].value = 0.0; p["alpha"].value = 1.0
            p["mat"].value = 0; p["spec"].value = float(spec)
            p["eye"].value = tuple(self.eye); p["fogc"].value = self.prog["fogc"].value; p["fogd"].value = self.prog["fogd"].value
            p["key"].value = (0.55, 0.85, 0.65); p["fill"].value = (-0.7, 0.2, 0.4)
            p["lvp"].write(np.ascontiguousarray(self.LVP.T, dtype="f4").tobytes())
            p["shadowOn"].value = 1.0; p["sm"].value = 0
            self.shadow_tex.use(location=0)
            if tex is not None:
                tex.use(location=1); p["tex"].value = 1; p["useTex"].value = 1
            else:
                p["useTex"].value = 0
            # glTF yuzleri CCW; motorun kendi sekilleri CW. Ters kalirsa dis yuz kesilir, ic yuz gorunur (seffaf/oyuk model hatasi).
            self.ctx.front_face = "ccw"
            vao.render()
            self.ctx.front_face = "cw"

    def shadow_begin(self, center, extent=9.0):
        """Isik gozunden derinlik gecisi (yonlu isik, ortografik)."""
        c = np.array(center, float); L = np.array([0.55, 0.85, 0.65]); L /= np.linalg.norm(L)
        eye = c + L * 40.0
        V = lookat(eye, c, (0, 1, 0))
        e_ = extent
        P = np.array([[1 / e_, 0, 0, 0], [0, 1 / e_, 0, 0], [0, 0, -2 / 90.0, -1.0], [0, 0, 0, 1.0]])
        self.LVP = P @ V
        self.shadow_fbo.use(); self.ctx.clear(depth=1.0)
        self.ctx.viewport = (0, 0, self.SR_, self.SR_)
        self.ctx.enable(moderngl.DEPTH_TEST); self.ctx.disable(moderngl.CULL_FACE)
        self.mode = "shadow"

    def begin(self, eye, target, fov, bg):
        self.mode = "main"
        self.msaa.use()
        self.ctx.viewport = (0, 0, self.W, self.H)
        bgl = srgb(bg)
        self.ctx.clear(*(np.array(bgl) ** (1 / 2.2)), 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.cull_face = "back"; self.ctx.front_face = "cw"
        V = lookat(eye, target)
        self.VP = persp(fov, self.W / self.H, 1.0, 200.0) @ V
        self.eye = np.array(eye, float); self.V = V
        self.prog["eye"].value = tuple(eye)
        self.prog["fogc"].value = tuple(bgl)
        self.prog["fogd"].value = float(np.linalg.norm(np.array(eye) - np.array(target))) * 1.4
        self.prog["lvp"].write(np.ascontiguousarray(self.LVP.T, dtype="f4").tobytes())
        self.shadow_tex.use(location=0); self.prog["sm"].value = 0
        self.prog["shadowOn"].value = 1.0

    def draw(self, shape, M, color, emissive=0.0, alpha=1.0, depth_write=True, mat=0, spec=0.15, cast=True):
        M = np.asarray(M, float)
        if shape == "box" and alpha >= 1.0 and emissive < 0.99 and mat == 0:
            shape = "rbox"
        if self.mode == "shadow":
            if alpha < 1.0 or not cast or emissive >= 0.99:
                return
            self.sprog["mvp"].write(np.ascontiguousarray((self.LVP @ M).T, dtype="f4").tobytes())
            self.sshapes[shape].render()
            return
        p = self.prog
        p["mvp"].write(np.ascontiguousarray((self.VP @ M).T, dtype="f4").tobytes())
        p["model"].write(np.ascontiguousarray(M.T, dtype="f4").tobytes())
        nm = np.linalg.inv(M[:3, :3]).T
        p["nmat"].write(np.ascontiguousarray(nm.T, dtype="f4").tobytes())
        p["color"].value = tuple(srgb(color)); p["emissive"].value = float(emissive); p["alpha"].value = float(alpha)
        p["mat"].value = int(mat); p["spec"].value = float(spec)
        if alpha < 1.0:
            self.ctx.enable(moderngl.BLEND)
        self.msaa.depth_mask = depth_write and alpha >= 1.0   # moderngl: maske framebuffer'da (ctx'te etkisiz)
        self.shapes[shape].render()
        self.msaa.depth_mask = True
        if alpha < 1.0:
            self.ctx.disable(moderngl.BLEND)

    def end(self):
        self.ctx.copy_framebuffer(self.out, self.msaa)
        raw = self.out.read(components=3, alignment=1)
        return np.frombuffer(raw, dtype=np.uint8).reshape(self.H, self.W, 3)[::-1]

    def project(self, pt):
        v = self.VP @ np.array([pt[0], pt[1], pt[2], 1.0])
        x, y = v[0] / v[3], v[1] / v[3]
        return ((x + 1) * 0.5 * self.W, (1 - (y + 1) * 0.5) * self.H)


def post(img, bloom=0.35, vig=0.28, contrast=1.06):
    """Parlama (bloom) + vinyet + hafif kontrast. img: uint8 RGB."""
    import cv2
    f = img.astype(np.float32) / 255.0
    lum = f.max(axis=2)
    bright = np.clip((f - 0.72) / 0.28, 0, 1) * (lum > 0.72)[..., None]
    b = cv2.GaussianBlur(bright, (0, 0), 14) + cv2.GaussianBlur(bright, (0, 0), 40) * 0.8
    f = f + b * bloom
    h, w = f.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    f *= (1.0 - vig * np.clip(r - 0.55, 0, 1) ** 1.5)[..., None]
    f = (f - 0.5) * contrast + 0.5
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)
