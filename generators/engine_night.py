"""Gece/yagmur motoru (engine3d'nin kardesi): nokta isiklar (sokak lambasi), far konisi, islak yol, pencereli bina,
gokyuzu+bulut, hortum, sis ustel; golge yok. API engine3d'ye benzer. Eski videolari bozmaz (ayri dosya)."""
import math
import numpy as np
import moderngl
from PIL import Image
from engine3d import (T, S, Rx, Ry, Rz, persp, lookat, _box, _rbox, _sphere, _cyl, _torus, srgb)

VS = """#version 330
in vec3 in_pos; in vec3 in_norm;
uniform mat4 mvp; uniform mat4 model; uniform mat3 nmat;
out vec3 vN; out vec3 vW; out vec3 vO;
void main(){ vec4 w = model*vec4(in_pos,1.0); vW=w.xyz; vO=in_pos; vN=normalize(nmat*in_norm); gl_Position = mvp*vec4(in_pos,1.0); }
"""
FS = """#version 330
in vec3 vN; in vec3 vW; in vec3 vO; out vec4 o;
uniform vec3 color; uniform float emissive; uniform float alpha; uniform vec3 eye; uniform vec3 fogc; uniform float fogk; uniform float fogmax;
uniform int mat; uniform float spec; uniform float p1; uniform float tm; uniform float flash; uniform float expo; uniform float wet;
uniform vec4 plPos[8]; uniform vec3 plCol[8];
uniform vec3 hlPos; uniform vec3 hlDir; uniform float hlOn; uniform vec3 hlCol;
uniform sampler2D refl; uniform vec2 res; uniform float reflOn;
uniform vec3 skyHor; uniform vec3 skyZen; uniform vec3 glow; uniform vec3 flashCol;
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7)))*43758.5453); }
float vnoise(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x), mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x), f.y); }
float fbm(vec2 p){ float a=0.5, s=0.0; for(int i=0;i<4;i++){ s+=a*vnoise(p); p=p*2.03+vec2(7.1,3.7); a*=0.5; } return s; }
void main(){
  vec3 n = normalize(vN);
  vec3 vd = normalize(eye - vW);
  float dist = length(eye - vW);
  vec3 base = color; vec3 emit = vec3(0.0); float em = emissive; float g = 0.0; float sp = spec; float wt = 0.0; float retro = 0.0;
  if(mat==10){ // gokyuzu
    vec3 dv = normalize(vO); float h = dv.y;
    vec3 sk = mix(skyHor, skyZen, pow(clamp(h,0.0,1.0),0.55));
    vec2 cp = dv.xz/(abs(dv.y)+0.22)*1.4 + vec2(tm*0.025, tm*0.012);
    float cl = fbm(cp*1.6);
    sk *= 0.45 + 1.2*cl;
    sk += glow*pow(1.0-clamp(abs(h),0.0,1.0), 5.0);
    sk += flashCol*flash*(0.25+1.6*cl);
    o = vec4(pow(sk, vec3(1.0/2.2)), 1.0); return;
  }
  if(mat==9){ // islak asfalt (p1: 1=isaretli yol)
    float x = vW.x; float z = vW.z;
    float pud = smoothstep(0.50, 0.62, fbm(vec2(x*0.35, z*0.12)+3.0));
    wt = 0.55 + 0.45*pud;
    float gr = vnoise(vec2(x*9.0, z*9.0));
    base = color*(0.80+0.35*gr)*(1.0-0.35*pud);
    g = 1.0;
    if(p1>0.5){
      float ax = abs(x);
      float dash = step(fract(z/12.0), 0.35);
      float mk = 0.0; vec3 mc = vec3(0.85);
      if(ax>0.10 && ax<0.28) { mk = 1.0; mc = vec3(0.95,0.72,0.12); }
      if(abs(ax-3.4)<0.09) mk = max(mk, dash);
      if(abs(ax-6.95)<0.11) mk = 1.0;
      mk *= 0.55+0.45*gr;
      base = mix(base, mc*0.55, mk);
    }
  } else if(mat==16){ // kaldirim
    vec2 q = vW.xz*0.8; vec2 f = fract(q);
    float ed = step(f.x,0.04)+step(f.y,0.04);
    base = color*(0.85+0.3*vnoise(vW.xz*6.0))*(1.0-0.3*min(ed,1.0));
    wt = 0.45; g = 1.0;
  } else if(mat==12 || mat==17){ // bina cephesi: gercekci pencere/cerceve/korkuluk, dukkan vitrini, tugla, leke
    bool house = (mat==17);
    if(abs(n.y)>0.5){ base = color*0.30*(0.7+0.6*fbm(vW.xz*0.7)); wt = 0.35; g = 0.5; }
    else {
      bool street = abs(n.x)>0.5;
      float u = street ? vW.z : vW.x; float y = vW.y;
      float st = fract(p1*7.31), st2 = fract(p1*13.7), st3 = fract(p1*29.3), st4 = fract(p1*3.17);
      float cw = house ? 3.2 : mix(2.7, 3.9, st);
      float fh = house ? 2.9 : mix(3.2, 3.9, st2);
      float gf = house ? 0.0 : 4.6;
      float det = 1.0 - smoothstep(60.0, 230.0, dist);
      float nz = vnoise(vec2(u*1.3, y*1.3))*det + 0.5*(1.0-det);
      float stain = vnoise(vec2(u*2.1, y*0.07+p1*20.0))*det + 0.4*(1.0-det);
      vec3 wall = color*(0.9+0.5*nz)*(1.0-0.38*smoothstep(0.5,0.85,stain));
      if(st3<0.38 && !house){
        vec2 bp = vec2(u/0.44 + 0.5*floor(y/0.14), y/0.14); vec2 bf = fract(bp);
        float mortar = min(step(bf.x,0.07)+step(bf.y,0.13),1.0);
        wall = mix(wall, wall*0.5, mortar*det)*(0.88+0.25*hash(floor(bp))*det);
      }
      base = wall; float skip = 0.0;
      bool shop = street && !house && y<gf;
      if(shop){
        float bw = 4.6+3.0*hash(vec2(floor(u/9.0), p1*5.0));
        float cwi = floor(u/bw); float fr = fract(u/bw);
        float hs = hash(vec2(cwi, p1*13.0));
        float hs2 = hash(vec2(cwi*3.1, p1*17.0));
        base = wall*0.7; // cephe
        if(y<0.5) base = wall*0.45;
        if(y>0.5 && y<3.25 && fr>0.07 && fr<0.93){
          float mull = step(abs(fr-0.5)*bw, 0.06) + step(abs(fr-0.5)*bw, 0.0) ;
          float mull2 = step(abs(fr-0.25)*bw, 0.05)*step(hs,0.5) + step(abs(fr-0.75)*bw, 0.05)*step(hs,0.5);
          float tr = step(abs(y-2.55), 0.045);
          float edge = step(min(fr-0.07, 0.93-fr)*bw, 0.08) + step(y, 0.58) + step(3.18, y);
          if(hs>0.80){ // kepenk kapali
            base = vec3(0.16,0.17,0.19)*(0.7+0.4*step(fract(y/0.09),0.5)); skip=1.0;
          } else if(min(edge+mull+mull2+tr,1.0)>0.5){ base = vec3(0.07,0.075,0.085); skip=1.0; }
          else {
            vec3 sc = mix(vec3(1.0,0.78,0.5), vec3(0.72,0.88,1.0), hs2);
            if(hs>0.70) sc = vec3(1.0,0.42,0.30)*0.9;
            float shelf = 0.65+0.5*step(fract(y*1.7+hs), 0.12);
            float ceilg = 0.55+0.9*smoothstep(2.0,3.2,y);
            float dark = step(0.86, hs2);
            emit = sc*(0.32+0.25*vnoise(vec2(u*2.5,y*2.5)))*shelf*ceilg*(1.0-0.9*dark);
            base = vec3(0.02); em = 0.0; skip=1.0; sp = 0.6;
          }
        }
        if(y>3.35 && y<4.4 && fr>0.05 && fr<0.95){ // tabela
          float pi_ = floor(hash(vec2(cwi,1.0))*6.0);
          vec3 tc = pi_<1.0 ? vec3(0.9,0.1,0.08) : pi_<2.0 ? vec3(0.08,0.45,0.95) : pi_<3.0 ? vec3(1.0,0.7,0.08) : pi_<4.0 ? vec3(0.12,0.85,0.3) : pi_<5.0 ? vec3(0.85,0.15,0.7) : vec3(0.95,0.95,0.85);
          float gl = u*2.6; float lt = step(0.28, hash(vec2(floor(gl), cwi)))*step(fract(gl), 0.66)*step(abs(y-3.88), 0.27);
          base = vec3(0.025); emit = tc*(0.18+0.95*lt)*step(hs,0.9); skip=1.0;
        }
        if(fr<0.07 || fr>0.93){ base = wall*0.55; }
      } else {
        float yy = street ? y-gf : y-1.0;
        if(house) yy = y-0.35;
        if(yy>0.0 || !street){
          float fi = floor(yy/fh); float fy = fract(yy/fh);
          float ci = floor(u/cw);  float fx = fract(u/cw);
          if(yy<0.0){ fi=-1.0; fy=0.5; }
          if(fy<0.08 && yy>0.0) base = wall*1.45;                       // kat plagi
          float pc = fract(u/(cw*3.0));
          if(st4>0.45 && (pc<0.05||pc>0.97)) base = wall*1.3;           // pilastr
          if(house && y<0.35) base = wall*0.5;
          bool doorc = house && ci==floor(1.0+3.0*hash(vec2(p1,1.0))) && fi<0.5;
          if(fy>0.13 && fy<0.19 && fx>0.15 && fx<0.85 && !doorc) base = wall*1.55; // denizlik
          if(fy>0.86 && fy<0.91 && fx>0.17 && fx<0.83) base = wall*0.85;          // lento
          bool inW = fx>0.2 && fx<0.8 && fy>0.19 && fy<0.86 && yy>0.0;
          if(doorc){ inW = fx>0.2 && fx<0.8 && yy<2.3; }
          if(inW){
            float ex = min(fx-0.2, 0.8-fx)*cw; float ey = min(fy-0.19, 0.86-fy)*fh;
            float ef = min(ex, ey);
            float mullion = step(abs(fx-0.5)*cw, 0.045);
            float transom = step(abs(fy-0.60)*fh, 0.04);
            if(ef<0.08 || ((mullion+transom)>0.5 && !doorc)){ base = vec3(0.34,0.34,0.36)*(0.7+0.5*hash(vec2(ci,fi))); skip=1.0; sp=0.7; }
            else {
              float h1 = hash(vec2(ci,fi)+p1*37.0); float h2 = hash(vec2(ci*1.7,fi*2.3)+p1*11.0+5.0); float h3 = hash(vec2(ci*2.9,fi*1.3)+p1*3.0);
              float lit = step(h1, 0.16+0.50*fract(p1*3.3));
              vec3 wc = mix(vec3(1.0,0.70,0.36), vec3(0.62,0.82,1.0), step(0.78,h2));
              float grad = 0.65+0.7*smoothstep(0.2,0.85,fy);
              float cur = step(0.55,h3)*step(min(fx-0.2,0.8-fx), 0.11);       // perde
              float blind = step(h3,0.14)*(0.35+0.65*step(fract(fy*26.0),0.55));
              vec3 curc = mix(vec3(0.9,0.45,0.25), vec3(0.4,0.55,0.8), h2)*0.55;
              vec3 inter = wc*grad*(1.0-cur)+curc*cur*0.8;
              inter *= (blind>0.0 ? blind : 1.0);
              if(h2>0.94) inter = vec3(0.35,0.5,1.0)*(0.5+0.5*sin(tm*9.0+h1*30.0))*0.9; // TV
              emit = inter*lit*(0.5+0.55*h2)*vec3(1.0,0.93,0.8);
              float inner = smoothstep(0.0, 0.25, ef);
              emit *= (0.55+0.45*inner);
              base = mix(vec3(0.012,0.018,0.028), wall*0.25, 0.25)*(1.0+flash*6.0)*(0.6+0.4*inner); skip=1.0; sp = 0.6;
              if(doorc){ base = vec3(0.10,0.07,0.05); emit = vec3(0.0); }
            }
          }
        }
      }
    }
  } else if(mat==13){ // tarla: islak sira cizgileri
    float row = abs(fract(vW.x/0.9)-0.5)*2.0;
    float nz = fbm(vW.xz*0.07);
    vec3 c1 = color*(0.7+0.6*nz); vec3 c2 = color*vec3(0.55,0.45,0.35)*(0.6+0.5*nz);
    base = mix(c1, c2, smoothstep(0.55,0.95,row));
    wt = 0.25+0.5*smoothstep(0.55,0.7,fbm(vW.xz*0.03+9.0)); g = 1.0;
  } else if(mat==14){ // banket / toprak
    base = color*(0.7+0.5*fbm(vW.xz*0.5)); wt = 0.5; g = 1.0;
  } else if(mat==15){ // yansiticili levha / delinator
    retro = 1.0;
  } else if(mat==11){ // hortum
    float ang = atan(vO.z, vO.x); float yy = vO.y;
    float sw = fbm(vec2(ang*9.0 + yy*0.045 - tm*2.4, yy*0.03 - tm*0.35));
    float sw2 = fbm(vec2(ang*24.0 - yy*0.12 - tm*3.5, yy*0.09));
    float stk = 0.5+0.5*sin(ang*26.0 + yy*0.06 - tm*7.0 + sw*6.0);
    base = color*(0.12+1.9*sw*sw+0.8*stk*sw)*(0.6+0.7*sw2);
    float rim = pow(1.0-max(dot(n,vd),0.0), 2.0);
    emit += (base*2.4 + vec3(0.05,0.055,0.07)*rim*(0.6+sw))*p1;
    float pf = step(0.994, hash(vec2(floor(tm*6.0), floor(yy*0.25)*7.0+floor(ang*40.0))));
    emit = vec3(1.0,0.45,0.12)*pf*0.7*step(0.55, sw)*(0.5+0.5*sin(tm*40.0));
    emit += flashCol*flash*0.55*(0.3+sw);
    em = 0.0; sp = 0.0;
  }
  // ---- aydinlatma ----
  vec3 amb = mix(vec3(0.020,0.022,0.032), vec3(0.060,0.066,0.090), n.y*0.5+0.5);
  amb += flashCol*flash*0.35*(n.y*0.5+0.55);
  vec3 lit = base*amb*expo;
  vec3 mk = normalize(vec3(-0.25,0.85,0.35));
  lit += base*vec3(0.035,0.04,0.06)*max(dot(n,mk),0.0)*expo*(1.0+flash*30.0);
  for(int i=0;i<8;i++){
    vec3 L = plPos[i].xyz - vW; float d = length(L); L/=max(d,0.001);
    float a = max(1.0-d/plPos[i].w, 0.0); a*=a;
    float nd = max(dot(n,L),0.0); nd = mix(nd, 0.65, 0.5*g);
    lit += base*plCol[i]*a*nd*expo;
    lit += plCol[i]*pow(max(dot(n,normalize(L+vd)),0.0),40.0)*sp*a*expo;
  }
  float hlI = 0.0;
  if(hlOn>0.0){
    vec3 Lv = vW - hlPos; float d = length(Lv); vec3 ld = Lv/max(d,0.001);
    float cc = dot(ld, normalize(hlDir));
    float s = smoothstep(0.78, 0.94, cc);
    float att = 1.0/(1.0 + d*d/(26.0*26.0)) + 0.18*exp(-d/110.0);
    float nd = max(dot(n,-ld),0.0); nd = mix(nd, 0.7, 0.55*g);
    hlI = hlOn*s*att;
    lit += base*hlCol*hlI*nd*expo*2.6;
  }
  if(retro>0.5){ emit += base*hlI*14.0*(0.3+0.7*pow(max(dot(n,vd),0.0),2.0)); }
  // islak yuzey: gokyuzu/sis yansimasi (fresnel) + lamba parlamasi
  if(wt>0.0){
    float fr = pow(1.0-max(dot(n,vd),0.0), 3.0);
    lit += (fogc*1.6 + flashCol*flash*0.8 + glow*0.4)*fr*wt*0.7*wet;
    if(reflOn>0.5){
      vec2 uv = gl_FragCoord.xy/res;
      float rp = (vnoise(vW.xz*2.5+vec2(tm*1.3,0.0))-0.5)*0.006;
      float pv = 0.006 + 0.010*(1.0-wt);
      vec3 rf = pow(texture(refl, uv+vec2(rp,rp*0.6)).rgb, vec3(2.2))*0.4
              + pow(texture(refl, uv+vec2(rp,rp*0.6+pv)).rgb, vec3(2.2))*0.2
              + pow(texture(refl, uv+vec2(rp,rp*0.6-pv)).rgb, vec3(2.2))*0.2
              + pow(texture(refl, uv+vec2(rp,rp*0.6+2.5*pv)).rgb, vec3(2.2))*0.1
              + pow(texture(refl, uv+vec2(rp,rp*0.6-2.5*pv)).rgb, vec3(2.2))*0.1;
      lit += rf*wt*wt*(0.10+0.65*fr)*wet;
    }
    for(int i=0;i<8;i++){
      vec3 L = plPos[i].xyz - vW; float d=length(L); L/=max(d,0.001);
      vec3 hv = normalize(L+vd); float a = max(1.0-d/(plPos[i].w*1.6),0.0);
      lit += plCol[i]*pow(max(dot(n,hv),0.0), 90.0)*a*wt*0.6*wet*expo;
    }
  }
  vec3 c = lit*clamp(1.0-em,0.0,1.0) + base*em + emit;
  float fo = min(1.0-exp(-dist*fogk), fogmax);
  c = mix(c, fogc, fo);
  o = vec4(pow(max(c,0.0), vec3(1.0/2.2)), alpha);
}
"""
VS2 = VS.replace("in vec3 in_pos; in vec3 in_norm;", "in vec3 in_pos; in vec3 in_norm; in vec2 in_uv; out vec2 vUV;").replace("vN=normalize(nmat*in_norm);", "vN=normalize(nmat*in_norm); vUV=in_uv;")
FS2 = (FS.replace("in vec3 vN;", "in vec2 vUV; uniform sampler2D tex; uniform int useTex; in vec3 vN;")
         .replace("vec3 base = color; vec3 emit", "vec3 base = color; if(useTex==1){ vec4 tc = texture(tex, vUV); base = pow(tc.rgb, vec3(2.2))*color; if(tc.a<0.5) discard; } vec3 emit"))

UNI = ["tm", "flash", "expo", "wet", "fogk", "fogmax", "hlOn", "hlCol", "hlPos", "hlDir", "skyHor", "skyZen", "glow", "flashCol", "eye", "fogc"]


class Engine:
    def __init__(self, W, H, samples=4):
        self.W, self.H = W, H
        self.ctx = moderngl.create_standalone_context(backend="egl")
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.prog2 = self.ctx.program(vertex_shader=VS2, fragment_shader=FS2)
        self.shapes = {}; self.meshes = {}; self.mesh_vbos = {}
        for name, data in (("box", _box()), ("rbox", _rbox()), ("sphere", _sphere()), ("cyl", _cyl()), ("torus", _torus())):
            vbo = self.ctx.buffer(data.tobytes())
            self.shapes[name] = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f", "in_pos", "in_norm")])
        self.msaa = self.ctx.framebuffer(self.ctx.renderbuffer((W, H), samples=samples),
                                         self.ctx.depth_renderbuffer((W, H), samples=samples))
        self.out = self.ctx.framebuffer(self.ctx.renderbuffer((W, H)))
        self.RW, self.RH = W // 2, H // 2
        self.rtex = self.ctx.texture((self.RW, self.RH), 3); self.rtex.filter = (moderngl.LINEAR, moderngl.LINEAR); self.rtex.repeat_x = False; self.rtex.repeat_y = False
        self.rfbo = self.ctx.framebuffer([self.rtex], self.ctx.depth_renderbuffer((self.RW, self.RH)))
        self.reflecting = False; self.reflOn = 0.0
        self.Rm = np.diag([1.0, -1.0, 1.0, 1.0])
        self.U = dict(tm=0.0, flash=0.0, expo=1.0, wet=1.0, fogk=1 / 200.0, fogmax=0.97, hlOn=0.0, hlCol=(1.0, 0.93, 0.78),
                      hlPos=(0, 1, 0), hlDir=(0, 0, -1), skyHor=(0.03, 0.04, 0.05), skyZen=(0.008, 0.01, 0.014),
                      glow=(0.0, 0.0, 0.0), flashCol=(0.55, 0.62, 0.85), fogc=(0.02, 0.025, 0.035))
        self.pl = np.zeros((8, 4), "f4"); self.pl[:, 3] = 1.0; self.plc = np.zeros((8, 3), "f4")
        self.VP = np.eye(4); self.eye = np.zeros(3)

    def set_lights(self, pos_rad, cols):
        n = min(8, len(pos_rad))
        self.pl[:] = 0; self.pl[:, 3] = 1.0; self.plc[:] = 0
        for i in range(n):
            self.pl[i] = pos_rad[i]; self.plc[i] = cols[i]

    def _push_globals(self):
        for p in (self.prog, self.prog2):
            for k, v in self.U.items():
                p[k].value = v if not isinstance(v, np.ndarray) else tuple(v)
            p["eye"].value = tuple(self.eye)
            p["res"].value = (float(self.W), float(self.H)); p["reflOn"].value = float(self.reflOn)
            p["refl"].value = 2
            p["plPos"].write(self.pl.tobytes()); p["plCol"].write(self.plc.tobytes())

    def add_mesh(self, key, parts, M0=None):
        out = []; vbos = []
        M0 = np.eye(4) if M0 is None else np.asarray(M0, float)
        for p in parts:
            v = (M0[:3, :3] @ p["v"].T).T + M0[:3, 3]
            nm = np.linalg.inv(M0[:3, :3]).T
            n = (nm @ p["n"].T).T; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            data = np.concatenate([v, n, p["uv"]], axis=1).astype("f4")
            vbo = self.ctx.buffer(data.tobytes())
            vao = self.ctx.vertex_array(self.prog2, [(vbo, "3f 3f 2f", "in_pos", "in_norm", "in_uv")])
            tex = None
            if p["tex"] is not None:
                im = p["tex"].convert("RGBA").transpose(Image.FLIP_TOP_BOTTOM)
                tex = self.ctx.texture(im.size, 4, im.tobytes()); tex.build_mipmaps(); tex.anisotropy = 4.0
                tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            out.append((vao, None, tex, p["col"])); vbos.append(vbo)
        self.meshes[key] = out; self.mesh_vbos[key] = vbos

    def update_mesh(self, key, i, v, n, uv):
        self.mesh_vbos[key][i].write(np.concatenate([v, n, uv], axis=1).astype("f4").tobytes())

    def draw_mesh(self, key, M, tint=(1, 1, 1), spec=0.12, mat=0, emissive=0.0, p1=0.5, alpha=1.0, ccw=True, cull=True, cast=None, fm=None, fk=None):
        M = np.asarray(M, float)
        for vao, _, tex, col in self.meshes[key]:
            p = self.prog2
            MV = (self.VP @ self.Rm @ M) if self.reflecting else (self.VP @ M)
            p["mvp"].write(np.ascontiguousarray(MV.T, dtype="f4").tobytes())
            p["model"].write(np.ascontiguousarray(M.T, dtype="f4").tobytes())
            p["nmat"].write(np.ascontiguousarray(np.linalg.inv(M[:3, :3]), dtype="f4").tobytes())
            c = np.array(col[:3]) ** 2.2 if tex is None else np.ones(3)
            p["color"].value = tuple(c * np.array(tint)); p["emissive"].value = float(emissive); p["alpha"].value = float(alpha)
            p["mat"].value = int(mat); p["spec"].value = float(spec); p["p1"].value = float(p1)
            p["fogmax"].value = self.U["fogmax"] if fm is None else fm; p["fogk"].value = self.U["fogk"] if fk is None else fk
            if tex is not None:
                tex.use(location=1); p["tex"].value = 1; p["useTex"].value = 1
            else:
                p["useTex"].value = 0
            if alpha < 1.0: self.ctx.enable(moderngl.BLEND); self.ctx.depth_mask = False
            if not cull: self.ctx.disable(moderngl.CULL_FACE)
            ff = ccw if not self.reflecting else (not ccw)
            self.ctx.front_face = "ccw" if ff else "cw"
            vao.render()
            self.ctx.front_face = "ccw" if self.reflecting else "cw"
            if not cull: self.ctx.enable(moderngl.CULL_FACE)
            if alpha < 1.0: self.ctx.disable(moderngl.BLEND); self.ctx.depth_mask = True

    def _view(self, eye, target, fov, up, near, far):
        V = lookat(eye, target, up)
        self.VP = persp(fov, self.W / self.H, near, far) @ V
        self.eye = np.array(eye, float); self.V = V

    def begin_reflect(self, eye, target, fov, up=(0, 1, 0), near=0.4, far=9000.0):
        self.rfbo.use(); self.ctx.viewport = (0, 0, self.RW, self.RH)
        self.ctx.clear(*self.U["fogc"], 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.cull_face = "back"; self.ctx.front_face = "ccw"
        self.reflecting = True; self.reflOn = 0.0
        self._view(eye, target, fov, up, near, far)
        self._push_globals()

    def begin(self, eye, target, fov, up=(0, 1, 0), near=0.4, far=9000.0, use_refl=True):
        self.reflecting = False
        self.msaa.use()
        self.ctx.viewport = (0, 0, self.W, self.H)
        self.ctx.clear(*self.U["fogc"], 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.cull_face = "back"; self.ctx.front_face = "cw"
        self._view(eye, target, fov, up, near, far)
        self.reflOn = 1.0 if use_refl else 0.0
        self.rtex.use(location=2)
        self._push_globals()

    def draw(self, shape, M, color, emissive=0.0, alpha=1.0, depth_write=True, mat=0, spec=0.15, p1=0.5, cull=True, cast=None, fm=None, fk=None):
        M = np.asarray(M, float)
        if shape == "box" and alpha >= 1.0 and emissive < 0.99 and mat == 0:
            shape = "rbox"
        p = self.prog
        MV = (self.VP @ self.Rm @ M) if self.reflecting else (self.VP @ M)
        p["mvp"].write(np.ascontiguousarray(MV.T, dtype="f4").tobytes())
        p["model"].write(np.ascontiguousarray(M.T, dtype="f4").tobytes())
        p["nmat"].write(np.ascontiguousarray(np.linalg.inv(M[:3, :3]), dtype="f4").tobytes())
        p["color"].value = tuple(srgb(color)); p["emissive"].value = float(emissive); p["alpha"].value = float(alpha)
        p["mat"].value = int(mat); p["spec"].value = float(spec); p["p1"].value = float(p1)
        p["fogmax"].value = self.U["fogmax"] if fm is None else fm; p["fogk"].value = self.U["fogk"] if fk is None else fk
        if alpha < 1.0: self.ctx.enable(moderngl.BLEND)
        if not cull: self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.depth_mask = depth_write and alpha >= 1.0
        self.shapes[shape].render()
        self.ctx.depth_mask = True
        if not cull: self.ctx.enable(moderngl.CULL_FACE)
        if alpha < 1.0: self.ctx.disable(moderngl.BLEND)

    def end(self):
        self.ctx.copy_framebuffer(self.out, self.msaa)
        raw = self.out.read(components=3, alignment=1)
        return np.frombuffer(raw, dtype=np.uint8).reshape(self.H, self.W, 3)[::-1]

    def project(self, pt):
        v = self.VP @ np.array([pt[0], pt[1], pt[2], 1.0])
        if v[3] <= 0.05: return None
        x, y = v[0] / v[3], v[1] / v[3]
        return ((x + 1) * 0.5 * self.W, (1 - (y + 1) * 0.5) * self.H, v[3])
