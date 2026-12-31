import sys,json,subprocess,wave,numpy as np
sys.path.insert(0,'/home/claude/kodla-gorelim/generators')
from motor_units import UNITS
from faster_whisper import WhisperModel
m=WhisperModel("small",device="cpu",compute_type="int8")
pick={"su":42,"ucus":42,"titre":21,"krank":42,"piston":21,"benzin":42}; cut={"ucus":3.4,"yokus":2.95}
E={}
for i,(k,t,_) in enumerate(UNITS):
    f=f"alt/{k}_{pick[k]}.wav" if k in pick else f"u{i:02d}_{k}.wav"
    a=np.frombuffer(subprocess.run(["ffmpeg","-loglevel","error","-i",f,"-ac","1","-ar","44100","-f","f32le","-"],capture_output=True).stdout,np.float32).copy()
    if k in cut: a=a[:int(cut[k]*44100)]
    b=np.interp(np.arange(0,len(a)/44100,1/16000),np.arange(len(a))/44100,a).astype(np.float32)
    s,_i=m.transcribe(b,language="tr",word_timestamps=True,initial_prompt=None); W=[w for q in s for w in q.words]
    s0=max(0,W[0].start-.05); e=W[-1].end
    # son kelimeden sonra enerjinin dustugu yere kadar uzat
    w=441; r=np.sqrt(np.convolve(a*a,np.ones(w*3)/(w*3),"same"))[::w]; ref=np.percentile(r,95); j=int(e*100)
    while j<len(r)-1 and r[j]>.10*ref and j<e*100+35: j+=1
    e2=min(len(a)/44100,j/100+.10); x=a[int(s0*44100):int(e2*44100)]; n=int(.05*44100); x[-n:]*=np.linspace(1,0,n); x[:300]*=np.linspace(0,1,300)
    with wave.open(f"final/u{i:02d}_{k}.wav","wb") as o: o.setnchannels(1);o.setsampwidth(2);o.setframerate(44100);o.writeframes((np.clip(x/np.abs(x).max()*.9,-1,1)*32767).astype("<i2").tobytes())
    ch=[0];tm=[W[0].start]; 
    for q in W:
        L=len(q.word.strip()); ch+= [ch[-1]+.01, ch[-1]+L]; tm+=[q.start,q.end]
    ew=t.split(); c=np.cumsum([0]+[len(q) for q in ew]).astype(float)*ch[-1]/sum(len(q) for q in ew)
    st=np.maximum.accumulate(np.interp(c[:-1]+.35,ch,tm)-s0); E[k]=[round(max(0,float(v)-.03),3) for v in st]
    print(k,round(len(a)/44100,2),"->",round(len(x)/44100,2),"".join(q.word for q in W))
json.dump(E,open("final/edges.json","w"))
