"""Rebuild bootstrap samples #157 (block 15, rec 7) and #146 (block 14, rec 6) of GJR_TGT_AR1 in the original environment (numpy 1.26 / scipy 1.15).
For every split compute F(sigma) twice: program's FFT tables, and an accurate direct sum over the same density grid (all terms positive, no cancellation)."""
import os, sys, math, json, numpy as np, time
if not hasattr(np,"trapz"): np.trapz=np.trapezoid
C=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,C+"/duet_stein_app"); sys.path.insert(0,C+"/duet_stein_app/duet_lib")
import lev_lib2 as L, i12_gpd as G
SIG=L.SIG; nm="GJR_TGT_AR1"; vk,ik="gjr_ar1",4; H=G.H; GRID=G.GRID; t0=time.time()
fs=json.load(open(f"{C}/lev_blocks/fit_{nm}.json")); MAIN=2026122031; BS=np.random.SeedSequence([MAIN,1]).spawn(60); JT=np.random.SeedSequence([MAIN,3]).spawn(60); th0=np.array(fs["th0"]); par0=fs["par0"]; N=fs["n"]
def direct(dens,y,s):
    out=np.empty(len(y))
    for i,v in enumerate(y):
        a=np.searchsorted(GRID,v-10*s); b=np.searchsorted(GRID,v+10*s); x=GRID[a:b]; d=dens[a:b]; m=d.max(); lw=-.5*((v-x)/s)**2+np.log(np.maximum(d,1e-320)); lw-=lw.max(); w=np.exp(lw); out[i]=-(w*(v-x)).sum()/w.sum()/s**2
    return out
def run(z,q,base,rng,M=5):
    """returns (F_program, F_accurate) averaged over M splits, consuming rng as the program does"""
    A1,A2=[],[]
    for m in range(M):
        n=len(z); perm=rng.permutation(n); a,bb,e=np.array_split(perm,3); Aa,Bh,E=z[a],z[bb],z[e]; dA,_,gA=G.spliced_density(Aa); dB,_,gB=G.spliced_density(Bh); lo,hi=np.quantile(np.concatenate([Aa,Bh]),[.05,.95]); f1,f2=[],[]
        for s in SIG:
            y=E+s*rng.standard_normal(len(E)); sq=q(y,s); tail=(y<lo)|(y>hi)
            dc=(sq[~tail]-G.kde_score(y[~tail],Aa,s))*(sq[~tail]-G.kde_score(y[~tail],Bh,s)); fc=(~tail).mean()*G.mom(dc,rng); yt=y[tail]
            tA=np.interp(yt,GRID,G.smoothed_score_table(dA,s)); tB=np.interp(yt,GRID,G.smoothed_score_table(dB,s)); d=(sq[tail]-tA)*(sq[tail]-tB)
            eA,eB,eq=direct(dA,yt,s),direct(dB,yt,s),direct(base,yt,s); de=(eq-eA)*(eq-eB); f1.append(fc+d.sum()/len(y)); f2.append(fc+de.sum()/len(y)); k=int(np.argmax(np.abs(d-de)))
            if abs(d[k]-de[k])>50: print("   split",m,"sigma",s,"y %.2f"%yt[k],"program: model %.2f A %.2f B %.2f prod %.1f | accurate: model %.2f A %.2f B %.2f prod %.2f"%(sq[tail][k],tA[k],tB[k],d[k],eq[k],eA[k],eB[k],de[k]),"xi/scale left A %.2f %.2f B %.2f %.2f"%(gA["xi_left"],gA["scale_left"],gB["xi_left"],gB["scale_left"]))
        A1.append(f1); A2.append(f2)
    return np.mean(A1,0),np.mean(A2,0)
def replay(x,rng,M=5):
    n=len(x)
    for _ in range(M):
        perm=rng.permutation(n); a,bb,e=np.array_split(perm,3); Aa,Bh,E=x[a],x[bb],x[e]; lo,hi=np.quantile(np.concatenate([Aa,Bh]),[.05,.95])
        for s in SIG:
            y=E+s*rng.standard_normal(len(E)); m=int(((y>=lo)&(y<=hi)).sum())
            if m>=10: rng.permutation(m)
for b,i0 in ((15,7),(14,6)):
    blk=json.load(open(f"{C}/lev_blocks/{nm}_b{b:02d}.json"))["recs"]; rr=np.random.default_rng(BS[40+b]); jr=np.random.default_rng(JT[40+b])
    for i in range(i0+1):
        xs=L.simulate(par0,N,ik,rr); th,p,z,ok=L.fit(xs,vk,ik,list(th0))
        if p is None or not ok:
            th2,p2,z2,ok2=L.fit(xs,vk,ik,list(th0+0.1*jr.standard_normal(len(th0))))
            if p2 is not None and (p is None or ok2 or p2["nll"]<p["nll"]): th,p,z,ok=th2,p2,z2,ok2
        if i<i0: replay(z,rr)
    print("sample",b*10+i0,"nll %.6f stored %.6f conv %s"%(p["nll"],blk[i0]["nll"],ok),"z range %.2f %.2f"%(z.min(),z.max()),"pars",{k:round(v,3) for k,v in p.items() if isinstance(v,float)},"t %.0f"%(time.time()-t0),flush=True)
    base=np.exp(L.tgt_logpdf(GRID,p["pshape"],p["qL"],p["qR"])); f1,f2=run(z,L.qfn(ik,p),base,rr)
    print("  stored  ",np.round(blk[i0]["F"],4).tolist()); print("  program ",np.round(f1,4).tolist()); print("  accurate",np.round(f2,4).tolist(),flush=True)
