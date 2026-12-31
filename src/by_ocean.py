"""Model 1 and the blend, ocean by ocean, 2016-2025 (exploratory, no rule). Run: python src/by_ocean.py <weather folder>"""
import sys, numpy as np, pandas as pd, joblib, warnings
warnings.filterwarnings("ignore")
import sys; here="/".join(__file__.split("/")[:-1]); folder=sys.argv[1]; sys.argv=["x",folder]; __file__=here+"/final.py"
src=open(__file__).read(); exec(src[:src.index("# the inputs, built by the same lines")])
tr=open(f"{ROOT}/src/train.py").read(); exec(tr[tr.index("def neighbours(a):"):tr.index("def sample(mask_days")])
M=joblib.load(f"{ROOT}/model1.joblib"); B=joblib.load(f"{ROOT}/blend_net.joblib")
lat=-40+5*J+2.5; lon=-180+5*I+2.5
# Atlantic / East Pacific border follows Central America
border=np.where(lat>17,-100,np.where(lat>8,-85,-70))
ocean=np.full(NS,'',object)
north=lat>0
ocean[north&(lon<border)&(lon>=-180)]='East/Central Pacific'
ocean[north&(lon>=border)&(lon<20)]='Atlantic'
ocean[north&(lon>=20)&(lon<100)]='North Indian'
ocean[north&(lon>=100)]='West Pacific'
ocean[~north&(lon>=20)&(lon<135)]='South Indian'
ocean[~north&((lon>=135)|(lon<-70))]='South Pacific'
ocean[~north&(lon>=-70)&(lon<20)]='South Atlantic'
test=days>='2016-01-01'
td,ts=np.nonzero(np.broadcast_to(np.asarray(test)[:,None],(len(days),NS)))
block=pd.factorize(days[td].strftime('%Y-%m'))[0]; n=block.max()+1
pick=np.random.default_rng(0).integers(0,n,(5000,n))
first=days.get_loc(pd.Timestamp('2016-01-01'))
sq={(j,i):k for k,(j,i) in enumerate(cells)}
storms=f[(f.ISO_TIME>='2016-01-06')&(f.ISO_TIME<=days[-1])]
for h,name in ((48,'48 hours'),(120,'5 days')):
    clim=usual(labels(h),list(range(1980,2016)))
    X=table(td,ts,clim); p=M[h]['model'].predict_proba(X)[:,1]
    q=0.5*p+0.5*B[h]['net'].predict_proba(np.nan_to_num((X-B[h]['mean'])/B[h]['std']).astype('float32'))[:,1]; del X
    o=labels(h)[:,J,I][td,ts].astype('float64'); b=clim[td,ts].astype('float64')
    print('\n'+name)
    A=p.reshape(-1,NS); C=q.reshape(-1,NS); U=b.reshape(-1,NS)
    back=1 if h==48 else 4
    for reg in ['Atlantic','East/Central Pacific','West Pacific','North Indian','South Indian','South Pacific','South Atlantic']:
        k=ocean[ts]==reg
        bb=((b[k]-o[k])**2).mean()
        d=np.bincount(block[k],(q[k]-o[k])**2-(p[k]-o[k])**2,minlength=n); c=np.bincount(block[k],minlength=n)
        lo,hi=np.percentile(d[pick].sum(1)/c[pick].sum(1),[2.5,97.5])
        hit=[0,0,0]; total=0
        for r in storms.itertuples():
            s=sq.get((int(np.floor((r.LAT+40)/5)),int(np.floor((r.LON+180)/5))%NX))
            if s is None or ocean[s]!=reg: continue
            day=days.get_loc((r.ISO_TIME-pd.Timedelta(seconds=1)).normalize())-first-back
            total+=1
            for m,Q in enumerate((U,A,C)): hit[m]+=int((Q[day]>Q[day,s]).sum()<34)
        print(f"{reg:22s} vs usual: model {1-((p[k]-o[k])**2).mean()/bb:+.1%}, blend {1-((q[k]-o[k])**2).mean()/bb:+.1%} | blend-model range {lo:+.7f} to {hi:+.7f} | flagged usual/model/blend {hit} of {total} | squares {(ocean==reg).sum()}")
