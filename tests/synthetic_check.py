import numpy as np, pandas as pd
rng=np.random.default_rng(1)
npx=3000; years=np.arange(2005,2026)
px=pd.DataFrame({"grow":rng.integers(4000,5000,npx),"gcol":rng.integers(10000,12000,npx)}).drop_duplicates()
px["region_id"]=["R%02d"%(i%30) for i in range(len(px))]
sites=[]; fr=[]
for i in range(400):
    g="data_center" if i<150 else "warehouse"; cy=rng.integers(2008,2023); sid=f"S{i}"
    sites.append((sid,g,cy))
    for p in rng.choice(len(px),2,replace=False):
        fr.append((sid,px.region_id.iloc[p],px.grow.iloc[p],px.gcol.iloc[p],rng.uniform(0.02,0.5)))
fr=pd.DataFrame(fr,columns=["site_id","region_id","grow","gcol","frac"]); dates=pd.DataFrame(sites,columns=["site_id","group","construction_year"])
rows=[]
ry={ (r,y): rng.normal(0,1) for r in px.region_id.unique() for y in years}
pfe=dict(zip(zip(px.grow,px.gcol),rng.normal(25,2,len(px))))
frd=fr.merge(dates,on="site_id")
for y in years:
    eff=np.zeros(len(px)); key=list(zip(px.grow,px.gcol)); pos={k:i for i,k in enumerate(key)}
    for r in frd.itertuples():
        k=y-r.construction_year
        if r.group=="data_center" and k>=2: eff[pos[(r.grow,r.gcol)]]+=3*r.frac
        if k>=0: eff[pos[(r.grow,r.gcol)]]+=1*r.frac
    v=np.array([pfe[k] for k in key])+np.array([ry[(r,y)] for r in px.region_id])+eff+rng.normal(0,0.5,len(px))
    d=px.copy(); d["year"]=y
    for b in ["aqua_night","aqua_day","terra_night","terra_day"]: d[b]=v; d["n_"+b]=5
    rows.append(d)
pd.concat(rows).to_csv("data/modis/modis_pixel_panel.csv.gz",index=False,compression="gzip"); fr.to_csv("data/modis/modis_footprint_fractions.csv",index=False); dates.to_csv("data/processed/site_dates.csv",index=False)
