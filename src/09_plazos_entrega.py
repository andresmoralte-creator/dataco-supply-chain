import pandas as pd, numpy as np
df=pd.read_parquet("data/processed/clean.parquet"); df=df[df["Delivery Status"]!="Shipping canceled"]
tr=df[df.od<"2017-01-01"]; te=df[(df.od>="2017-04-01")&(df.od<"2017-10-01")]
for m in ["Same Day","First Class","Second Class","Standard Class"]:
    a=tr[tr["Shipping Mode"]==m]["Days for shipping (real)"]; b=te[te["Shipping Mode"]==m]["Days for shipping (real)"]
    print(m, "sched",tr[tr["Shipping Mode"]==m]["Days for shipment (scheduled)"].iloc[0], {k:(round((a<=k).mean(),3),round((b<=k).mean(),3)) for k in range(0,7)}, "mean",round(a.mean(),2))
# overall on-time currently vs proposed (promise: SameDay 0 before 12 /1 after, First 2, Second 5?, Standard 5?)
def ontime(d,prom): return (d["Days for shipping (real)"]<=prom).mean()
te=te.assign(h=te.od.dt.hour)
for name,pm in {"actual":None,"p80":{"First Class":2,"Second Class":5,"Standard Class":5},"p100":{"First Class":2,"Second Class":6,"Standard Class":6}}.items():
    if pm is None: prom=te["Days for shipment (scheduled)"]
    else:
        prom=te["Shipping Mode"].map(pm).astype(float); s=te["Shipping Mode"]=="Same Day"; prom[s]=np.where(te.h[s]>=12,1,0)
    print(name, round(ontime(te,prom),4))
print(te["Shipping Mode"].value_counts(normalize=True).round(3))
