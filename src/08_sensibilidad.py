import pandas as pd, numpy as np, pickle, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, accuracy_score, roc_curve
from sklearn.inspection import permutation_importance
P=pickle.load(open("data/processed/clf.pkl","rb")); X=P["X"].copy(); y=P["y"]; tr,va,te=P["tr"],P["va"],P["te"]
df=pd.read_parquet("data/processed/clean.parquet"); df=df[(df["Delivery Status"]!="Shipping canceled")&(df.od<"2017-10-01")].copy()
Xo=X.copy()
for c in Xo.columns:
    if str(Xo[c].dtype)=="category": Xo[c]=Xo[c].cat.codes
def rf(cols,trm=tr):
    m=RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=100,n_jobs=-1,random_state=42).fit(Xo.loc[trm,cols],y[trm])
    return m, roc_auc_score(y[te],m.predict_proba(Xo.loc[te,cols])[:,1])
allc=list(Xo.columns)
base,a0=rf(allc); print("base",a0)
out={"Modelo base (todas las variables)":a0}
out["Sin hora del pedido"]=rf([c for c in allc if c!="hora"])[1]
out["Sin modo de envío ni días programados"]=rf([c for c in allc if c not in ("Shipping Mode","Days for shipment (scheduled)")])[1]
out["Solo modo de envío y hora"]=rf(["Shipping Mode","hora"])[1]
tr16=tr&(df.od>="2016-01-01").values
out["Entrenamiento solo con 2016"]=rf(allc,tr16)[1]
print(out)
# order level
o=df.assign(hora=df.od.dt.hour,dow=df.od.dt.dayofweek,mes=df.od.dt.month)
g=o.groupby("Order Id").agg(od=("od","first"),y=("Late_delivery_risk","first"),mode=("Shipping Mode","first"),sched=("Days for shipment (scheduled)","first"),
  market=("Market","first"),region=("Order Region","first"),seg=("Customer Segment","first"),typ=("Type","first"),country=("Order Country","first"),
  hora=("hora","first"),dow=("dow","first"),mes=("mes","first"),nl=("Order Item Quantity","size"),qty=("Order Item Quantity","sum"),sales=("Sales","sum"),disc=("Order Item Discount Rate","mean"))
for c in ["mode","market","region","seg","typ","country"]: g[c]=g[c].astype("category").cat.codes
gtr=g.od<"2017-01-01"; gte=g.od>="2017-04-01"; cols=[c for c in g.columns if c not in ("od","y")]
m=RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=100,n_jobs=-1,random_state=42).fit(g.loc[gtr,cols],g.y[gtr])
out["Datos a nivel de pedido (no de línea)"]=roc_auc_score(g.y[gte],m.predict_proba(g.loc[gte,cols])[:,1]); print("order",out["Datos a nivel de pedido (no de línea)"], gtr.sum(), gte.sum())
# thresholds
p=base.predict_proba(Xo.loc[te,allc])[:,1]; thr=[]
for t in [0.3,0.45,0.6,0.75]:
    yh=p>=t; thr.append((t,precision_score(y[te],yh),recall_score(y[te],yh),accuracy_score(y[te],yh),yh.mean()))
print(thr)
# permutation importance (sample)
rng=np.random.default_rng(0); idx=np.where(te)[0]; s=rng.choice(idx,8000,replace=False)
pi=permutation_importance(base,Xo.iloc[s][allc],y[s],scoring="roc_auc",n_repeats=5,random_state=0,n_jobs=-1)
imp=pd.Series(pi.importances_mean,index=allc).sort_values(ascending=False); print(imp.round(4))
# ROC curves data
preds=np.load("data/processed/preds.npy",allow_pickle=True).item()
pickle.dump(dict(sens=out,thr=thr,imp=imp,preds=preds),open("data/processed/sens.pkl","wb"))
