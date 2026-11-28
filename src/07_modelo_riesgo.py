import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, brier_score_loss, roc_curve
import lightgbm as lgb
df=pd.read_parquet("data/processed/clean.parquet")
df=df[(df["Delivery Status"]!="Shipping canceled")&(df.od<"2017-10-01")].copy()
df["hora"]=df.od.dt.hour; df["dow"]=df.od.dt.dayofweek; df["mes"]=df.od.dt.month
y=df.Late_delivery_risk.values
tr=(df.od<"2017-01-01").values; va=((df.od>="2017-01-01")&(df.od<"2017-04-01")).values; te=(df.od>="2017-04-01").values
print("sizes",tr.sum(),va.sum(),te.sum(), "late rates",y[tr].mean(),y[va].mean(),y[te].mean())
cat=["Shipping Mode","Market","Order Region","Customer Segment","Type","Department Name","Category Name","Order Country"]
numf=["Days for shipment (scheduled)","Order Item Quantity","Product Price","Order Item Discount Rate","hora","dow","mes"]
X=df[cat+numf].copy()
for c in cat: X[c]=X[c].astype("category")
res={}; preds={}
# rule
r=pd.Series(y[tr]).groupby(df["Shipping Mode"].values[tr]).mean(); preds["Regla modo"]=df["Shipping Mode"].map(r).values
# rule + cutoff (business rule)
sd=(df["Shipping Mode"]=="Same Day").values
pr=preds["Regla modo"].copy(); pr[sd]=(df.hora.values[sd]>=12).astype(float); preds["Regla modo + corte"]=pr
# LR
lrcat=["Shipping Mode","Market","Order Region","Customer Segment","Type","Department Name","hora","dow","mes"]
lrnum=["Order Item Quantity","Product Price","Order Item Discount Rate"]
ct=ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore"),lrcat),("n",StandardScaler(),lrnum)])
best=None
for C in [0.01,0.1,1.0]:
    m=Pipeline([("p",ct),("m",LogisticRegression(C=C,max_iter=2000))]).fit(df[lrcat+lrnum][tr].astype({c:str for c in lrcat}),y[tr])
    a=roc_auc_score(y[va],m.predict_proba(df[lrcat+lrnum][va].astype({c:str for c in lrcat}))[:,1]); print("LR C",C,round(a,4))
    if best is None or a>best[0]: best=(a,C,m)
lrm=best[2]; res["LR_C"]=best[1]
preds["Regresión logística"]=lrm.predict_proba(df[lrcat+lrnum].astype({c:str for c in lrcat}))[:,1]
# RF (ordinal codes)
Xo=X.copy()
for c in cat: Xo[c]=Xo[c].cat.codes
best=None
for md in [8,14,None]:
    for msl in [20,100]:
        m=RandomForestClassifier(n_estimators=300,max_depth=md,min_samples_leaf=msl,n_jobs=-1,random_state=42).fit(Xo[tr],y[tr])
        a=roc_auc_score(y[va],m.predict_proba(Xo[va])[:,1]); print("RF",md,msl,round(a,4))
        if best is None or a>best[0]: best=(a,(md,msl),m)
rfm=best[2]; res["RF_params"]=best[1]; preds["Random Forest"]=rfm.predict_proba(Xo)[:,1]
# LGB
best=None
for nl in [7,15]:
    for lr_ in [0.02,0.05]:
        m=lgb.LGBMClassifier(n_estimators=2000,learning_rate=lr_,num_leaves=nl,min_child_samples=200,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=42,verbose=-1)
        m.fit(X[tr],y[tr],eval_set=[(X[va],y[va])],eval_metric="binary_logloss",callbacks=[lgb.early_stopping(200,verbose=False)])
        a=roc_auc_score(y[va],m.predict_proba(X[va])[:,1]); print("LGB",nl,lr_,m.best_iteration_,round(a,4))
        if best is None or a>best[0]: best=(a,(nl,lr_,m.best_iteration_),m)
lgm=best[2]; res["LGB_params"]=best[1]; preds["LightGBM"]=lgm.predict_proba(X)[:,1]
# threshold choose on val maximizing F1 for each model
out=[]
for k,p in preds.items():
    fpr,tpr,thr=roc_curve(y[va],p[va]); th=float(thr[np.argmax(tpr-fpr)]); th=min(max(th,0.0),1.0)
    pt=p[te]; yt=y[te]; yh=pt>=th
    out.append(dict(modelo=k,auc_val=roc_auc_score(y[va],p[va]),auc=roc_auc_score(yt,pt),umbral=th,acc=accuracy_score(yt,yh),prec=precision_score(yt,yh),rec=recall_score(yt,yh),f1=f1_score(yt,yh),brier=brier_score_loss(yt,np.clip(pt,0,1))))
out=pd.DataFrame(out); print(out.round(4).to_string())
# bootstrap by order on test
oid=df["Order Id"].values[te]; uo=np.unique(oid); idx={o:np.where(oid==o)[0] for o in uo}
rng=np.random.default_rng(42); yt=y[te]
pairs=[("LightGBM","Regla modo"),("Regresión logística","Regla modo"),("Random Forest","Regla modo"),("LightGBM","Regla modo + corte"),("Random Forest","Regla modo + corte")]
B=1000; diffs={p:[] for p in pairs}; aucs={k:[] for k in preds}
order_arr=[idx[o] for o in uo]
for b in range(B):
    s=rng.integers(0,len(uo),len(uo)); ii=np.concatenate([order_arr[j] for j in s])
    for k in preds: aucs[k].append(roc_auc_score(yt[ii],preds[k][te][ii]))
    for a,c in pairs: diffs[(a,c)].append(aucs[a][-1]-aucs[c][-1])
ci={k:(np.percentile(v,2.5),np.percentile(v,97.5)) for k,v in aucs.items()}
dci={f"{a} - {c}":(np.mean(v),np.percentile(v,2.5),np.percentile(v,97.5),np.mean(np.array(v)<=0)) for (a,c),v in diffs.items()}
print("AUC CI",{k:tuple(round(x,4) for x in v) for k,v in ci.items()}); print("DIFF",{k:tuple(round(x,4) for x in v) for k,v in dci.items()})
# save
np.save("data/processed/preds.npy",{k:v for k,v in preds.items()},allow_pickle=True)
df[["Order Id","od","Shipping Mode","hora","Late_delivery_risk"]].assign(te=te,tr=tr,va=va).to_parquet("data/processed/clf_frame.parquet")
import pickle; pickle.dump(dict(out=out,ci=ci,dci=dci,res=res,lgm=lgm,lrm=lrm,X=X,te=te,tr=tr,va=va,y=y,lrcols=(lrcat,lrnum)),open("data/processed/clf.pkl","wb"))
