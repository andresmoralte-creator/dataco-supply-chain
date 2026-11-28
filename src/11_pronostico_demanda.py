import pandas as pd, numpy as np, warnings, pickle; warnings.filterwarnings("ignore")
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
import lightgbm as lgb
df=pd.read_parquet("data/processed/clean.parquet"); df=df[(df.od<"2017-10-01")&(~df["Order Status"].isin(["CANCELED","SUSPECTED_FRAUD"]))]
df["m"]=df.od.dt.to_period("M")
S=df.groupby(["Department Name","m"])["Order Item Quantity"].sum().unstack("Department Name").fillna(0)
S.index=S.index.to_timestamp(); print(S.shape); print(S.sum().astype(int).to_dict())
# ADF
adf={c:adfuller(S[c],autolag="AIC")[1] for c in S}; print("ADF p",{k:round(v,3) for k,v in adf.items()})
days=S.index.days_in_month.values
origins=list(range(24,31)); H=3
rows=[]
def fc_models(y,t0,dep,Sall):
    tr=y[:t0]; f={}
    f["Ingenuo"]=np.repeat(tr[-1],H)
    f["Ingenuo estacional"]=np.array([y[t0+h-12] for h in range(H)])
    f["Media móvil 3 meses"]=np.repeat(tr[-3:].mean(),H)
    # per-day rate * days (calendar adjusted mean of last 6)
    rate=(tr[-6:]/days[t0-6:t0]).mean(); f["Media diaria × días del mes"]=rate*days[t0:t0+H]
    try: f["ETS (suavizamiento simple)"]=SimpleExpSmoothing(tr,initialization_method="estimated").fit().forecast(H)
    except: f["ETS (suavizamiento simple)"]=np.repeat(np.nan,H)
    try: f["Holt-Winters estacional"]=ExponentialSmoothing(tr,trend=None,seasonal="add",seasonal_periods=12,initialization_method="estimated").fit().forecast(H)
    except Exception as e: f["Holt-Winters estacional"]=np.repeat(np.nan,H)
    try: f["SARIMA(1,0,0)(0,1,0)12"]=SARIMAX(tr,order=(1,0,0),seasonal_order=(0,1,0,12),trend="c").fit(disp=False).forecast(H)
    except: f["SARIMA(1,0,0)(0,1,0)12"]=np.repeat(np.nan,H)
    return f
# global LGB features
long=S.stack().rename("y").reset_index(); long.columns=["fecha","dep","y"]
long=long.sort_values(["dep","fecha"]); long["t"]=long.groupby("dep").cumcount()
for L in [1,2,3,12]: long[f"lag{L}"]=long.groupby("dep").y.shift(L)
long["mes"]=long.fecha.dt.month; long["dias"]=long.fecha.dt.days_in_month; long["depc"]=long.dep.astype("category").cat.codes
long["ma3"]=long.groupby("dep").y.transform(lambda s: s.shift(1).rolling(3).mean())
feats=["lag1","lag2","lag3","lag12","mes","dias","depc","ma3"]
for t0 in origins:
    for dep in S.columns:
        y=S[dep].values; f=fc_models(y,t0,dep,S)
        for k,v in f.items():
            for h in range(H): rows.append(dict(origen=t0,dep=dep,h=h+1,modelo=k,real=y[t0+h],pred=v[h]))
    # global LGB: recursive using direct one-step w/ known lags for h; do direct multi-horizon by shifting lags: simple approach — train separate model per h with lags shifted
    for h in range(1,H+1):
        d=long.copy()
        for L in [1,2,3]: d[f"lag{L}"]=d.groupby("dep").y.shift(L+h-1)
        d["ma3"]=d.groupby("dep").y.transform(lambda s: s.shift(h).rolling(3).mean())
        trn=d[(d.t<t0)&d.lag12.notna()&d.lag3.notna()]; tst=d[d.t==t0+h-1]
        m=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,num_leaves=7,min_child_samples=5,random_state=0,verbose=-1).fit(trn[feats],trn.y)
        for _,r in tst.iterrows(): rows.append(dict(origen=t0,dep=r.dep,h=h,modelo="LightGBM global",real=r.y,pred=float(m.predict(r[feats].to_frame().T.astype(float))[0])))
R=pd.DataFrame(rows)
def wape(g): return (g.real-g.pred).abs().sum()/g.real.sum()
tab=R.groupby("modelo").apply(wape).sort_values(); print(tab.round(4))
big=["Apparel","Fan Shop","Golf","Footwear"]; small=["Fitness","Outdoors"]
print(R[R.dep.isin(big)].groupby("modelo").apply(wape).round(4)); print(R[R.dep.isin(small)].groupby("modelo").apply(wape).round(4))
print(R.groupby(["modelo","h"]).apply(wape).unstack().round(4))
print(R.groupby(["modelo","dep"]).apply(wape).unstack().round(3))
pickle.dump(dict(R=R,S=S,adf=adf),open("data/processed/fc.pkl","wb"))
