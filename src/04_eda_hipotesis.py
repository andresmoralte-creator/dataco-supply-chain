import pandas as pd, numpy as np, pickle
from scipy import stats
from sklearn.metrics import roc_auc_score
raw=pd.read_csv("data/raw/DataCoSupplyChainDataset.csv",encoding="latin-1",usecols=["Order Zipcode","Market","order date (DateOrders)","Customer Zipcode","Customer State"])
raw["y"]=pd.to_datetime(raw["order date (DateOrders)"]).dt.year
print(raw.groupby("Market")["Order Zipcode"].apply(lambda s: s.notna().mean()).round(3))
print(raw.groupby("y")["Order Zipcode"].apply(lambda s: s.isna().mean()).round(3))
df=pd.read_parquet("data/processed/clean.parquet")
nc=df[df["Delivery Status"]!="Shipping canceled"].copy()
print("rows: raw",len(df),"nc",len(nc),"nc<oct17",(nc.od<"2017-10-01").sum(), "forecast lines", ((df.od<"2017-10-01")&(~df["Order Status"].isin(["CANCELED","SUSPECTED_FRAUD"]))).sum())
# mode x market late rate
print((pd.crosstab(nc["Shipping Mode"],nc.Market,values=nc.Late_delivery_risk,aggfunc="mean")*100).round(1))
# cluster bootstrap helpers
rng=np.random.default_rng(1)
oids=nc["Order Id"].values; uo,inv=np.unique(oids,return_inverse=True)
order_idx=pd.Series(np.arange(len(nc))).groupby(inv).apply(np.array).values
def cv(x,y):
    ct=pd.crosstab(x,y); chi2=stats.chi2_contingency(ct)[0]; n=ct.values.sum(); return np.sqrt(chi2/(n*(min(ct.shape)-1)))
B=200; vm=[];vk=[]
xm=nc["Shipping Mode"].values; xk=nc.Market.values; yy=nc.Late_delivery_risk.values
for b in range(B):
    s=rng.integers(0,len(uo),len(uo)); ii=np.concatenate(order_idx[s])
    vm.append(cv(xm[ii],yy[ii])); vk.append(cv(xk[ii],yy[ii]))
print("V mode",cv(xm,yy),np.percentile(vm,[2.5,97.5])); print("V market",cv(xk,yy),np.percentile(vk,[2.5,97.5]))
# market max-min diff
r=nc.groupby("Market").Late_delivery_risk.mean(); print(r)
# H3 discount loss vs not (line level, bootstrap)
loss=(df["Order Profit Per Order"]<0).values; d=df["Order Item Discount Rate"].values
diff=d[loss].mean()-d[~loss].mean(); bs=[]
for b in range(1000):
    i=rng.integers(0,len(d),len(d)); bs.append(d[i][loss[i]].mean()-d[i][~loss[i]].mean())
print("disc diff",diff*100,np.percentile(bs,[2.5,97.5])*100, stats.mannwhitneyu(d[loss],d[~loss]).pvalue)
# point biserial discount vs loss
print("r_pb",stats.pointbiserialr(loss.astype(int),d))
# loss share by discount tier CI
# AUC diff rule+cutoff - rule on test, bootstrap by order
P=pickle.load(open("data/processed/clf.pkl","rb")); preds=np.load("data/processed/preds.npy",allow_pickle=True).item()
f=pd.read_parquet("data/processed/clf_frame.parquet"); te=f.te.values; y=f.Late_delivery_risk.values[te]
a=preds["Regla modo + corte"][te]; b_=preds["Regla modo"][te]; o=f["Order Id"].values[te]; uo2,inv2=np.unique(o,return_inverse=True)
oi=pd.Series(np.arange(len(o))).groupby(inv2).apply(np.array).values; dd=[]
for k in range(1000):
    s=rng.integers(0,len(uo2),len(uo2)); ii=np.concatenate(oi[s]); dd.append(roc_auc_score(y[ii],a[ii])-roc_auc_score(y[ii],b_[ii]))
print("cut-rule",roc_auc_score(y,a)-roc_auc_score(y,b_),np.percentile(dd,[2.5,97.5]))
# cutoff holds in test?
t=f[te & (f["Shipping Mode"]=="Same Day")]; print("SD test", pd.crosstab(t.hora>=12,t.Late_delivery_risk))
