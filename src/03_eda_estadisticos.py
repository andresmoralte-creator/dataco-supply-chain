import pandas as pd, numpy as np
from scipy import stats
df=pd.read_parquet("data/processed/clean.parquet")
num=["Days for shipping (real)","Days for shipment (scheduled)","Order Item Quantity","Product Price","Order Item Discount Rate","Order Item Discount","Sales","Order Item Total","Order Profit Per Order","Order Item Profit Ratio"]
t=df[num].describe(percentiles=[.05,.25,.5,.75,.95]).T
t["skew"]=df[num].skew(); t["kurt"]=df[num].kurt()
print(t.round(2).to_string())
# IQR outliers
for c in num:
    q1,q3=df[c].quantile([.25,.75]); i=q3-q1; o=((df[c]<q1-1.5*i)|(df[c]>q3+1.5*i)).mean()
    print(c, round(o*100,2))
# correlations
print(df[num].corr(method="spearman").round(2).to_string())
# chi2 / cramers V on non-canceled
nc=df[df["Delivery Status"]!="Shipping canceled"].copy()
nc["mes"]=nc.od.dt.month; nc["dow"]=nc.od.dt.dayofweek; nc["hora"]=nc.od.dt.hour
def cv(x,y):
    ct=pd.crosstab(x,y); chi2,p,dof,_=stats.chi2_contingency(ct); n=ct.values.sum(); r,k=ct.shape
    return chi2,p,dof,np.sqrt(chi2/(n*(min(r,k)-1)))
for c in ["Shipping Mode","Market","Order Region","Category Name","Department Name","Customer Segment","Type","mes","dow","hora","Order Country"]:
    chi2,p,dof,v=cv(nc[c],nc.Late_delivery_risk); print(f"{c}: chi2={chi2:.1f} dof={dof} p={p:.3g} V={v:.3f}")
# order-level: do lines in same order share late flag?
g=nc.groupby("Order Id").Late_delivery_risk.agg(["nunique","size"]); print("orders multi-line",(g["size"]>1).mean(), "with mixed flags", (g["nunique"]>1).mean())
g2=nc.groupby("Order Id")["Shipping Mode"].nunique(); print("mixed mode", (g2>1).mean())
# normality profit
x=df["Order Profit Per Order"]; print("shapiro(5000)",stats.shapiro(x.sample(5000,random_state=0))); print("KS",stats.kstest((x-x.mean())/x.std(),"norm"))
print("log sales skew",np.log(df.Sales).skew())
# outlier: losses
loss=df[df["Order Profit Per Order"]< -500]; print("n<-500",len(loss), loss["Category Name"].value_counts().head(5).to_dict(), loss["Order Item Discount Rate"].mean(), df["Order Item Discount Rate"].mean())
print(df.groupby(df["Order Profit Per Order"]<0)[["Order Item Discount Rate","Product Price","Order Item Quantity"]].mean())
# Order profit ratio distribution of negatives
print(df["Order Item Profit Ratio"].round(2).value_counts().head(15))
# price extreme
print(df[df["Product Price"]>1000]["Product Name"].value_counts())
# status vs delivery
print(pd.crosstab(df["Order Status"],df["Delivery Status"]))
print(df["Order Status"].value_counts())
