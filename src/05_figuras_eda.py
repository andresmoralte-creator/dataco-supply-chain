import pandas as pd, numpy as np, pickle, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy import stats
O="figuras/"
B,OR,A,Y,MG,GR,VI,RD="#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4","#008300","#6250d6","#e34948"
T1,T2,G="#0b0b0b","#52514e","#e4e3df"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.edgecolor":"#bdbcb7","axes.labelcolor":T2,"xtick.color":T2,"ytick.color":T2,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":200,"axes.titlesize":9.5,"axes.titlecolor":T1})
TF=FuncFormatter(lambda v,p: f"{v:,.0f}".replace(","," "))
def N(x): return f"{int(round(x)):,}".replace(","," ")
def P(x,d=1): return f"{x*100:.{d}f}".replace(".",",")+" %"
def save(f,n): f.tight_layout(); f.savefig(O+n,bbox_inches="tight",facecolor="white"); plt.close(f)
def grid(ax,axis="y"): ax.grid(axis=axis,color=G,lw=0.8); ax.set_axisbelow(True)
df=pd.read_parquet("data/processed/clean.parquet")
# 1 histograms
cols=[("Product Price","Precio del producto (USD)"),("Sales","Ventas por línea (USD)"),("Order Profit Per Order","Beneficio por línea (USD)"),
      ("Order Item Discount Rate","Tasa de descuento"),("Order Item Quantity","Unidades por línea"),("Days for shipping (real)","Días reales de envío")]
f,axs=plt.subplots(2,3,figsize=(7.2,4.2))
for ax,(c,l) in zip(axs.flat,cols):
    x=df[c]
    if c=="Order Profit Per Order": x=x.clip(-600,600)
    if c in ("Order Item Quantity","Days for shipping (real)","Order Item Discount Rate"):
        v=x.value_counts().sort_index(); ax.bar(v.index,v.values,color=B,width=0.7 if c!="Order Item Discount Rate" else 0.009)
    else: ax.hist(x,bins=50,color=B,edgecolor="white",linewidth=0.3)
    ax.set_title(l); ax.yaxis.set_major_formatter(TF); grid(ax); ax.tick_params(labelsize=8)
axs[0,2].text(0.02,0.92,"recortado a ±600",transform=axs[0,2].transAxes,fontsize=7,color=T2)
save(f,"e01_histogramas.png")
# 2 categorical panel
es={"Late delivery":"Entrega tardía","Advance shipping":"Anticipada","Shipping on time":"A tiempo","Shipping canceled":"Cancelada"}
ms={"Standard Class":"Estándar","Second Class":"Segunda clase","First Class":"Primera clase","Same Day":"Mismo día"}
panels=[("Delivery Status","Estado de la entrega",es),("Shipping Mode","Modo de envío",ms),("Customer Segment","Segmento de cliente",{"Consumer":"Consumidor","Corporate":"Empresa","Home Office":"Oficina en casa"}),("Department Name","Departamento",None)]
f,axs=plt.subplots(2,2,figsize=(7.2,4.4))
for ax,(c,t,mp) in zip(axs.flat,panels):
    v=df[c].map(mp) if mp else df[c]; v=v.value_counts(normalize=True)
    if c=="Department Name": v=pd.concat([v.head(6),pd.Series({"Otros (5)":v.iloc[6:].sum()})])
    v=v[::-1]; bars=ax.barh(v.index,v.values*100,color=B,height=0.62)
    for b,val in zip(bars,v.values): ax.text(b.get_width()+0.8,b.get_y()+b.get_height()/2,P(val),va="center",fontsize=7.5,color=T1)
    ax.set_title(t); ax.set_xlim(0,max(v.values)*100*1.3); ax.tick_params(labelsize=8); ax.set_xlabel("% de líneas",fontsize=8); grid(ax,"x")
save(f,"e02_categoricas.png")
# 3 correlation heatmap (spearman)
nm={"Days for shipping (real)":"Días reales","Days for shipment (scheduled)":"Días programados","Order Item Quantity":"Cantidad","Product Price":"Precio","Order Item Discount Rate":"Tasa descuento","Order Item Discount":"Descuento (USD)","Sales":"Ventas","Order Item Total":"Total línea","Order Profit Per Order":"Beneficio","Order Item Profit Ratio":"Razón beneficio"}
C=df[list(nm)].corr(method="spearman").rename(index=nm,columns=nm)
f,ax=plt.subplots(figsize=(6.6,5.0)); im=ax.imshow(C.values,cmap="RdBu_r",vmin=-1,vmax=1)
ax.set_xticks(range(len(C)),C.columns,rotation=45,ha="right",fontsize=8); ax.set_yticks(range(len(C)),C.index,fontsize=8)
for i in range(len(C)):
    for j in range(len(C)):
        v=C.values[i,j]; ax.text(j,i,f"{v:.2f}".replace(".",",") if abs(v)>=0.005 else "0",ha="center",va="center",fontsize=7,color="white" if abs(v)>0.6 else T1)
ax.spines[:].set_visible(False); cb=f.colorbar(im,ax=ax,shrink=0.8); cb.set_label("ρ de Spearman",color=T2)
save(f,"e03_correlaciones.png")
# 4 same day by hour + late rate by hour by mode
nc=df[df["Delivery Status"]!="Shipping canceled"].copy(); nc["h"]=nc.od.dt.hour
f,ax=plt.subplots(figsize=(7.0,2.8))
for m,c,l in [("First Class",OR,"Primera clase"),("Second Class",Y,"Segunda clase"),("Same Day",VI,"Mismo día"),("Standard Class",B,"Estándar")]:
    s=nc[nc["Shipping Mode"]==m].groupby("h").Late_delivery_risk.mean()*100; ax.plot(s.index,s.values,color=c,lw=2,marker="o",ms=3,label=l)
ax.axvline(11.5,color=T2,ls="--",lw=1); ax.text(11.7,50,"12:00",color=T2,fontsize=8)
ax.set_xticks(range(0,24,2)); ax.set_xlabel("Hora del pedido"); ax.set_ylabel("% entrega tardía"); ax.set_ylim(-5,108); grid(ax)
ax.legend(ncol=4,fontsize=8,frameon=False,loc="upper center",bbox_to_anchor=(0.5,1.18))
save(f,"e04_retraso_hora.png")
# 5 market rotation stacked monthly lines
df["m"]=df.od.dt.to_period("M").dt.to_timestamp()
mk=df.groupby(["m","Market"]).size().unstack().fillna(0)
cols5=[("LATAM",B),("Europe",OR),("Pacific Asia",A),("USCA",Y),("Africa",MG)]
f,ax=plt.subplots(figsize=(7.0,2.9)); bottom=np.zeros(len(mk))
for c,col in cols5:
    ax.bar(mk.index,mk[c].values,bottom=bottom,width=25,color=col,label=c,edgecolor="white",linewidth=0.3); bottom+=mk[c].values
ax.yaxis.set_major_formatter(TF); ax.set_ylabel("Líneas de pedido"); grid(ax)
import matplotlib.dates as mdates; ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
ax.legend(ncol=5,fontsize=8,frameon=False,loc="upper center",bbox_to_anchor=(0.5,1.16))
save(f,"e05_mercado_mes.png")
# 6 boxplots
f,axs=plt.subplots(1,3,figsize=(7.2,2.8))
for ax,(c,l) in zip(axs,[("Product Price","Precio (USD)"),("Sales","Ventas por línea (USD)"),("Order Profit Per Order","Beneficio por línea (USD)")]):
    ax.boxplot(df[c],vert=True,widths=0.5,patch_artist=True,boxprops=dict(facecolor="#eaf2fc",color=B),medianprops=dict(color=OR,lw=1.5),whiskerprops=dict(color=B),capprops=dict(color=B),flierprops=dict(marker="o",ms=2,mfc=B,mec="none",alpha=0.25))
    ax.set_title(l); ax.set_xticks([]); ax.yaxis.set_major_formatter(TF); grid(ax)
save(f,"e06_boxplots.png")
# 7 QQ plot profit + log sales
f,axs=plt.subplots(1,2,figsize=(7.0,2.9))
for ax,(x,t) in zip(axs,[(df["Order Profit Per Order"].sample(4000,random_state=1),"Beneficio por línea"),(np.log(df["Sales"].sample(4000,random_state=1)),"Logaritmo de las ventas")]):
    (osm,osr),(sl,ic,r)=stats.probplot(x,dist="norm"); ax.scatter(osm,osr,s=4,color=B,alpha=0.5); ax.plot(osm,sl*osm+ic,color=OR,lw=1.5)
    ax.set_title(t); ax.set_xlabel("Cuantiles teóricos (normal)"); ax.set_ylabel("Cuantiles observados"); grid(ax,"both")
save(f,"e07_qq.png")
# 8 demand by department
FC=pickle.load(open("data/processed/fc.pkl","rb")); S=FC["S"]
f,axs=plt.subplots(1,2,figsize=(7.2,2.8),gridspec_kw={"width_ratios":[1.4,1]})
for c,col in [("Fan Shop",B),("Golf",OR),("Apparel",A),("Footwear",Y)]: axs[0].plot(S.index,S[c],color=col,lw=1.8,label=c)
for c,col in [("Outdoors",MG),("Fitness",VI)]: axs[1].plot(S.index,S[c],color=col,lw=1.8,label=c)
for ax,t in zip(axs,["Departamentos grandes","Departamentos pequeños"]):
    ax.set_title(t); ax.yaxis.set_major_formatter(TF); grid(ax); ax.legend(fontsize=7.5,frameon=False,ncol=2,loc="lower left"); ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y")); ax.tick_params(labelsize=7.5)
axs[0].set_ylabel("Unidades por mes"); axs[0].set_ylim(0,4200); axs[1].set_ylim(0,1100)
save(f,"e08_demanda_depto.png")
# 9 scatter visits vs units
vs=pd.read_csv("resultados/visitas_ventas.csv"); vs.columns=["p","vis","uds"]; vs1=vs[vs.uds>0]
f,ax=plt.subplots(figsize=(6.0,2.9)); ax.scatter(vs1.vis,vs1.uds,s=22,color=B,alpha=0.8,edgecolor="white",linewidth=0.5,label="Con ventas")
vs0=vs[vs.uds==0]; ax.scatter(vs0.vis,vs0.uds,s=22,color=OR,alpha=0.8,edgecolor="white",linewidth=0.5,label="Sin ventas en el periodo")
ax.set_xlabel("Visitas web (sep-2017 a ene-2018)"); ax.set_ylabel("Unidades vendidas"); ax.xaxis.set_major_formatter(TF); ax.yaxis.set_major_formatter(TF); grid(ax,"both"); ax.legend(fontsize=8,frameon=False)
save(f,"e09_visitas_ventas.png")
print("ok")
