import pandas as pd, numpy as np, pickle, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
O="figuras/"
B,OR,A,Y,MG,GR,VI=("#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4","#008300","#6250d6"); T1,T2,G="#0b0b0b","#52514e","#e4e3df"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.edgecolor":"#bdbcb7","axes.labelcolor":T2,"xtick.color":T2,"ytick.color":T2,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":200})
def save(f,n): f.tight_layout(); f.savefig(O+n,bbox_inches="tight",facecolor="white"); plt.close(f)
P=pickle.load(open("data/processed/clf.pkl","rb")); S=pickle.load(open("data/processed/sens.pkl","rb"))
y=P["y"]; te=P["te"]; preds=S["preds"]; out=P["out"].set_index("modelo")
f,ax=plt.subplots(figsize=(5.6,4.2))
for k,c,ls in [("Regla modo",T2,"--"),("Regla modo + corte",Y,"-"),("Regresión logística",A,"-"),("Random Forest",B,"-"),("LightGBM",OR,":")]:
    fpr,tpr,_=roc_curve(y[te],preds[k][te]); ax.plot(fpr,tpr,color=c,ls=ls,lw=1.8,label=f"{k} (AUC {out.loc[k,'auc']:.3f})".replace(".",",",1) if False else f"{k} (AUC {str(round(out.loc[k,'auc'],3)).replace('.',',')})")
ax.plot([0,1],[0,1],color=G,lw=1); from matplotlib.ticker import FuncFormatter as FF; ff=FF(lambda v,p: f'{v:.1f}'.replace('.',',')); ax.xaxis.set_major_formatter(ff); ax.yaxis.set_major_formatter(ff); ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos"); ax.grid(color=G,lw=0.6); ax.legend(fontsize=7.5,frameon=False,loc="lower right")
save(f,"m01_roc.png")
imp=S["imp"].head(8)[::-1]
nm={"Shipping Mode":"Modo de envío","Days for shipment (scheduled)":"Días programados","hora":"Hora del pedido","Order Region":"Región de destino","Type":"Medio de pago","Product Price":"Precio","Order Country":"País de destino","dow":"Día de la semana"}
f,ax=plt.subplots(figsize=(6.4,2.8)); bars=ax.barh([nm.get(i,i) for i in imp.index],imp.values,color=B,height=0.6)
for b,v in zip(bars,imp.values): ax.text(b.get_width()+0.001,b.get_y()+b.get_height()/2,f"{v:.4f}".replace(".",","),va="center",fontsize=7.5,color=T1)
ax.set_xlabel("Caída media del AUC al permutar la variable"); from matplotlib.ticker import FuncFormatter; ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p: f"{v:.2f}".replace(".",","))); ax.grid(axis="x",color=G); ax.set_axisbelow(True); ax.set_xlim(0,0.1)
save(f,"m02_importancia.png")
# forecast WAPE by model
FC=pickle.load(open("data/processed/fc.pkl","rb")); R=FC["R"]
def w(g): return (g.real-g.pred).abs().sum()/g.real.sum()
t=R.groupby("modelo").apply(w).sort_values()
f,ax=plt.subplots(figsize=(6.4,2.9)); cols=[OR if m=="Ingenuo estacional" else B for m in t.index[::-1]]
bars=ax.barh(t.index[::-1],t.values[::-1]*100,color=cols,height=0.6)
for b,v in zip(bars,t.values[::-1]): ax.text(b.get_width()+0.05,b.get_y()+b.get_height()/2,f"{v*100:.2f}".replace(".",",")+" %",va="center",fontsize=7.5)
ax.set_xlabel("WAPE (6 departamentos, 7 orígenes, h = 1 a 3)"); ax.set_xlim(0,8); ax.grid(axis="x",color=G); ax.set_axisbelow(True)
save(f,"m03_wape.png")
# rolling origin diagram
f,ax=plt.subplots(figsize=(6.6,2.4))
for i,t0 in enumerate(range(24,31)):
    ax.barh(i,t0,left=0,color="#cfe0f6",height=0.6); ax.barh(i,3,left=t0,color=OR,height=0.6)
ax.set_yticks(range(7),[f"Origen {k}" for k in range(1,8)],fontsize=7.5); ax.invert_yaxis(); ax.set_xlim(0,33.5)
ax.set_xticks([0,6,12,18,24,30,33],["ene-15","jul-15","ene-16","jul-16","ene-17","jul-17","sep-17"],fontsize=7.5)
from matplotlib.patches import Patch; ax.set_ylim(6.6,-0.6)
ax.legend(handles=[Patch(color="#cfe0f6",label="Entrenamiento (ventana creciente)"),Patch(color=OR,label="Pronóstico a 3 meses")],fontsize=7.5,frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(0.5,1.2)); ax.spines["left"].set_visible(False)
save(f,"m04_origenes.png")
print(t)
