import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter
O="figuras/"
B,OR,A,Y,MG,VI="#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4","#6250d6"; T1,T2,G="#0b0b0b","#52514e","#e4e3df"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.edgecolor":"#bdbcb7","axes.labelcolor":T2,"xtick.color":T2,"ytick.color":T2,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":200})
TF=FuncFormatter(lambda v,p: f"{v:,.0f}".replace(","," "))
def save(f,n): f.tight_layout(); f.savefig(O+n,bbox_inches="tight",facecolor="white"); plt.close(f)
# 1 data flow diagram
f,ax=plt.subplots(figsize=(8.6,4.6)); ax.set_xlim(0,100); ax.set_ylim(0,62); ax.axis("off")
def box(x,y,w,h,title,lines,fc="#eaf2fc",ec=B):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.2",fc=fc,ec=ec,lw=1.1,zorder=2))
    ax.text(x+w/2,y+h-2.4,title,ha="center",va="top",fontsize=7.6,weight="bold",color=T1,zorder=3)
    ax.text(x+w/2,y+h-7.2,"\n".join(lines),ha="center",va="top",fontsize=6.3,color=T2,linespacing=1.35,zorder=3)
def arrow(x1,y1,x2,y2): ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=B,lw=1.1),zorder=1)
stages=[(1,"1. ORIGEN"),(21,"2. INGESTA"),(41,"3. ALMACENAMIENTO"),(61,"4. TRANSFORMACIÓN"),(81,"5. CONSUMO")]
for x,t in stages: ax.text(x+9,60,t,ha="center",fontsize=7.2,color=B,weight="bold")
box(1,38,18,19,"Mendeley Data v5",["DataCoSupplyChain","Dataset.csv","180 519 × 53","Estático (2019)"],fc="#f4f4f2",ec="#8f8e89")
box(1,14,18,19,"Mendeley Data v5",["tokenized_access","_logs.csv","469 977 × 8","Estático (2019)"],fc="#f4f4f2",ec="#8f8e89")
box(21,26,18,23,"Descarga única",["Lectura Latin-1","Suma de verificación","Sin actualización","periódica"])
box(41,38,18,19,"Zona cruda",["Parquet","Copia intacta","del origen"])
box(41,14,18,19,"Zona depurada",["Parquet","38 columnas","sin datos personales"])
box(61,38,18,19,"Modelo en estrella",["DuckDB (SQL)","2 hechos","5 dimensiones"])
box(61,14,18,19,"Tablas de análisis",["Líneas (164 572)","Series mensuales","por departamento"])
box(81,38,18,19,"Modelos",["Riesgo de retraso","Pronóstico demanda","Python"])
box(81,14,18,19,"Tablero",["Power BI /","Streamlit","(Entrega 4)"])
arrow(19,47.5,21,40); arrow(19,23.5,21,34); arrow(39,40,41,45); arrow(50,38,50,33); arrow(59,23.5,61,45); arrow(70,38,70,33); arrow(79,26,81,44); arrow(79,23.5,81,23.5); arrow(90,38,90,33)
ax.text(50,6,"Linaje: cada cifra del documento se reproduce con los scripts del repositorio, desde el archivo original hasta la tabla de análisis.",ha="center",fontsize=6.8,color=T2)
ax.text(50,1.5,"Frecuencia de actualización: la fuente es estática; la canalización se ejecuta completa en cada iteración del análisis.",ha="center",fontsize=6.8,color=T2)
save(f,"f_flujo_datos.png")
# 2 heatmap mode x market
df=pd.read_parquet("data/processed/clean.parquet"); nc=df[df["Delivery Status"]!="Shipping canceled"]
ms={"Standard Class":"Estándar","Second Class":"Segunda clase","First Class":"Primera clase","Same Day":"Mismo día"}
ct=pd.crosstab(nc["Shipping Mode"].map(ms),nc.Market,values=nc.Late_delivery_risk,aggfunc="mean").loc[["Primera clase","Segunda clase","Mismo día","Estándar"]]*100
f,ax=plt.subplots(figsize=(6.6,2.6)); im=ax.imshow(ct.values,cmap="Blues",vmin=0,vmax=100,aspect="auto")
ax.set_xticks(range(ct.shape[1]),ct.columns); ax.set_yticks(range(ct.shape[0]),ct.index)
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]):
        v=ct.values[i,j]; ax.text(j,i,f"{v:.1f}".replace(".",",")+" %",ha="center",va="center",fontsize=8,color="white" if v>60 else T1)
ax.spines[:].set_visible(False); cb=f.colorbar(im,ax=ax,shrink=0.85); cb.set_label("% entrega tardía",color=T2)
save(f,"e10_modo_mercado.png")
# 3 scatter total vs profit
s=df.sample(6000,random_state=3)
f,ax=plt.subplots(figsize=(6.4,3.0)); c=np.where(s["Order Profit Per Order"]<0,OR,B)
ax.scatter(s["Order Item Total"],s["Order Profit Per Order"],s=5,c=c,alpha=0.5,edgecolor="none")
ax.axhline(0,color=T2,lw=0.8); ax.set_xlabel("Total de la línea (USD)"); ax.set_ylabel("Beneficio (USD)"); ax.xaxis.set_major_formatter(TF); ax.yaxis.set_major_formatter(TF)
ax.grid(color=G,lw=0.6); ax.set_axisbelow(True)
ax.legend(handles=[Patch(color=B,label="Beneficio ≥ 0"),Patch(color=OR,label="Pérdida")],fontsize=8,frameon=False,loc="lower left")
save(f,"e11_total_beneficio.png")
# 4 timeline classification
f,ax=plt.subplots(figsize=(7.0,1.9)); import matplotlib.dates as mdates
seg=[("2015-01-01","2017-01-01","Entrenamiento (119 880 líneas)","#cfe0f6"),("2017-01-01","2017-04-01","Validación","#9ec2ee"),("2017-04-01","2017-10-01","Prueba (una sola vez)",OR),("2017-10-01","2018-02-01","Excluido: cambio de catálogo","#e4e3df")]
for k,(a,b,l,c) in enumerate(seg):
    a=pd.Timestamp(a); b=pd.Timestamp(b); ax.barh(0,(b-a).days,left=mdates.date2num(a),color=c,height=0.5,edgecolor="white")
    ax.text(mdates.date2num(a)+(b-a).days/2,0.32+0.28*(k%2) if k>0 else 0.32,l,ha="center",va="bottom",fontsize=7.0,color=T1)
ax.set_ylim(-0.55,1.05); ax.set_yticks([]); ax.xaxis_date(); ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
ax.spines["left"].set_visible(False); ax.tick_params(labelsize=7.5)
ax.text(mdates.date2num(pd.Timestamp("2015-01-01")),-0.45,"Variables: conocidas al comprar (modo, hora, destino, producto, cliente).   Etiqueta: retraso observado al entregar (0 a 6 días después).",fontsize=6.8,color=T2)
save(f,"m05_linea_tiempo.png")
print("ok")
