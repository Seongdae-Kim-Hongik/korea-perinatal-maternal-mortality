import sys,json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT=Path(sys.argv[1]); FIG=Path(sys.argv[2]); FIG.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":300,"savefig.bbox":"tight"})
res=json.load(open(OUT/"master_results.json"))
ann=pd.read_csv(OUT/"annual_perinatal_maternal_2009_2025.csv")
far=pd.read_csv(OUT/"far_gestational_hazards_22_42w.csv")
mmr=pd.read_csv(OUT/"mmr_by_maternal_age.csv").set_index("age_g")
pp=pd.read_csv(OUT/"provincial_perinatal_panel_2009_2025.csv")
def letter(a,t): a.text(-0.12,1.03,t,transform=a.transAxes,fontsize=18,fontweight="bold")
# Figure 1
fig,(a,b)=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={"wspace":0.28})
for c,l,m,col in [("ama35_pct","Maternal age ≥35 years","o","#C44E52"),("preterm_pct","Preterm birth","s","#D95F02"),("multiple_pct","Multiple birth","^","#7B5EA7")]:
    a.plot(ann.year,ann[c],marker=m,color=col,label=l)
a.set_ylabel("Live births (%)"); a.set_ylim(0,44); a.legend(loc="upper left",frameon=False)
for c,l,m,col in [("sb22_rate","Stillbirth ≥22 weeks","D","#7B5EA7"),("perinatal_who_rate","Perinatal mortality","s","#1F4E79"),("imr_1000","Infant mortality","o","#2E8B57"),("sb28_rate","Stillbirth ≥28 weeks","^","#D95F02")]:
    b.plot(ann.year,ann[c],marker=m,color=col,label=l)
b.set_ylabel("Deaths per 1000"); b.set_ylim(0,9.5); b.legend(loc="upper right",frameon=False,ncol=2,fontsize=9.5)
for x,t in [(a,"A"),(b,"B")]: x.set_xlabel("Year"); x.set_xticks(range(2009,2026,4)); letter(x,t)
fig.savefig(FIG/"Figure1.png"); plt.close(fig)
# Figure 2 (fetuses at risk)
fig,(a,b)=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={"wspace":0.28})
for x,g,hi,t in [(a,"Singleton",41,"A"),(b,"Multiple",40,"B")]:
    d=far[(far.group==g)&far.week.between(34,hi)]
    x.plot(d.week,d.h_nn_per1k_lb,marker="o",color="#1F4E79",label="Neonatal death (per 1000 live births)")
    x.plot(d.week,d.h_sb_per1k_far,marker="s",color="#C44E52",label="Stillbirth (per 1000 fetuses at risk)")
    x.set_yscale("log"); x.set_ylim(0.05,100); x.set_xticks(range(34,hi+1)); x.set_xlabel("Completed weeks of gestation"); x.set_ylabel("Hazard per 1000 (log scale)")
    x.legend(loc="upper left",frameon=False,fontsize=9.5); letter(x,t)
fig.savefig(FIG/"Figure2.png"); plt.close(fig)
# Figure S1 (decomposition)
k=res["kitagawa"]
fig,(a,b)=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={"wspace":0.28,"width_ratios":[1.5,1]})
keys=["rate_effect","composition_effect","total_change"]; labs=["Within-stratum rates","Composition","Net change"]; cols=["#2E8B57","#D95F02","#1F4E79"]
for i,(key,l,c) in enumerate(zip(keys,labs,cols)):
    a.bar(np.arange(3)+(i-1)*0.26,[k[n][key] for n in ["imr","sb22","sb28"]],width=0.26,color=c,label=l)
    b.bar(i,k["mmr"][key],color=c,width=0.55)
a.set_xticks(range(3),["Infant mortality","Stillbirth ≥22 weeks","Stillbirth ≥28 weeks"]); a.set_ylabel("Change per 1000"); a.legend(frameon=False,fontsize=9.5)
b.set_xticks(range(3),["Within-stratum\nrates","Composition","Net change"]); b.set_ylabel("Change in maternal mortality per 100 000")
for x,t in [(a,"A"),(b,"B")]: x.axhline(0,color="k",lw=0.8); letter(x,t)
fig.savefig(FIG/"FigureS1.png"); plt.close(fig)
# Figure S2
fig,(a,b)=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={"wspace":0.28})
o=["<30","30-34","35-39","40+"]
a.bar(range(4),[mmr.loc[i,"mmr_100k"] for i in o],color=["#4C72B0","#55A868","#DD8452","#C44E52"])
a.set_xticks(range(4),["<30","30–34","35–39","≥40"]); a.set_xlabel("Maternal age (years)"); a.set_ylabel("Maternal deaths per 100 000 live births")
g=pp.groupby(["year","is_cap"])[["inf_d","lb"]].sum(); r=(g.inf_d/g.lb*1000).unstack()
b.plot(r.index,r[0],marker="s",color="#D95F02",label="Non-capital provinces"); b.plot(r.index,r[1],marker="o",color="#1F4E79",label="Capital region")
b.set_ylim(0,3.9); b.set_xlabel("Year"); b.set_xticks(range(2009,2026,4)); b.set_ylabel("Infant deaths per 1000 live births"); b.legend(frameon=False)
letter(a,"A"); letter(b,"B")
fig.savefig(FIG/"FigureS2.png"); plt.close(fig)
