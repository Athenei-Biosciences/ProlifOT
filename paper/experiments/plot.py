import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, os
B=json.load(open("results/benchmark.json"))
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8a5470","axes.labelcolor":"#4a1f33","xtick.color":"#8a5470","ytick.color":"#8a5470"})
regs=["steady","plateau","accelerating","feed_shock"]; lab=["steady","plateau","accelerating","feed shock"]
M=[("exp_last","Exponential","#e9bfd0"),("logistic","Logistic","#c08aa3"),("compartment_trend","Two-compartment","#7a2348"),("prolifot","ProlifOT","#f29bbd"),("prolifot+cap","ProlifOT + cap","#d6457f")]
n=2+os.path.exists("results/state_forecast.json")
fig,ax=plt.subplots(1,n,figsize=(4.6*n,3.1),gridspec_kw={"width_ratios":[2.2,1]+([1.2] if n==3 else [])})
a=ax[0];w=0.16
for k,(key,name,c) in enumerate(M):
    a.bar(np.arange(4)+(k-2)*w,[B[key][r]["abs_log_err"] for r in regs],w,color=c,label=name)
a.set_xticks(range(4),lab);a.set_ylabel("mean |log error|, day 12");a.set_title("(a) error by regime",fontsize=9);a.legend(fontsize=7,frameon=False,ncol=2)
a=ax[1]
C=[("prolifot","ProlifOT"),("prolifot+cap","+ cap"),("prolifot+cap+conformal","+ cap + conformal"),("compartment_trend+cap+conformal","Two-comp. + cap + conf.")]
a.barh(range(4),[B[k]["all"]["coverage"]*100 for k,_ in C],color=["#f29bbd","#d6457f","#b8487a","#7a2348"]);a.axvline(80,color="#4a1f33",ls="--",lw=1)
a.set_yticks(range(4),[l for _,l in C]);a.invert_yaxis();a.set_xlabel("coverage of 80% interval (%)");a.set_title("(b) calibration",fontsize=9);a.set_xlim(0,100)
if n==3:
    R=json.load(open("results/state_forecast.json"));a=ax[2]
    cols={"steady":"#f29bbd","plateau":"#c08aa3","accelerating":"#d6457f","feed_shock":"#7a2348"}
    for r in R: a.scatter(r["diff_true"],r["diff_pred"],s=10,color=cols[r["regime"]])
    for r in R: a.scatter(r["diff_true"],r["diff_persist"],s=8,marker="x",color="#bbb",lw=0.8)
    a.plot([0,1],[0,1],color="#4a1f33",lw=0.8,ls="--");a.set_xlabel("true differentiated fraction, day 12");a.set_ylabel("forecast");a.set_title("(c) cell-state composition",fontsize=9)
    a.scatter([],[],s=10,color="#d6457f",label="ProlifOT");a.scatter([],[],s=8,marker="x",color="#bbb",label="persistence (day 6)");a.legend(fontsize=7,frameon=False)
plt.tight_layout();plt.savefig("results/benchmark.png",dpi=200);print("ok")
