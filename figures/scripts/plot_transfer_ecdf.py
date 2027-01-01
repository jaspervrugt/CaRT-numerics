from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
p=Path('../SITEhydrology/results/CAMELS_GB_python/cart10_project6_followon_20261220/transfer/paired_transfer_nse.csv')
a=pd.read_csv(p); assert len(a)==668
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'dejavuserif','font.size':11,'axes.linewidth':.85,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(8,4),sharey=True)
for i,(ax,period,title) in enumerate(zip(axs,['train','evaluation'],['(a) Training','(b) Evaluation'])):
    for variant,cal in [('s','s'),('o','o'),('s','o'),('o','s')]:
        x=np.sort(a[f'{variant}_{cal}_{period}'].dropna().to_numpy()); assert len(x)==668
        lab=rf'CaRT$_{{\mathrm{{{variant}}}}}$' + (' (native)' if variant==cal else rf' (CaRT$_{{\mathrm{{{cal}}}}}$ parameters)')
        ax.step(np.r_[min(0,x[0]),x,1],np.r_[0,np.arange(1,len(x)+1)/len(x),1],where='post',color='#1f77b4',linestyle='-' if variant==cal else '--',marker='s' if variant=='o' else None,markevery=48,markersize=3,lw=1.5,label=lab)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='NSE',xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6)); ax.set_box_aspect(1); ax.xaxis.set_major_formatter(FormatStrFormatter('%g')); ax.yaxis.set_major_formatter(FormatStrFormatter('%g')); ax.grid(color='#e0e0e0',lw=.65); ax.set_axisbelow(True); ax.text(.035,.955,title,transform=ax.transAxes,ha='left',va='top',fontsize=12)
    if i==0: ax.set_ylabel('ECDF'); ax.legend(loc='upper left',bbox_to_anchor=(.027,.864),frameon=False,borderaxespad=0,handlelength=2.1,labelspacing=.4,fontsize=9)
fig.subplots_adjust(left=.085,right=.985,bottom=.13,top=.985,wspace=.07)
fig.savefig(Path(__file__).parent/'CAMELS_GB_SITE_CaRT_transfer_NSE_ECDF_v2.pdf',bbox_inches='tight',pad_inches=.05)
