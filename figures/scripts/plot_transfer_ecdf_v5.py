from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, AutoMinorLocator
p=Path('../SITEhydrology/results/CAMELS_GB_python/cart10_project6_followon_20261220/transfer/paired_transfer_nse.csv')
a=pd.read_csv(p); assert len(a)==668
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.tt':'Courier New','font.size':12,'axes.linewidth':.85,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(8,4.0),sharey=True)
c='#1f77b4'
for i,(ax,period,title) in enumerate(zip(axs,['train','evaluation'],['(a) Training','(b) Evaluation'])):
    for variant,cal in [('s','s'),('o','o'),('s','o'),('o','s')]:
        x=np.sort(a[f'{variant}_{cal}_{period}'].to_numpy()); assert len(x)==668 and np.isfinite(x).all()
        label=rf'$\mathtt{{CaRT}}_{{\mathrm{{{variant}}}}}$' + (' (native)' if variant==cal else rf' ($\mathtt{{CaRT}}_{{\mathrm{{{cal}}}}}$ parameters)')
        xx=np.r_[min(0,x[0]),x,max(1,x[-1])]; yy=np.r_[0,np.arange(1,len(x)+1)/len(x),1]
        ax.step(xx,yy,where='post',color=c,linestyle='-' if variant==cal else '--',marker='s' if variant=='o' else None,markevery=48,markersize=3.4,markerfacecolor=c,markeredgecolor=c,lw=1.6,label=label)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='NSE',xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6))
    ax.set_box_aspect(1); ax.xaxis.set_major_formatter(FormatStrFormatter('%g')); ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2)); ax.yaxis.set_minor_locator(AutoMinorLocator(2)); ax.tick_params(which='major',direction='out',length=4,pad=4); ax.tick_params(which='minor',direction='out',length=2.5)
    ax.annotate(title,xy=(0,1),xycoords='axes fraction',xytext=(4,-4),textcoords='offset points',ha='left',va='top',fontsize=12)
    if i==0:
        ax.set_ylabel('Empirical cumulative probability')
        l=ax.legend(loc='upper left',bbox_to_anchor=(.027,.864),frameon=False,borderaxespad=0,handlelength=2.2,labelspacing=.45,fontsize=9.6,labelcolor=c)
        for h in l.legend_handles: h.set_linewidth(2.4)
fig.subplots_adjust(left=.10,right=.985,bottom=.13,top=.985,wspace=.10)
out=Path(__file__).parent
fig.savefig(out/'CAMELS_GB_CaRT10_sparse_transfer_ECDF_v5.pdf',bbox_inches='tight',pad_inches=.05)
fig.savefig(out/'CAMELS_GB_CaRT10_sparse_transfer_ECDF_v5.png',dpi=180,bbox_inches='tight',pad_inches=.05)
