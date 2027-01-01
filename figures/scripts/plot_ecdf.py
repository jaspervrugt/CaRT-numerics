from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

folder = Path(__file__).resolve().parent
paired = pd.read_csv(Path(r'C:\Users\user\Dropbox\MATLAB_Drive\Software\SITEhydrology\results\CAMELS_GB_python\reciprocal_sequential_20261218\best_of_all_runs\figures') / 'paired_parameters_and_nse.csv')
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'dejavuserif','font.size':12,'axes.linewidth':0.85,'pdf.fonttype':42})
blue, orange = '#1f77b4', '#1f77b4'
fig, axs = plt.subplots(1,2,figsize=(8.0,4.0),sharey=True)
for i,(ax,period,title) in enumerate(zip(axs,['train','evaluation'],['(a) Training','(b) Evaluation'])):
    for variant,color,ls in [('s',blue,'-'),('o',orange,'-')]:
        nse = np.sort(paired[f'cart_{variant}_{period}_nse'].dropna().to_numpy())
        ax.step(np.r_[min(0,nse[0]),nse,1],np.r_[0,np.arange(1,len(nse)+1)/len(nse),1],where='post',color=color,linestyle=ls,marker='s' if variant=='o' else None,markevery=40,markersize=3,lw=1.6,label=rf'CaRT$_{{\mathrm{{{variant}}}}}$')
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='NSE',xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6))
    ax.set_box_aspect(1)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.grid(color='#e0e0e0',lw=0.65)
    ax.set_axisbelow(True)
    ax.text(.035,.955,title,transform=ax.transAxes,ha='left',va='top',fontsize=14)
    if i == 0:
        ax.set_ylabel('ECDF')
        leg=ax.legend(loc='upper left',bbox_to_anchor=(.027,.864),frameon=False,borderaxespad=0,handlelength=2.1,labelspacing=.4)
        leg.get_texts()[1].set_color(orange)
fig.subplots_adjust(left=.085,right=.985,bottom=.13,top=.985,wspace=.07)
for ext in ('pdf','png'):
    fig.savefig(folder / f'CAMELS_GB_SITE_CaRT_NSE_ECDF_square_v2.{ext}',dpi=300,bbox_inches='tight',pad_inches=.05)

