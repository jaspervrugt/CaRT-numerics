from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
p=Path('results/numerical_current_discharge_20261217/decade_baseline')
out=Path('papers/cart_numerics/restyled_figures')
plt.rcParams.update({'font.family':'serif','font.size':9,'mathtext.fontset':'cm','axes.linewidth':.7,'pdf.fonttype':42})
fig,axs=plt.subplots(3,2,figsize=(7.1,5.25),sharey='row',gridspec_kw={'width_ratios':[3.05,1],'wspace':.065,'hspace':.22})
dates=np.arange(np.datetime64('2002-01-01'),np.datetime64('2005-01-01'))
colors=['#237d4b','#237d4b']
gb=np.random.default_rng(42).choice(['10002','10003'])
for row,(reg,gauge) in enumerate([('US','01022500'),('GB',gb),('AU','912105A')]):
    a=np.load(p/f'CaRTplus_CAMELS_{reg}_{gauge}.npz')
    s=a['sequential_0_q'][:len(dates)]
    o=a['reference_0_q'][:len(dates)]
    assert len(s)==len(o)==len(dates) and np.isfinite(s).all() and np.isfinite(o).all()
    i=10+np.argmax(np.abs(s[10:-10]-o[10:-10]))
    sl=slice(i-10,i+11)
    print(reg,gauge,dates[i],dates[i-10],dates[i+10], 'max_abs_diff',abs(s[i]-o[i]), 'rmse',np.sqrt(np.mean((s-o)**2)))
    ymax=max(s.max(),o.max())
    for col,idx in enumerate([slice(None),sl]):
        ax=axs[row,col]
        ax.plot(dates[idx],s[idx],color=colors[0],linewidth=1.05,label=r'$\mathrm{CaRT}^{+}_{\mathbf{s}}$')
        ax.plot(dates[idx],o[idx],color=colors[1],linewidth=1.05,linestyle='-',marker='s',markersize=2.2,markevery=30 if col==0 else 1,label=r'$\mathrm{CaRT}^{+}_{\mathbf{o}}$')
        ax.set_xlim(dates[idx][0],dates[idx][-1])
        ax.set_ylim(0,ymax*1.22)
        ax.grid(False)
        ax.tick_params(which='major',direction='out',length=3.75,pad=2)
        ax.tick_params(which='minor',direction='out',length=2.5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
        if row==2:
            ax.set_yticks(np.arange(0,11,2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        if col==0:
            ax.set_ylabel(r'$q$ (mm/d)',fontsize=10.5)
            ax.axvspan(dates[sl][0],dates[sl][-1],color='.7',alpha=.25,zorder=0)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
            ax.xaxis.set_minor_locator(mdates.MonthLocator())
            ax.tick_params(axis='x',labelbottom=row==2,pad=5 if row==2 else 2)
            ax.annotate(f'({chr(97+row)})  CAMELS-{reg}, {gauge}',xy=(0,1),xycoords='axes fraction',xytext=(2.5,-3.2),textcoords='offset points',ha='left',va='top',fontsize=9)
        else:
            ax.tick_params(axis='y',labelleft=False)
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
            ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1))
            ax.tick_params(axis='x',labelsize=8)
        if row==0 and col==0:
            # Draw the legend explicitly so both lowercase subscripts can be
            # printed at almost the full label size, with a lowered baseline.
            from matplotlib.textpath import TextPath
            from matplotlib.font_manager import FontProperties
            fp=FontProperties(family='Courier New',size=11)
            dx=TextPath((0,0),'CaRT',prop=fp).get_extents().x1+1.6
            for x,c,sty,sub in [(.555,colors[0],'-','s'),(.777,colors[1],'-','o')]:
                ax.plot([x,x+.067],[.87,.87],transform=ax.transAxes,color=c,linewidth=2.2,linestyle=sty,marker='s' if sub=='o' else None,markevery=[1],markersize=3,solid_capstyle='butt',dash_capstyle='butt',clip_on=False)
                origin=(x+.079,.87)
                ax.annotate('CaRT',origin,xycoords='axes fraction',xytext=(0,-3.7),textcoords='offset points',ha='left',va='baseline',fontproperties=fp,color=c)
                ax.annotate('+',origin,xycoords='axes fraction',xytext=(dx,2.4),textcoords='offset points',ha='left',va='baseline',fontsize=9,color=c)
                ax.annotate(sub,origin,xycoords='axes fraction',xytext=(dx,-6.5),textcoords='offset points',ha='left',va='baseline',fontsize=9,fontweight='normal',color=c)
fig.subplots_adjust(left=.09,right=.985,top=.985,bottom=.085)
fig.savefig(out/'cartplus_matched_hydrographs_3basins_v10_panels.pdf')
fig.savefig(out/'cartplus_matched_hydrographs_3basins_v10_panels.png',dpi=180)







