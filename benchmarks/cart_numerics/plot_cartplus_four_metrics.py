"""Draw the eight-panel matched CaRT+ ECDFs from verified pair records."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, StrMethodFormatter

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/cartplus_prior_four_metrics_20261226'
REGIONS=('CAMELS_GB','CAMELS_US','CAMELS_AU')
COLORS=('#2166ac','#b35919','#258353')
METRICS=('nse','kge','jkge','s_fdc')
LABELS=('NSE','KGE','JKGE',r'$S_{\mathrm{fdc}}$')
PERIODS=('train','evaluation')


def main():
    pairs={r:[json.loads((OUT/r/'pairs'/f'{j:04d}.json').read_text(encoding='utf8')) for j in range(1000)] for r in REGIONS}
    data={}
    for r in REGIONS:
        for p in PERIODS:
            for m in METRICS:
                x=np.array([[z['periods'][p]['arms'][a][m] for a in 'so'] for z in pairs[r]],float)
                data[r,p,m]=x[np.isfinite(x).all(axis=1)]
    plt.rcParams.update({'font.family':'serif','font.size':14,'mathtext.fontset':'cm','pdf.fonttype':42,
                         'axes.linewidth':.8,'xtick.direction':'out','ytick.direction':'out',
                         'xtick.major.size':5.2,'ytick.major.size':5.2,'xtick.minor.size':3.3,'ytick.minor.size':3.3})
    width=11.5
    left,right,gap=.096,.958,.19
    side=width*(right-left)/(4+3*gap)
    bottom,top=1.02,.43
    height=bottom+top+side*(2+gap)
    fig,ax=plt.subplots(2,4,figsize=(width,height),sharex='col',sharey=True)
    fig.subplots_adjust(left=left,right=right,top=1-top/height,
                        bottom=bottom/height,wspace=gap,hspace=gap)
    panel_labels=[]
    for i,p in enumerate(PERIODS):
        for j,m in enumerate(METRICS):
            a=ax[i,j]
            for r,color in zip(REGIONS,COLORS):
                v=data[r,p,m]
                for k,ls in enumerate(('-','--')):
                    x=np.sort(v[:,k]); y=np.arange(1,len(x)+1)/len(x)
                    a.step(np.r_[x[0],x,1.],np.r_[0.,y,1.],where='post',color=color,ls=ls,lw=1.6)
            if i==0:
                a.set_title(LABELS[j],fontsize=15,pad=7)
            lower=min(float(data[r,t,m].min()) for r in REGIONS for t in PERIODS)
            exp=max(0,int(np.ceil(np.log10(max(1.,-lower)))))
            lo=-10.**exp
            a.set_xscale('symlog',linthresh=1,linscale=2.2)
            a.set_xlim(lo,1)
            # Include all negative scores, with sparse log ticks for long tails.
            powers=list(range(exp,-1,-max(1,int(np.ceil(exp/2)))))
            if 0 not in powers:powers.append(0)
            ticks=[-10.**k for k in powers]+[0.,1.]
            a.xaxis.set_major_locator(FixedLocator(ticks))
            def label(v,pos):
                if v>=-1:return rf'${v:g}$'
                power=int(round(np.log10(-v)))
                return rf'$-10^{{{power}}}$' if power>1 else rf'${v:g}$'
            a.xaxis.set_major_formatter(FuncFormatter(label))
            a.set_ylim(0,1.025);a.yaxis.set_major_locator(MultipleLocator(.2));a.yaxis.set_minor_locator(MultipleLocator(.1));a.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
            a.set_box_aspect(1)
            artist=a.text(.027,.973,f'({chr(97+4*i+j)})',transform=a.transAxes,va='top',ha='left',fontsize=14)
            panel_labels.append((a,artist))
            a.tick_params(labelbottom=i==1,labelleft=j==0)
            a.tick_params(axis='x',which='major',pad=16)
            for tick in a.get_xticklabels():tick.set_va('baseline')
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    inset=2.8*fig.dpi/72
    for a,artist in panel_labels:
        bbox=artist.get_window_extent(renderer)
        dx=a.bbox.x0+inset-bbox.x0
        dy=a.bbox.y1-inset-bbox.y1-1.2*fig.dpi/72
        artist.set_transform(artist.get_transform()+ScaledTranslation(dx/fig.dpi,dy/fig.dpi,fig.dpi_scale_trans))
    ycenter=(ax[0,0].get_position().y1+ax[1,0].get_position().y0)/2
    ylabel=fig.text(.021,ycenter,'Cumulative probability',rotation=90,ha='center',va='center',fontsize=15)
    y_edge=min(t.get_window_extent(renderer).x0 for a in ax[:,0] for t in a.get_yticklabels() if t.get_visible())
    ylabel.set_x(ylabel.get_position()[0]+(y_edge-6.5*fig.dpi/72-ylabel.get_window_extent(renderer).x1)/fig.bbox.width)
    for i,period in enumerate(('Training','Evaluation')):
        pos=ax[i,-1].get_position()
        fig.text(.985,(pos.y0+pos.y1)/2,period,rotation=270,ha='center',va='center',fontsize=15)
    handles=[Line2D([0],[0],color=c,lw=3.0,label=r.replace('_','-')) for r,c in zip(REGIONS,COLORS)]
    handles += [Line2D([0],[0],color='#333333',lw=3.0,ls='-',label='Sequential'),Line2D([0],[0],color='#333333',lw=3.0,ls='--',label='Coupled ODE')]
    legend=fig.legend(handles=handles,ncol=5,loc='lower center',bbox_to_anchor=(.5,.018),frameon=False,fontsize=13,handlelength=2.1,handletextpad=.6,columnspacing=1.6)
    for text,handle in zip(legend.get_texts(),handles):text.set_color(handle.get_color())
    fig.savefig(OUT/'CaRTplus_prior_metrics_ECDF_v3.pdf',bbox_inches='tight',pad_inches=.05)
    fig.savefig(OUT/'CaRTplus_prior_metrics_ECDF_v3.png',dpi=180,bbox_inches='tight',pad_inches=.05)
    print('Saved figure',flush=True)


if __name__=='__main__':main()


