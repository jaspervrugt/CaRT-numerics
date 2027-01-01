"""Draw the final paired SITE estimates and four-arm transfer ECDF."""
from pathlib import Path
import json, csv, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
PUB=ROOT/'results/cart_numerics_final_20261225/publication/site_refit'
REFIT=ROOT/'results/cart_final_default_20261225/site_refit'
TRANS=ROOT/'results/cart_numerics_final_20261225/site_transfer'
sys.path[:0] = [str(ROOT/'Python/gui_python'), str(ROOT/'Python/python')]
from sage_report_panels import normalized_symbol
from matplotlib.transforms import ScaledTranslation
plt.rcParams.update({'font.family':'serif','font.size':11,'mathtext.fontset':'cm','pdf.fonttype':42,'xtick.direction':'out','ytick.direction':'out'})
rows=list(csv.DictReader((PUB/'paired_basin_results.csv').open()))
config=json.loads((REFIT/'config.json').read_text());lo=np.array(config['lower']);hi=np.array(config['upper']);assert len(rows)==668
if '--transfer-only' not in sys.argv:
    v=np.array([[[float(r[f'{key}_p{i+1}']) for i in range(10)] for key in ('seq','new_ode')] for r in rows]);v=(v-lo)/(hi-lo)
    labels=[r'\ln S_{\mathrm{cap}}',r'X_4',r'\ln X_3',r'\ln \tau_{\mathrm{G}}',r'X_2',r'\ln c_{\mathrm{p}}',r'T_0',r'\ln f_{\mathrm{dd}}',r'c_{\mathrm{s}}',r'\ln \gamma']
    # Equal physical spacing between square panels, in both directions.
    width = 10.0
    left, right, gap = .087, .985, .18
    side = width*(right-left)/(4+3*gap)
    bottom, top = .68, .10
    height = bottom + top + side*(3+2*gap)
    fig, axs = plt.subplots(3, 4, figsize=(width, height),
                            sharex=True, sharey=True)
    fig.subplots_adjust(left=left, right=right, bottom=bottom/height,
                        top=1-top/height, wspace=gap, hspace=gap)
    major = np.linspace(0, 1, 6)
    minor = np.arange(1, 10, 2)/10
    tick_labels = ["0", "0.2", "0.4", "0.6", "0.8", "1"]
    panel_labels = []
    for i, a in enumerate(axs.flat):
        if i >= len(labels):
            a.set_visible(False)
            continue
        a.scatter(v[:,0,i], v[:,1,i], s=11, facecolors='#2459a6',
                  edgecolors='#2459a6', alpha=.65, linewidths=.25,
                  rasterized=False)
        a.plot([0,1], [0,1], '--', color='black', lw=.8, zorder=3)
        a.set(xlim=(0,1), ylim=(0,1), xticks=major, yticks=major,
              aspect='equal')
        a.set_xticks(major, labels=tick_labels)
        a.set_yticks(major, labels=tick_labels)
        a.set_xticks(minor, minor=True)
        a.set_yticks(minor, minor=True)
        a.tick_params(which='major', labelsize=14, length=5.5, pad=4)
        # Show x tick labels at the lowest occupied panel in each column.
        a.tick_params(labelbottom=i+4 >= len(labels))
        for tick in (*a.get_xticklabels(), *a.get_yticklabels()):
            tick.set_fontfamily('Times New Roman')
        a.tick_params(which='minor', length=3.5)
        # Use the same main-glyph underline as the SAGE Trace and Map tabs.
        artist = normalized_symbol(a, labels[i], .045, .92, size=14,
                                   prefix=f'({chr(97+i)})', ha='left')
        panel_labels.append((a, artist))
    # Set equal physical clearances to the top and left axes spines.
    fig.canvas.draw()
    inset = 3.2 * fig.dpi / 72
    for a, artist in panel_labels:
        bbox = artist.get_window_extent()
        dx = a.bbox.x0 + inset - bbox.x0
        dy = a.bbox.y1 - inset - bbox.y1 - 1.0*fig.dpi/72
        artist.set_transform(artist.get_transform() + ScaledTranslation(
            dx/fig.dpi, dy/fig.dpi, fig.dpi_scale_trans))
    # Match the paper: model names in Courier, surrounding prose in Times.
    plt.rcParams.update({'mathtext.tt':'Courier New',
                         'mathtext.rm':'Times New Roman',
                         'mathtext.fallback':'cm'})
    xlabel = fig.supxlabel(r'Normalized $\mathtt{CaRT}_{\mathrm{s}}$ parameter',
                           x=left+side*(2+gap)/(2*width), y=.009,
                           fontsize=15, fontfamily='Times New Roman',
                           math_fontfamily='custom')
    xlabel_right = fig.text((axs[1,2].get_position().x0+axs[1,3].get_position().x1)/2,
                            axs[1,2].get_position().y0,
                            r'Normalized $\mathtt{CaRT}_{\mathrm{s}}$ parameter',
                            ha='center', va='bottom', fontsize=15,
                            fontfamily='Times New Roman', math_fontfamily='custom')
    ylabel = fig.supylabel(r'Normalized $\mathtt{CaRT}_{\mathrm{o}}$ parameter',
                           x=.012, fontsize=15, fontfamily='Times New Roman',
                           math_fontfamily='custom')
    # Equal edge-to-edge gaps from the outer tick labels to the axis titles.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    clearance = 8 * fig.dpi / 72
    x_edge = min(t.get_window_extent(renderer).y0 for a in axs[2,:2]
                 for t in a.get_xticklabels() if t.get_visible())
    y_edge = min(t.get_window_extent(renderer).x0 for a in axs[:,0]
                 for t in a.get_yticklabels() if t.get_visible())
    xlabel.set_y(xlabel.get_position()[1] +
                 (x_edge-clearance-xlabel.get_window_extent(renderer).y1)
                 / fig.bbox.height)
    x_edge_right = min(t.get_window_extent(renderer).y0 for a in axs[1,2:]
                       for t in a.get_xticklabels() if t.get_visible())
    xlabel_right.set_y(xlabel_right.get_position()[1] +
                       (x_edge_right-clearance-xlabel_right.get_window_extent(renderer).y1)
                       / fig.bbox.height)
    ylabel.set_x(ylabel.get_position()[0] +
                 (y_edge-clearance-ylabel.get_window_extent(renderer).x1)
                 / fig.bbox.width)
    fig.savefig(PUB/'CAMELS_GB_CaRT10_sparse_parameters_v3.pdf')
    fig.savefig(PUB/'CAMELS_GB_CaRT10_sparse_parameters_v3.png', dpi=180)
    plt.close(fig)
    med=np.median(abs(v[:,1]-v[:,0]),axis=0); print('Paired coordinate median abs:',med,'range',med.min(),med.max())
    if '--parameters-only' in sys.argv:
        raise SystemExit(0)
if not (TRANS/'summary.json').exists():raise SystemExit('Transfer not completed')
records=[json.loads((TRANS/(r['gauge']+'.json')).read_text()) for r in rows];assert all(r['status']=='ok' for r in records)
plt.rcParams.update({'mathtext.fontset':'custom','mathtext.tt':'Courier New',
                     'mathtext.rm':'Times New Roman','mathtext.bf':'Times New Roman:bold',
                     'mathtext.fallback':'stix'})
fig,axs=plt.subplots(1,2,figsize=(8,4.1),sharey=True);fig.subplots_adjust(left=.10,right=.98,bottom=.14,top=.96,wspace=.14)
for i,(a,period) in enumerate(zip(axs,('train','evaluation'))):
    for key,label,color,ls in [('ss',r'$\mathtt{CaRT}_{\mathrm{s}}(\widehat{\mathbf{\theta}}_{\mathrm{s}})$','#2459a6','-'),('oo',r'$\mathtt{CaRT}_{\mathrm{o}}(\widehat{\mathbf{\theta}}_{\mathrm{o}})$','#c57827','-'),('so',r'$\mathtt{CaRT}_{\mathrm{s}}(\widehat{\mathbf{\theta}}_{\mathrm{o}})$','#2459a6','--'),('os',r'$\mathtt{CaRT}_{\mathrm{o}}(\widehat{\mathbf{\theta}}_{\mathrm{s}})$','#c57827','--')]:
        x=np.sort([r[key][period] for r in records]);y=np.arange(1,len(x)+1)/len(x);a.step(x,y,where='post',color=color,ls=ls,label=label,lw=1.5)
    a.set(xlabel='NSE',xlim=(0,1),ylim=(0,1),xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6),aspect='equal')
    a.annotate(f'({chr(97+i)}) {"Training" if i==0 else "Evaluation"}', xy=(0,1), xycoords='axes fraction', xytext=(2.7,-3.6), textcoords='offset points', ha='left',va='top')
    if i==0:a.set_ylabel('Cumulative probability')
    if i==0:
        legend=a.legend(loc='upper left',bbox_to_anchor=(.025,.87),frameon=False,labelcolor='linecolor',fontsize=11)
        for line in legend.get_lines():line.set_linewidth(2.5)
        for label in legend.get_texts():label.set_math_fontfamily('custom')
fig.savefig(PUB/'CAMELS_GB_CaRT10_sparse_transfer_ECDF_v4.pdf');fig.savefig(PUB/'CAMELS_GB_CaRT10_sparse_transfer_ECDF_v4.png',dpi=150);plt.close(fig)


