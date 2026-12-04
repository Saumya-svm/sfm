"""Plot the recorded seed geometry. Run: python report/figures/make_seed_figure.py."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import figure_style as style

HERE=Path(__file__).resolve().parent


def main():
    data=np.load(HERE.parent/'evidence'/'standard_checks'/'seed_plot.npz')
    style.use_style()
    style.TEXT=170/25.4
    plt.rcParams.update({'font.sans-serif':[style._resolved_font], 'font.size':9,
                         'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8})
    fig,axes=plt.subplots(1,2,figsize=(170/25.4,3.45),sharex=True,sharey=True)
    for i,(ax,key,pair) in enumerate(zip(axes,['selected','narrow'],[(26,27),(0,24)])):
        scan=data['scan']; points=data[key]; centres=data['cameras'][list(pair)]
        ax.scatter(scan[:,0],scan[:,2],s=.35,color='#B8BCC4',rasterized=True,label='Laser scan')
        ax.scatter(points[:,0],points[:,2],s=1.8,color=style.PALETTE['blue'],rasterized=True,label='Seed points')
        ax.scatter(centres[:,0],centres[:,2],s=28,color='#D9541E',marker='^',zorder=4,label='Seed cameras')
        ax.set(xlabel='x (m)',aspect='equal',xlim=(-13,15),ylim=(-11,23))
        ax.text(.02,1.025,f'({chr(97+i)}) {key.capitalize()} {pair}: {len(points):,} points',
                transform=ax.transAxes,fontsize=9)
        ax.grid(False)
    axes[0].set_ylabel('z (m)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,fontsize=8,markerscale=1.7)
    fig.subplots_adjust(left=.08,right=.98,bottom=.22,top=.90,wspace=.16)
    style.save(fig,str(HERE/'seed_good_bad'),formats=('png',))
    print('Seed counts:',len(data['selected']),len(data['narrow']))


if __name__=='__main__':main()
