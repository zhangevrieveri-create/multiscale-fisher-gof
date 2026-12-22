# . : (scientific-color-palette dusk_rose). , .
import os, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); RES = os.path.join(HERE, '..', 'results')
C = dict(deep='#655675', mid='#9382A3', light='#C0B3CD', pale='#E4DCEB', rose='#A96F80', srose='#CF9CAA', prose='#E8C9CE', sage='#A7B6A1', grey='#8A8A8A', lgrey='#C9C9C9', ink='#3A3A3A')
SEQ = LinearSegmentedColormap.from_list('dusk_seq', ['#FFFFFF', C['pale'], C['light'], C['mid'], C['deep']])
plt.rcParams.update({'font.family': 'Noto Sans CJK SC', 'font.size': 7.5, 'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'axes.unicode_minus': False, 'pdf.fonttype': 42, 'legend.frameon': False})
def load(name): return json.load(open(os.path.join(RES, name), encoding='utf-8'))
def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=300); fig.savefig(os.path.join(OUT, name + '.pdf')); print(' ', name)
def tag(ax, s, dx=-0.12, dy=1.04): ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight='bold')
