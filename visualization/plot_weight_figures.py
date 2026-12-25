# -*- coding: utf-8 -*-
"""绘制合成基准与 FashionMNIST 像素视图特征权重子图（图 3 与图 4）。"""
import os
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR  = os.path.join(BASE_DIR, 'results')
FIG_DIR  = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix',
    'axes.unicode_minus': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.linewidth': 0.9,
    'axes.edgecolor': '#222222',
    'axes.labelcolor': '#111111',
    'xtick.color': '#222222',
    'ytick.color': '#222222',
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.width': 0.85,
    'ytick.major.width': 0.85,
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'grid.color': '#D6D6D6',
    'grid.linestyle': '--',
    'grid.linewidth': 0.55,
    'legend.frameon': True,
    'legend.facecolor': 'white',
    'legend.framealpha': 0.92,
    'legend.edgecolor': '#B8B8B8',
    'legend.fancybox': False,
})


def plot_synthetic():
    d = loadmat(os.path.join(RES_DIR, 'synthetic_weights.mat'))
    W_all = d['W_all'][0, 0]

    x = np.arange(1, 94)
    colors = []
    for _ in range(3):
        colors.extend(['#C02942'] * 5 + ['#E69F00'] * 5 + ['#8C96A6'] * 20 + ['#444444'] * 1)

    handles = [
        Patch(facecolor='#C02942', label='Shared'),
        Patch(facecolor='#E69F00', label='Confounder'),
        Patch(facecolor='#8C96A6', label='Noise'),
        Line2D([0], [0], color='#111111', lw=1.25, ls='--', label='Top-15%'),
    ]

    specs = [
        ('JMVFG',  'fig_syn_jmvfg',  False),
        ('AFRC',   'fig_syn_afrc',   True),
        ('FSDK',   'fig_syn_fsdk',   True),
        ('RGWD',   'fig_syn_rgwd',   False),
        ('CEUMFS', 'fig_syn_ceumfs', True),
        ('FeAGW',  'fig_syn_feagw',  True),
    ]

    for key, fname, is_cont in specs:
        raw = W_all[key].mean(axis=0).astype(float)
        vals = (raw / raw.max()) if (is_cont and raw.max() > 0) else raw
        th = np.sort(vals)[-14]

        fig, ax = plt.subplots(figsize=(4.45, 2.25))
        ax.grid(True, axis='y', zorder=0)
        ax.tick_params(top=True, right=True, labelsize=10.8)
        for sp in ax.spines.values():
            sp.set_linewidth(0.9)
            sp.set_color('#222222')

        ax.bar(x, vals, color=colors, width=0.82, edgecolor='none', zorder=3)
        ax.axhline(th, color='#111111', ls='--', lw=1.2, zorder=5)
        ax.axvline(31.5, color='#555555', ls=':', lw=1.0, zorder=4)
        ax.axvline(62.5, color='#555555', ls=':', lw=1.0, zorder=4)

        ax.set_xlim(0, 94)
        ax.set_xticks([1, 15, 31, 46, 62, 77, 93])
        ax.set_ylim(0.0, 1.24)
        ax.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])

        ax.set_xlabel('Feature Index', fontsize=12.0, labelpad=2.0)
        ax.set_ylabel('Normalized Importance', fontsize=12.0, labelpad=2.5)

        leg = ax.legend(
            handles=handles, loc='upper right', ncol=4, fontsize=8.8,
            columnspacing=0.55, handletextpad=0.25, handlelength=1.1,
            borderpad=0.22, borderaxespad=0.22
        )
        leg.get_frame().set_linewidth(0.65)

        fig.tight_layout(pad=0.12)
        fig.savefig(os.path.join(FIG_DIR, f'{fname}.pdf'), bbox_inches='tight', pad_inches=0.025)
        plt.close(fig)


def plot_fmnist():
    d = loadmat(os.path.join(RES_DIR, 'fmnist_weights.mat'))
    FM_W = d['FM_W'][0, 0]

    def fm_img(v):
        return np.asarray(v, dtype=float).reshape((28, 28), order='F')

    mean_fm = fm_img(d['fm_mean_img'])
    mean_norm = (mean_fm - mean_fm.min()) / max(mean_fm.max() - mean_fm.min(), 1e-12)

    fig, ax = plt.subplots(figsize=(3.15, 2.75))
    im = ax.imshow(mean_norm, cmap='gray', vmin=0.0, vmax=1.0, interpolation='bilinear')
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.95)
        sp.set_color('#222222')
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_ticks([0.00, 0.25, 0.50, 0.75, 1.00])
    cbar.ax.tick_params(labelsize=11.0)
    cbar.set_label('Normalized Intensity', fontsize=12.0, labelpad=4)
    cbar.outline.set_linewidth(0.7)
    fig.tight_layout(pad=0.1)
    fig.savefig(os.path.join(FIG_DIR, 'fig_fmnist_mean.pdf'), bbox_inches='tight', pad_inches=0.025)
    plt.close(fig)

    specs = [
        ('CEUMFS', 'fig_fmnist_ceumfs', True,  'bilinear'),
        ('AFRC',   'fig_fmnist_afrc',   True,  'bilinear'),
        ('RGWD',   'fig_fmnist_rgwd',   False, 'nearest'),
        ('FSDK',   'fig_fmnist_fsdk',   True,  'bilinear'),
        ('FeAGW',  'fig_fmnist_feagw',  True,  'bilinear'),
    ]

    for key, fname, is_cont, interp in specs:
        w_mean = fm_img(FM_W[key].mean(axis=0))
        w_plot = (w_mean / w_mean.max()) if (is_cont and w_mean.max() > 0) else w_mean

        fig, ax = plt.subplots(figsize=(3.15, 2.75))
        im = ax.imshow(w_plot, cmap='inferno', vmin=0.0, vmax=1.0, interpolation=interp)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.95)
            sp.set_color('#222222')

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_ticks([0.00, 0.25, 0.50, 0.75, 1.00])
        cbar.ax.tick_params(labelsize=11.0)
        cbar.set_label('Normalized Importance', fontsize=12.0, labelpad=4)
        cbar.outline.set_linewidth(0.7)

        fig.tight_layout(pad=0.1)
        fig.savefig(os.path.join(FIG_DIR, f'{fname}.pdf'), bbox_inches='tight', pad_inches=0.025)
        plt.close(fig)


if __name__ == '__main__':
    plot_synthetic()
    plot_fmnist()
