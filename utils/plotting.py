import numpy as np
import networkx as nx

import matplotlib.pyplot as plt
import seaborn as sns

from neuromaps.datasets import fetch_fslr, fetch_annotation
from neuromaps.transforms import mni152_to_fslr
from neuromaps.parcellate import Parcellater
from neuromaps.images import dlabel_to_gifti
from surfplot import Plot
from brainspace.datasets import load_parcellation
from netneurotools import datasets as nntdata

def draw_net(mat, rois, thr=5e-2, node_color=None, axs=None, combs = [['x', 'z'], ['x', 'y'], ['y', 'z']],
             cmap='bwr', figsize=(13,4), width=.8, ewidth=0.2, vmin=None, vmax=None):
    mat_net = (mat+mat.T) / 2
    #np.fill_diagonal(mat_sym, 0)
    
    mat_net[mat_net<thr] = 0

    G = nx.from_numpy_array(mat_net)

    if axs is None: fig, axs = plt.subplots(figsize=figsize, nrows=1, ncols=len(combs))
    
    for idx, comb in enumerate(combs):
        nx.draw(G, pos=rois[comb].values, ax=axs[idx], width=ewidth, linewidths=width, node_color=node_color, edgecolors='k', cmap=cmap, vmin=vmin, vmax=vmax)

    if axs is None:
        plt.tight_layout()
        plt.show()
        
def parcel_to_surface(source_val, parc_name='schaefer', scale=100):
    # Load parcellation
    lh_parc, rh_parc = load_parcellation(parc_name, scale=scale)

    # Project parcel to surface
    lh_source, rh_source = source_val[lh_parc-1], source_val[rh_parc-1]

    # Remove medial wall
    lh_source[lh_parc == 0] = np.nan
    rh_source[rh_parc == 0] = np.nan

    # Return surface data
    return lh_source, rh_source

def lemon_to_schaefer(my_data, info_clust):
    return my_data[info_clust]

def plot_surface(my_data, info_clust,
                 cmap='mako_r', scale=(2, 2), color_range=None, fname=None, plot_cbar=True):
    
    ### Convert from lemon to schaefer
    my_data = lemon_to_schaefer(my_data, info_clust)

    ### Convert from parcel to surface
    data_lh, data_rh = parcel_to_surface(my_data)

    ### Load surface
    surfaces = fetch_fslr()
    lh, rh = surfaces['veryinflated'] # ['midthickness', 'inflated', 'veryinflated', 'sphere', 'medial', 'sulc', 'vaavg']
    
    ### Plot
    # Plot surface
    p = Plot(lh, rh)

    # add data
    p.add_layer({'left': data_lh, 'right': data_rh}, cbar=True, cbar_label=None, cmap=cmap, color_range=color_range)

    # Add schaefer parcellation
    lh_parc, rh_parc = load_parcellation('schaefer', scale=100)
    p.add_layer({'left': lh_parc, 'right': rh_parc}, cmap='gray',
                as_outline=True, cbar=False)
    fig = p.build(scale=scale, colorbar=plot_cbar, cbar_kws={'location': 'right', 'decimals': 1, 'fraction': 0.3, 'fontsize': 8, 'pad': 0.05, 'label_direction': 0})

    if fname is not None:
        plt.savefig(fname, bbox_inches='tight', dpi=500)
        
    return fig