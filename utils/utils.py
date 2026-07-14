import numpy as np
import pandas as pd

from scipy.linalg import solve_continuous_lyapunov

import os
from scipy.io import loadmat

folder_data = '/data/barzon/effective_connectivity/lemon_EC/'

def load_info(print_summary=True):
    ### Load data
    names = sorted(os.listdir(folder_data))
    atlas = names[0]
    clust_idx = names[1]
    rois = names[2]
    names = names[3:] # remove roi id and atlas
    
    # Load ROIs
    rois = pd.read_csv(folder_data + rois, header=None)
    rois.columns = ['x', 'y', 'z']
    rois['|x|'] = np.abs(rois['x'])
    
    # Load clust_idx
    clust = loadmat(folder_data + clust_idx)['clust_idx_LEMON'].squeeze() -1
    
    # Load one matrix
    data = [loadmat(folder_data + names[0])]
    
    ### Create info dict
    info = {}
    info['TR'] = data[0]['TR'].squeeze()
    
    info['roi_labels'] = np.concatenate( data[0]['node_labels'].squeeze() )
    info['roi_loc'] = rois
    info['clust'] = clust
    
    info['RSNs_labels'] = np.concatenate( data[0]['RSNs_labels'].squeeze() )
    RSNs_bounds = np.append( data[0]['RSNs_bounds'].squeeze()-1, data[0]['A'].shape[0] )
    info['RSNs_size'] = RSNs_bounds[1:] - RSNs_bounds[:-1]
    info['RSNs_LR'] = np.concatenate( [ np.tile(tmp_labl, tmp_size) for tmp_labl, tmp_size in zip(info['RSNs_labels'], info['RSNs_size'])] )
    info['RSNs'] = np.array( [tmp.split('H')[1] for tmp in info['RSNs_LR']] )
    info['RSNs_names'] = np.unique(info['RSNs'])
    info['RSNs_to_int'] = {name: idx for idx, name in enumerate(info['RSNs_names'])}
    info['RSNs_int_array'] = np.array([info['RSNs_to_int'][rsn] for rsn in info['RSNs']])

    if print_summary:
        ### List of variables contained in each data
        print('Data variables:', list( data[0].keys() )[3:], '\n' )

        ### List of info
        print('Info:', list( info.keys() ) )

    return info

def load_lemon():
    ### Load data
    names = sorted(os.listdir(folder_data))
    atlas = names[0]
    clust_idx = names[1]
    rois = names[2]
    names = names[3:] # remove roi id and atlas

    # Load atlas
    # Todo

    # Load data
    ids = np.array( [int( fname.split('.')[0].split('-')[1] ) for fname in names] )
    data = [loadmat(folder_data + fname) for fname in names]
    
    mats = [tmp['A_sparse'] for tmp in data]

    ### Create info dict
    info = {}
    info['names'] = names
    info['ids'] = ids

    return data, mats, info