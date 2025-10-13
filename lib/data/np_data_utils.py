import numpy as np
import h5py
from pathlib import Path
from skimage import io as skio
from typing import Sequence
from numpy.typing import DTypeLike

xy_range = np.arange(256)
xc_base = np.repeat(xy_range.reshape((-1, 1)), repeats=256, axis=1)
yc_base = np.repeat(xy_range.reshape((1, -1)), repeats=256, axis=0)

### generate network inputs as ndarrays from our data
def generate_map_inputs(tx_coords : np.ndarray | Sequence, tx_phi_base : float | np.ndarray, nbuild : np.ndarray, nveg : np.ndarray, z_step : int, z_max : int, input_list : list[str], img : np.ndarray | None) -> np.ndarray:
    '''
    Input: gis and tx data needed for constructing inputs, **kwargs contains all requested inputs as keys with value True. We use the appropriate functions to generate the inputs and then put them together.
    '''
    inputs = []
    for k, v in dict_inputs_functions.items():
        if k in input_list:
            inp = v(tx_coords=tx_coords, tx_phi_base=tx_phi_base, nbuild=nbuild, nveg=nveg, z_step=z_step, z_max=z_max, img=img)
            if not isinstance(inp, np.ndarray):
                inputs.extend(inp)
            else:
                inputs.append(inp)
    inputs = np.stack(inputs, axis=0, dtype=np.float32)
    return inputs

def generate_tx_one_hot(tx_coords : np.ndarray | Sequence, nbuild : np.ndarray, z_max : int, **kwargs) -> np.ndarray:
    tx_one_hot_arr = np.zeros(nbuild.shape, np.float32)
    tx_one_hot_arr[tx_coords[0], tx_coords[1]] = tx_coords[2] / z_max
    return tx_one_hot_arr

def generate_dist2d(tx_coords : np.ndarray | Sequence, **kwargs) -> np.ndarray:
    xt, yt = tx_coords[0], tx_coords[1]
    xc = xc_base - xt
    yc = yc_base - yt
    dist2d = np.sqrt(xc**2 + yc**2)
    return dist2d / np.sqrt(2 * 255**2)

def generate_azimuth(tx_coords : np.ndarray | Sequence, tx_phi_base : float | np.ndarray, nbuild : np.ndarray, **kwargs) -> np.ndarray:
    xc = xc_base.reshape(nbuild.shape) - tx_coords[0]
    yc = yc_base.reshape(nbuild.shape) - tx_coords[1]
    
    phi = np.arctan2(yc, xc)
    ### rotate
    phi = phi - tx_phi_base
    ### correct
    phi = np.where(phi < -1 * np.pi, 2 * np.pi + phi, phi)
    phi = np.where(phi > np.pi, phi - 2 * np.pi, phi)

    return phi / np.pi

def generate_ndsms(nbuild : np.ndarray, nveg : np.ndarray, z_max : int, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    return nbuild / z_max, nveg / z_max

def generate_ndsm_all(nbuild : np.ndarray, nveg : np.ndarray, z_max : int, **kwargs) -> np.ndarray:
    return np.where(nbuild > 0, nbuild, nveg) / z_max

def generate_img(img : np.ndarray, **kwargs)     -> list[np.ndarray]:
    return [img[i,...] / 255 for i in range(4)]

def generate_img_rgb(img : np.ndarray, **kwargs) -> list[np.ndarray]:
    return [img[i,...] / 255 for i in range(3)]

def generate_coords_ga(tx_coords : np.ndarray | Sequence, z_max : int, **kwargs) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xt = tx_coords[0] * np.ones((256, 256))
    yt = tx_coords[1] * np.ones((256, 256))
    zt = tx_coords[2] * np.ones((256, 256))

    return xt / 256, yt / 256, zt / z_max, xc_base / 256, yc_base / 256

### specific for loading our data, i.e. incorporating the datatypes and directory structure we are using
def load_img(curr_id : Sequence, dataset_path : Path) -> np.ndarray:
    return  read_image(dataset_path / "img" / "img_{}_{}_{}.tif".format(*curr_id[:3]))

def load_gis(curr_id : Sequence, dataset_path : Path, z_max : int) -> tuple[np.ndarray, np.ndarray]:
    '''
    Load and normalize nDSMs.
    '''
    nbuild = np.minimum(read_image(dataset_path / "gis" / "nbuildings_{}_{}_{}.png".format(*curr_id[:3])), z_max)
    nveg = np.minimum(read_image(dataset_path / "gis" / "nveg_{}_{}_{}.png".format(*curr_id[:3])), z_max)
    
    return nbuild, nveg

def load_beam_indices_tx(curr_id : Sequence, beam_dir : Path) -> np.ndarray:
    ''''
    Load optimal beam indices, either separated in azimuth and elevation.
    '''
    ind = [read_image(beam_dir / f'{t2str(curr_id)}_tx_{ae}.png', dtype=np.int64) for ae in ['azimuth', 'elevation']]
    for i in ind:
        i[i==255] = -1
    ind = np.stack(ind, axis=0)
    return ind

def load_beam_indices_txrx(curr_id : Sequence, beam_dir : Path) -> np.ndarray:
    ''''
    Load optimal beam indices, only azimuth needed currently for rx.
    '''
    ind = [read_image(beam_dir / f'{t2str(curr_id)}_tx_{ae}.png', dtype=np.int64) for ae in ['azimuth', 'elevation']]
    ind.extend([read_image(beam_dir / f'{t2str(curr_id)}_rx_{ae}.png', dtype=np.int64) for ae in ['azimuth']])
    for i in ind:
        i[i==255] = -1
    ind = np.stack(ind, axis=0)
    return ind

def load_h_matrix_h5(curr_id : Sequence, beam_dir : Path, pg_max : float | None, pg_trnc : float | None, thresh : float | None) -> np.ndarray:
    with h5py.File(beam_dir / f'{t2str(curr_id)}.h5', 'r') as f:
        h_matrix = np.expand_dims(f['h_matrix'][...].astype(np.float32), 0) # type: ignore
    if pg_max is not None and pg_trnc is not None:
        h_matrix = dBm_to_gray(W_to_dBm(h_matrix), pg_max=pg_max, pg_trnc=pg_trnc, thresh=thresh)
    return h_matrix # type: ignore

def load_tx_position_orientation_h5(curr_id : Sequence, dataset_path : Path) -> tuple[np.ndarray, float]:
    with h5py.File(dataset_path / 'all_data_iso_v3' / f'{t2str(curr_id)}.h5', 'r') as f:
        # tx_coords = f['tx_coords'][...].astype(np.float32)
        tx_coords = f['tx_coords'][...].astype(np.uint8) # type: ignore
        com = f['com'][...].astype(np.float32) # type: ignore
        tx_phi_base = np.arctan2(tx_coords[1] - com[1], tx_coords[0] - com[0])
    return tx_coords, tx_phi_base # type: ignore

def load_tx_position_orientation_h_matrix_h5(curr_id : Sequence, beam_dir : Path, pg_max : float | None, pg_trnc : float | None, thresh : float | None) -> tuple[np.ndarray, float, np.ndarray]:
    with h5py.File(beam_dir / f'{t2str(curr_id)}.h5', 'r') as f:
        tx_coords = f['tx_coords'][...].astype(np.uint8) # type: ignore
        com = f['com'][...].astype(np.float32) # type: ignore
        tx_phi_base = np.arctan2(tx_coords[1] - com[1], tx_coords[0] - com[0])
        h_matrix = np.expand_dims(f['h_matrix'][...].astype(np.float32), 0) # type: ignore
    if pg_max is not None and pg_trnc is not None:
        h_matrix = dBm_to_gray(W_to_dBm(h_matrix), pg_max=pg_max, pg_trnc=pg_trnc, thresh=thresh)
    return tx_coords, tx_phi_base, h_matrix # type: ignore

def load_rm_opt(curr_id : Sequence, beam_dir : Path, thresh : float) -> np.ndarray:
    assert thresh < 1 and thresh >=0, f'{thresh=} not in [0,1)'
    return np.expand_dims(np.maximum((read_image(beam_dir / f'pl_opt_{t2str(curr_id)}.png') / 255 - thresh) / (1 - thresh), 0), 0)
    
### more general functions
def read_image(path : str | Path, dtype : DTypeLike = np.float32) -> np.ndarray: 
    '''
    Reads image, adjust axes if needed.
    '''
    img = skio.imread(path).astype(dtype=dtype)
    if len(img.shape)==3:
        img = np.transpose(img, (2, 0, 1))
    return img

def t2str(t : Sequence) -> str:
    '''
    Converts tuple to string, used to store samples in dict and to load data.
    '''
    return '_'.join([str(i) for i in t])

### functions for conversion betweeen power scales
def dBm_to_W(x : np.ndarray) -> np.ndarray:
    return 10**((x - 30) / 10)

def dBm_to_gray(x : np.ndarray, pg_max : float, pg_trnc : float, thresh : float | None) -> np.ndarray:
    x = (np.clip(x, pg_trnc, pg_max) - pg_trnc) / (pg_max - pg_trnc)
    if thresh is not None:
        x = np.maximum(0, (x - thresh) / (1 - thresh))
    return x

def gray_to_dBm(y: np.ndarray, pg_max: float, pg_trnc: float, thresh: float | None) -> np.ndarray:
    if thresh is not None:
        y = y * (1 - thresh) + thresh
    x = y * (pg_max - pg_trnc) + pg_trnc
    return x

def W_to_dBm(x : np.ndarray) -> np.ndarray:
    with np.errstate(divide='ignore'):
        return np.log10(x) * 10 + 30

### some dictionaries to store stuff, in order to keep the code above cleaner
dict_inputs_channels = {
    'tx_one_hot'    :   1,
    'dist2d'    :   1,
    'azimuth'   :   1,
    'ndsms' :   2,
    'ndsm_all'  :   1,
    # 'elevation' :   3,
    'img_rgb'   :   3,
    'img'   :   4,
    'coords_ga' :   5
}

dict_inputs_functions = {
    'tx_one_hot'    :   generate_tx_one_hot,
    'ndsms' :   generate_ndsms,
    'ndsm_all'  :   generate_ndsm_all,
    'img'   :   generate_img,
    'img_rgb'   :   generate_img_rgb,
    'dist2d'    :   generate_dist2d,
    'azimuth'   :   generate_azimuth,
    # 'elevation' :   generate_elevation,
    'coords_ga' :   generate_coords_ga,    
}