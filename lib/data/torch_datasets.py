from typing import Sequence
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from torchvision import disable_beta_transforms_warning
disable_beta_transforms_warning()
import torchvision.transforms.v2 as T
from . import np_data_utils as ut

class RM(Dataset):
    '''
    Generic dataset class for Radio Maps. Defines some logic we use for all different datasets and some methods that have to be defined by subclasses.
    '''
    def __init__(self,
        ids : list,
        dataset_path : str | Path,
        augmentation : bool,
        get_ids : bool,
        **kwargs
    ) -> None:
        '''
        Inputs:
            ids             -   list of ids, ids will be passed to __getsample__ of subclass
            dataset_path    -   where to find the dataset directory
            augmentation    -   whether to use random flips and rotations
            get_ids         -   whether to get sample id with each sample (used in inference)
        '''
        self.ids = ids
        self.dataset_path = Path(dataset_path)
        assert self.dataset_path.is_dir(), f"Please check {dataset_path=}, not a directory."

        if augmentation:
            raise NotImplementedError(f'{augmentation=} not implemented yet. This is not completely straightforward with torchvision, because of the shape of h_matrix.')
            self.transforms = T.Compose([
                ### this combination of transforms allows us to obtain exactly the 8 ways of flipping and rotating that keep the image shape
                T.ToImage(),
                T.ToDtype(torch.float32),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                T.RandomApply([T.RandomRotation((90, 90))], p=0.5),
            ])
        else:
            self.transforms = T.Compose([
                T.ToImage(),
                T.ToDtype(torch.float32),
            ])
        self.get_ids = get_ids

        
    def __len__(self) -> int:
        '''
        Total number of samples.
        '''
        return len(self.ids)
    
    def __getsample__(self, curr_id : tuple) -> tuple | list:
        '''
        Dummy method to be implemented by subclasses. This does the job usually __getitem__ does, but receiving an id from self.ids, which may be e.g. a tuple.
        '''
        raise NotImplementedError('subclasses of RM have to implement __getsample__')
    
    def __getitem__(self, idx : int) -> tuple | list:
        '''
        Calls method __getsample__ that all subclasses have to implement. Applies augmentation and, if requested, adds ids for inference.
        '''
        curr_id = self.ids[idx]
        sample = self.__getsample__(curr_id)


        if self.get_ids:
            return *sample, curr_id
        else:
            return sample

    @staticmethod    
    def get_PL_scale(*args, **kwargs) -> int | float:
        raise NotImplementedError(f'Overwrite get_out_ch in subclasses')
    
    @staticmethod
    def get_in_ch(*args, **kwargs) -> int:
        '''
        Dummy method.
        '''
        raise NotImplementedError('subclasses of RM have to implement get_in_ch')
    
    @staticmethod
    def get_out_ch(*args, **kwargs) -> int:
        raise NotImplementedError(f'Overwrite get_out_ch in subclasses')
    

class RMBeamIndicesTX(RM):
    '''
    Class for a dataset of optimal beam indices.
    '''
    def __init__(self,
        dataset_path : str | Path,
        beam_dir : str | Path,
        ### inputs
        input_list : list[str],
        ### values for scaling and cutting height values
        z_step : int,
        z_max : int,
        ### may be used to cut off lower part of the radio map
        thresh : float,
        pg_max : float,
        pg_trnc : float,
        ### kwargs for super class
        **kwargs
        ) -> None:
        ''' 
        TBD

        Arguments:
        dataset_path    -   str or Path; Path to dataset main folder.        
        beam_dir        -   str, will be appended to dataset_path to find beam index files

        h_matrix        -   if True, 3rd returned object will be the h-matrix, otherwise it will be the RM of the optimal beam pairs

        inputs          -   Several inputs can be turned on by including them as str in the list inputs, all of these are one or several 256 x 256 tensors according to the map
            tx_one_hot          -   tx height in tx position, 0 else        
            ndsms               -   ndsms of buildings and vegetation separately
            ndsm_all            -   one ndsm not separated by classes (mainly used to see how ndsm + image without class labels performs, as this information might be easier to obtain)
            dist2d              -   distance in x-y plance from Tx to each point
            coordinates_ga      -   grid anchor as proposed in RadioTrans paper (https://ieeexplore.ieee.org/document/9753644)
            img                 -   aerial image (RGBI)
            img_rgb             -   aerial image, only RGB channels
            elevation           -   tilt/elevation angle (spherical coordinates)
            azimuth             -   azimuth angle (spherical/cylindrical coordinates)
        z_step          -   int; This is only used for ant_gain_slices and determines to how many meters in z-direction each slice corresponds. The maximum height considered in the 
                            dataset is 32m, so with e.g. z_step=4 we produce 8 slices for the heights 0-4, 4-8,...,28-32
        z_max           -   int; Maximum height value relevant for this dataset. This is used to cut off gis layers above this value and rescale height values linearly from [0, z_max] to [0, 1].
        The output of the get_item method is a tuple of two tensors, first is all inputs stacked along the channel dimension, second one is all optimal beam indices stacked along channel dimension.
        All inputs are normalized and in the case of heights cut to values in the interval [-1,1].
        '''
        self.beam_dir = Path(beam_dir)
        
        for inp in input_list:
            assert inp in ut.dict_inputs_functions.keys(), f'{inp=} not supported/typo'
        self.inputs_list = input_list

        self.z_step = z_step
        self.z_max = z_max
        self.thresh = thresh
        self.pg_max = pg_max
        self.pg_trnc = pg_trnc

        raise NotImplementedError(f'RMBeamIndicesTX has not been updated further, should also only load the H-matrix, not the predefined indices!')

        super().__init__(dataset_path=dataset_path, **kwargs)

    @staticmethod
    def get_PL_scale(pg_max : int | float, pg_trnc : int | float, **kwargs) -> int | float:
        return pg_max - pg_trnc
    
    @staticmethod
    def get_in_ch(input_list : list[str], **kwargs) -> int:
        '''
        Calculates the number of in channels for the network for the given data configuration.
        The way linking of arguments in the CLI works, we have to make this available in the __init__ of the DataModule, therefore we cannot work with the self attributes here.
        **kwargs should contain all requested inputs as keys with a value True, other elements are not used.

        Output  :   int; number of channels of input tensor 
        '''
        in_ch = 0
        for k, v in ut.dict_inputs_channels.items():
            if k in input_list:
                in_ch += v
        return in_ch
    
    @staticmethod
    def get_out_ch(combined_indices : bool, n_ant : tuple, normalize : bool, **kwargs) -> int:
        raise NotImplementedError(f'Calculation of out_ch is now done by the loss function, not the dataset.')
        '''
        Calculates the number of out channels for the network for the given data configuration.
        If normalize is True, we assume regression, otherwise classification.
        This gives the number of channels required for direct classification/regression on the target beam index map, to construct different losses, we may also have to 
        incorporate the radio map and effectively increase the number of out_channels of the network.
        The way linking of arguments in the CLI works, we have to make this available in the __init__ of the DataModule, therefore we cannot work with the self attributes here.
        *args, **kwargs don't do anything, these are just defined so we can throw in the whole configuration of the dataset at once.

        Output  :   int; number of channels of input tensor 
        '''
        # if normalize_by is not None:
        if normalize:
            if combined_indices:
                return 1
            else:
                return 2
        else:
            if combined_indices:
                return np.prod(n_ant) + 1 # type: ignore
            else:
                return np.sum(n_ant) + 2
        
    def __getsample__(self, curr_id : tuple) -> tuple | list:
        nbuild, nveg = ut.load_gis(curr_id=curr_id, dataset_path=self.dataset_path, z_max=self.z_max)
        img = ut.load_img(curr_id=curr_id, dataset_path=self.dataset_path) if any(['img' in i for i in self.inputs_list]) else None
        beam_indices = ut.load_beam_indices_tx(curr_id=curr_id, beam_dir=self.beam_dir)
        # h_matrix = ut.load_h_matrix_h5(curr_id=curr_id, beam_dir=self.beam_dir, pg_max=self.pg_max, pg_trnc=self.pg_trnc, thresh=self.thresh)
        # tx_coords, tx_phi_base = ut.load_tx_position_orientation_h5(curr_id=curr_id, dataset_path=self.dataset_path)
        tx_coords, tx_phi_base, h_matrix = ut.load_tx_position_orientation_h_matrix_h5(curr_id=curr_id, beam_dir=self.beam_dir, pg_max=self.pg_max, pg_trnc=self.pg_trnc, thresh=self.thresh)
        inputs = ut.generate_map_inputs(tx_coords=tx_coords, tx_phi_base=tx_phi_base, nbuild=nbuild, nveg=nveg, z_step=self.z_step, z_max=self.z_max, input_list=self.inputs_list, img=img)

        return inputs, beam_indices, h_matrix
    
class RMBeamIndicesTXRX(RM):
    '''
    Class for a dataset of optimal beam indices.
    '''
    def __init__(self,
        dataset_path : str | Path,
        beam_dir : str | Path,
        ### inputs
        input_list : list[str],
        ### values for scaling and cutting height values
        z_step : int,
        z_max : int,
        ### may be used to cut off lower part of the radio map
        thresh : float,
        pg_max : float,
        pg_trnc : float,
        ### kwargs for super class
        **kwargs
        ) -> None:
        ''' 
        TBD

        Arguments:
        dataset_path    -   str or Path; Path to dataset main folder.        
        beam_dir        -   str, will be appended to dataset_path to find beam index files

        h_matrix        -   if True, 3rd returned object will be the h-matrix, otherwise it will be the RM of the optimal beam pairs

        inputs          -   Several inputs can be turned on by including them as str in the list inputs, all of these are one or several 256 x 256 tensors according to the map
            tx_one_hot          -   tx height in tx position, 0 else        
            ndsms               -   ndsms of buildings and vegetation separately
            ndsm_all            -   one ndsm not separated by classes (mainly used to see how ndsm + image without class labels performs, as this information might be easier to obtain)
            dist2d              -   distance in x-y plance from Tx to each point
            coordinates_ga      -   grid anchor as proposed in RadioTrans paper (https://ieeexplore.ieee.org/document/9753644)
            img                 -   aerial image (RGBI)
            img_rgb             -   aerial image, only RGB channels
            elevation           -   tilt/elevation angle (spherical coordinates)
            azimuth             -   azimuth angle (spherical/cylindrical coordinates)
        z_step          -   int; This is only used for ant_gain_slices and determines to how many meters in z-direction each slice corresponds. The maximum height considered in the 
                            dataset is 32m, so with e.g. z_step=4 we produce 8 slices for the heights 0-4, 4-8,...,28-32
        z_max           -   int; Maximum height value relevant for this dataset. This is used to cut off gis layers above this value and rescale height values linearly from [0, z_max] to [0, 1].
        The output of the get_item method is a tuple of two tensors, first is all inputs stacked along the channel dimension, second one is all optimal beam indices stacked along channel dimension.
        All inputs are normalized and in the case of heights cut to values in the interval [-1,1].
        '''
        self.beam_dir = Path(beam_dir)
        
        for inp in input_list:
            assert inp in ut.dict_inputs_functions.keys(), f'{inp=} not supported/typo'
        self.inputs_list = input_list

        self.z_step = z_step
        self.z_max = z_max
        self.thresh = thresh
        self.pg_max = pg_max
        self.pg_trnc = pg_trnc

        super().__init__(dataset_path=dataset_path, **kwargs)

    @staticmethod
    def get_PL_scale(pg_max : int | float, pg_trnc : int | float, **kwargs) -> int | float:
        return pg_max - pg_trnc
    
    @staticmethod
    def get_in_ch(input_list : list[str], **kwargs) -> int:
        '''
        Calculates the number of in channels for the network for the given data configuration.
        The way linking of arguments in the CLI works, we have to make this available in the __init__ of the DataModule, therefore we cannot work with the self attributes here.
        **kwargs should contain all requested inputs as keys with a value True, other elements are not used.

        Output  :   int; number of channels of input tensor 
        '''
        in_ch = 0
        for k, v in ut.dict_inputs_channels.items():
            if k in input_list:
                in_ch += v
        return in_ch
    
    @staticmethod
    def get_out_ch(*args, **kwargs) -> int:
        raise NotImplementedError(f'Calculation of out_ch is now done by the loss function, not the dataset.')
        
    def __getsample__(self, curr_id : tuple) -> tuple | list:
        nbuild, nveg = ut.load_gis(curr_id=curr_id, dataset_path=self.dataset_path, z_max=self.z_max)
        img = ut.load_img(curr_id=curr_id, dataset_path=self.dataset_path) if any(['img' in i for i in self.inputs_list]) else None
        # h_matrix = ut.load_h_matrix_h5(curr_id=curr_id, beam_dir=self.beam_dir, pg_max=self.pg_max, pg_trnc=self.pg_trnc, thresh=self.thresh)
        # tx_coords, tx_phi_base = ut.load_tx_position_orientation_h5(curr_id=curr_id, dataset_path=self.dataset_path)
        tx_coords, tx_phi_base, h_matrix = ut.load_tx_position_orientation_h_matrix_h5(curr_id=curr_id, beam_dir=self.beam_dir, pg_max=self.pg_max, pg_trnc=self.pg_trnc, thresh=self.thresh)
        inputs = ut.generate_map_inputs(tx_coords=tx_coords, tx_phi_base=tx_phi_base, nbuild=nbuild, nveg=nveg, z_step=self.z_step, z_max=self.z_max, input_list=self.inputs_list, img=img)

        return inputs, h_matrix  # Return Rx indices as well