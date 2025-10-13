from pathlib import Path
import json
import numpy as np
from matplotlib import pyplot as plt
from typing import Type

import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl

from .torch_datasets import RMBeamIndicesTX, RM, RMBeamIndicesTXRX

class LitRM(pl.LightningDataModule):
    '''
    Abstract DataModule, to be subclassed for specific datasets. This is to specify some common parameters and methods and avoid copying.
    '''
    def __init__(self,
        dataset_class   : Type[RM],
        dataset_path    : str | Path = './dataset',
        id_file         : str = 'splits_iso_v3_0.1_0.1_seeds_1_2.json',
        augmentation    : bool = False, 
        ###### params for dataloader
        batch_size      : int = 32,
        shuffle         : bool = True,
        num_workers     : int = 8,
        pin_memory      : bool = True,
        persistent_workers : bool = True,
        **dataset_params
    ) -> None:
        '''
        '''
        super().__init__()

        self.dataset_class = dataset_class

        self.loader_params = dict(
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers
        )

        self.dataset_params = {
            'dataset_path'  :   Path(dataset_path),
            'augmentation' : augmentation,
            'get_ids'   :   False, # overwritten when test and predict loader are generated
            **dataset_params
            }
        
        with open(Path(dataset_path) / id_file, 'r') as f:
            id_data = json.load(f)

        self.train_ids = id_data['train']
        self.val_ids = id_data['val']
        self.test_ids = id_data['test']

        self.in_ch = dataset_class.get_in_ch(**self.dataset_params)

        self.PL_scale = dataset_class.get_PL_scale(**self.dataset_params)

        # to be overridden by subclasses after calling super init
        if not hasattr(self, 'name') or self.name is None:
            self.name = 'LitRM' 

        print(f"prepared dataset {dataset_class}\t{len(self.train_ids)} train / {len(self.val_ids)} val / {len(self.test_ids)} test ids")# \n\nin_ch {self.in_ch}, since dataset_params {self.dataset_params}\n\n")

    def setup(self, stage: str | None = None) -> None:
        ''''
        DESCRIPTION
        '''
        if stage=="fit" or stage is None:
            self.train_set = self.dataset_class(ids=self.train_ids, **self.dataset_params)
            self.val_set = self.dataset_class(ids=self.val_ids, **{**self.dataset_params, 'augmentation' : False})
        elif stage=="validate":
            # self.val_set = self.dataset_class(ids=self.val_ids, **{**self.dataset_params, 'augmentation' : False})
            ###############
            self.val_set = self.dataset_class(ids=self.val_ids, **{**self.dataset_params})
            if self.dataset_params['augmentation']:
                print('\n\ngenerated val set WITH augmentation (this should only happen when manually running validation for testing purposes)\n\n')
            ###############
        elif stage=="test":
            self.test_set = self.dataset_class(ids=self.test_ids, **{**self.dataset_params, 'augmentation' : False, "get_ids" : True, "test" : True})
        elif stage=="predict":
            self.predict_set = self.dataset_class(ids=self.test_ids,**{**self.dataset_params, 'augmentation' : False, "get_ids" : True})
        else:
            raise NotImplementedError(f"stage={stage}") 
    
    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_set, **self.loader_params) # type: ignore

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.val_set, **{**self.loader_params, 'shuffle' : False})

    def test_dataloader(self, shuffle=False, seed=None) -> DataLoader:
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
            print(f'WARNING: setting seed to {seed} for test dataloader, and cudnn to deterministic, compromising performance')
        return DataLoader(self.test_set, **{**self.loader_params, "shuffle" : shuffle})
    
    def predict_dataloader(self) -> DataLoader:
        return DataLoader(self.predict_set, **{**self.loader_params, "shuffle" : False})
    
    def __repr__(self) -> str:
        return self.name
    
class LitRMBeamIndicesTX(LitRM):
    '''Pytorch Lightning DataModule built on top of torch_datasets.RMBeamIndicesTX, child of LitRM.'''
    def __init__(self,
        dataset_path :  Path | str,
        beam_dir : Path | str, 
        ### inputs
        input_list : list[str],
        ### values for scaling and cutting height values
        z_step : int = 1,
        z_max : int = 32,
        ### may be used to cut off lower part of the radio map
        thresh : float = 0,
        **kwargs
        ) -> None:
        self.save_hyperparameters()
        dataset_path = Path(dataset_path)
        beam_dir = Path(beam_dir)
        ### TBD

        with open(beam_dir / 'parameters.json', 'r') as f:
            dataset_params = json.load(f)
        self.down_sampling = dataset_params['down_sampling']
        self.na_tx, self.ne_tx = dataset_params['Na_tx'], dataset_params['Ne_tx']
        self.na_rx, self.ne_rx = None, None
        pg_max, pg_trnc = dataset_params['pg_max'], dataset_params['pg_trnc']
        self.name = 'LitRMBeamIndicesTx'

        super().__init__(
            dataset_class=RMBeamIndicesTX,
            dataset_path=dataset_path,
            beam_dir=beam_dir,
            input_list=input_list,
            z_step=z_step,
            z_max=z_max,
            thresh=thresh,
            pg_max=pg_max,  
            pg_trnc=pg_trnc,
            **kwargs
        )

class LitRMBeamIndicesTXRX(LitRM):
    '''Pytorch Lightning DataModule built on top of torch_datasets.RMBeamIndicesTX, child of LitRM.'''
    def __init__(self,
        dataset_path :  Path | str,
        beam_dir : Path | str, 
        ### inputs
        input_list : list[str],
        ### may be used to cut off lower part of the radio map
        thresh : float,
        ### values for scaling and cutting height values
        z_step : int,
        z_max : int,
        **kwargs
        ) -> None:
        self.save_hyperparameters()
        dataset_path = Path(dataset_path)
        beam_dir = Path(beam_dir)
        ### TBD

        with open(beam_dir / 'parameters.json', 'r') as f:
            dataset_params = json.load(f)
        self.down_sampling = dataset_params['down_sampling']
        self.na_tx, self.ne_tx = dataset_params['Na_tx'], dataset_params['Ne_tx']
        self.na_rx, self.ne_rx = dataset_params['Na_rx'], dataset_params['Ne_rx']
        pg_max, pg_trnc = dataset_params['pg_max'], dataset_params['pg_trnc']
        self.name = 'LitRMBeamIndicesTxRx'

        super().__init__(
            dataset_class=RMBeamIndicesTXRX,
            dataset_path=dataset_path,
            beam_dir=beam_dir,
            input_list=input_list,
            z_step=z_step,
            z_max=z_max,
            thresh=thresh,
            pg_max=pg_max,  
            pg_trnc=pg_trnc,
            **kwargs
        )