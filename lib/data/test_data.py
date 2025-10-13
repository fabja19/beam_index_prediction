### to avoid relative import problems:  python -m lib.data.test_data from main dir

import unittest
from pathlib import Path
from matplotlib import pyplot as plt
from numpy import ndarray, float32
import numpy as np
import json

from .np_data_utils import t2str, read_image, dict_inputs_channels, load_img, load_gis, load_beam_indices_tx, load_h_matrix_h5, load_tx_position_orientation_h5, load_rm_opt
from .torch_datasets import RMBeamIndicesTX
from .pl_datamodule import LitRMBeamIndicesTX

test_id = (3740, 58210, 'll', 2)
dataset_path = Path('/home/fabianjaensch/code/rml_structured/dataset')
beam_dir = dataset_path / 'all_data_iso_v3/indices_240806-115719'
combined_indices = False
z_max = 32
with open(dataset_path / beam_dir / 'parameters.json', 'r') as f:
    params = json.load(f)
na_tx, ne_tx, down_sampling = params['Na_tx'], params['Ne_tx'], params['down_sampling']


class TestUtils(unittest.TestCase):
    '''Actually we should have a general function  to test type, shape, dtype, max and min for all arrays...'''
    def testReadImage(self) -> None:
        tif_image = read_image(dataset_path / f'img/img_{t2str(test_id[:-1])}.tif')
        png_image = read_image(dataset_path / f'gis/nbuildings_{t2str(test_id[:-1])}.png')
        for img in [tif_image, png_image]:
            self.assertIsInstance(img, ndarray, f'{type(img)=}')
            self.assertTrue(img.dtype==float32, f'{img.dtype=}')
    
    def testLoadImg(self) -> None:
        img = load_img(curr_id=test_id, dataset_path=dataset_path)
        self.assertIsInstance(img, ndarray, f'{type(img)=}')
        self.assertTrue(img.dtype==float32, f'{img.dtype=}')
        self.assertTrue(img.shape==(4, 256, 256), f'{img.shape=}')

    def testLoadGis(self) -> None:
        nbuild, nveg = load_gis(curr_id=test_id, dataset_path=dataset_path, z_max=z_max)
        self.assertGreaterEqual(np.amin(np.minimum(nbuild, nveg)), 0)
        self.assertLessEqual(np.amax(np.maximum(nbuild, nveg)), z_max)
        for arr in [nbuild, nveg]:
            self.assertIsInstance(arr, ndarray, f'{type(arr)=}')
            self.assertTrue(arr.dtype==float32, f'{arr.dtype=}')
            self.assertTrue(arr.shape==(256, 256), f'{arr.shape=}')
        
    def testLoadIndices(self) -> None:
        for comb in [True, False]:
            ind = load_beam_indices_tx(curr_id=test_id, beam_dir=dataset_path / beam_dir, combined_indices=comb, normalize_by=None, txrx='tx')
            self.assertIsInstance(ind, ndarray, f'{type(ind)=}')
            self.assertTrue(ind.dtype==np.int64, f'{ind.dtype=}')
            if comb:
                self.assertLessEqual(np.amax(ind), na_tx * ne_tx)
                self.assertGreaterEqual(np.amin(ind), -1)
                self.assertTrue(ind.shape==(1, 256 // down_sampling, 256 // down_sampling), f'{ind.shape=}')
            else:
                self.assertLessEqual(np.amax(ind), np.maximum(na_tx, ne_tx))
                self.assertGreaterEqual(np.amin(ind), -1)
                self.assertTrue(ind.shape==(2, 256 // down_sampling, 256 // down_sampling), f'{ind.shape=}')

    def testLoadHMatrix(self) -> None:
        h_matrix = load_h_matrix_h5(curr_id=test_id, beam_dir=dataset_path / beam_dir)
        self.assertIsInstance(h_matrix, ndarray, f'{type(h_matrix)=}')
        self.assertTrue(h_matrix.dtype==float32, f'{h_matrix.dtype=}')
        self.assertTrue(h_matrix.shape==(256 // down_sampling, 256 // down_sampling, na_tx, ne_tx), f'{h_matrix.shape=}')

    def testLoadTxPos(self) -> None:
        tx_coords, tx_phi_base = load_tx_position_orientation_h5(curr_id=test_id, dataset_path=dataset_path)
        self.assertIsInstance(tx_coords, ndarray, f'{type(tx_coords)=}')
        self.assertTrue(tx_coords.dtype==np.uint8, f'{tx_coords.dtype=}')
        self.assertTrue(tx_coords.shape==(3,), f'{tx_coords.shape=}')
        self.assertGreaterEqual(np.amin(tx_coords), 0)
        self.assertLessEqual(np.amax(tx_coords[:2]), 255)
        self.assertLessEqual(tx_coords[2], 32)
        self.assertLessEqual(tx_phi_base, np.pi)
        self.assertGreaterEqual(tx_phi_base, -np.pi)

    def testRMOpt(self) -> None:
        rm = load_rm_opt(curr_id=test_id, beam_dir=dataset_path / beam_dir, thresh=0)
        self.assertIsInstance(rm, ndarray, f'{type(rm)=}')
        self.assertTrue(rm.dtype==float32, f'{rm.dtype=}')
        self.assertTrue(rm.shape==(1, 256 // down_sampling, 256 // down_sampling), f'{rm.shape=}')
        self.assertGreaterEqual(np.amin(rm), 0)
        self.assertLessEqual(np.amax(rm), 1)
        
class TestRMBeamIndicesTx(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = RMBeamIndicesTX(
            dataset_path=dataset_path, 
            beam_dir=beam_dir,
            combined_indices=combined_indices,
            input_list=list(dict_inputs_channels.keys()),
            normalize_by=None,
            h_matrix=False,
            z_step=1,
            z_max=32, 
            thresh=0,
            ids=[test_id],
            augmentation=True,
            get_ids=True)

    def testSample(self) -> None:
        inputs, targets, rm, sample_id = self.dataset.__getitem__(0)
        self.assertGreaterEqual(inputs.min(), -1)
        self.assertLessEqual(inputs.max(), 1)
        # for t in targets:
        #     self.assertGreaterEqual(t.min(), -1)
        #     self.assertLessEqual(t.max(), 7)
        self.assertEqual(sample_id, test_id)
        if combined_indices:
            self.assertLessEqual(np.amax(targets), na_tx * ne_tx)
            self.assertGreaterEqual(np.amin(targets), -1)
            self.assertTrue(targets.shape==(1, 256 // down_sampling, 256 // down_sampling), f'{targets.shape=}')
        else:
            self.assertLessEqual(np.amax(targets), np.maximum(na_tx, ne_tx))
            self.assertGreaterEqual(np.amin(targets), -1)
            self.assertTrue(targets.shape==(2, 256 // down_sampling, 256 // down_sampling), f'{targets.shape=}')

        assert all([len(a.shape)==3 for a  in [inputs, targets, rm]]), f'{inputs.shape=}, {targets.shape=}, {rm.shape=}'

        n_rows = 5
        n_cols = (inputs.shape[0] + targets.shape[0] + rm.shape[0] + n_rows - 1) // n_rows
        fig = plt.figure(figsize=(5*n_cols, 4*n_rows))
        ind = 1

        for t, a in dict(inputs=inputs, targets=targets, rm=rm).items():
            for i in range(a.shape[0]):
                fig.add_subplot(n_rows, n_cols, ind)
                plt.imshow(a[i,...])
                plt.colorbar()
                plt.title(t)
                ind += 1

        plt.suptitle(t2str(sample_id))
        path_fig = Path(f'./TEST_{t2str(sample_id)}_{combined_indices=}.png')
        plt.savefig(path_fig)
        print(f'testSample saved to {str(path_fig)}')

class TestLitRMBeamIndicesTx(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = LitRMBeamIndicesTX(
            dataset_path=dataset_path,
            beam_dir=beam_dir,
            combined_indices=combined_indices,
            normalize=False,
            h_matrix=False,
            input_list=list(dict_inputs_channels.keys()),
            z_step=1,
            z_max=32, 
            thresh=0,
            id_file='splits_iso_v3_0.1_0.1_seeds_1_2.json',
            augmentation=True,
            batch_size=32,
            shuffle=True,
            num_workers=8,
            pin_memory=True,
            persistent_workers=True
        )

        for stage in ["fit", "validate", "test", "predict"]:
            self.dataset.setup(stage=stage)

    def testLoaders(self) -> None:
        loaders = {
            'train_dataloader' :   self.dataset.train_dataloader(),
            'val_dataloader' : self.dataset.val_dataloader(),
            'test_dataloader' : self.dataset.test_dataloader(),
            'predict_dataloader' : self.dataset.train_dataloader()
        }
        
        for name_loader, loader in loaders.items():
            batch = next(iter(loader))
            print(f'\n\n{name_loader} : {len(batch)=}\twith elements:')
            for element in batch:
                print(f'{type(element)=}\t', end='')
                try:
                    print(f'{element.shape}')
                except:
                    try:
                        print(f'{len(element)=}')
                    except:
                        continue



if __name__ == "__main__":

    unittest.main()