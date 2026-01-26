# Beam Index Map Prediction in Unseen Environments from Geospatial Data


This is the official implementation of our experiments on learning beam index map estimation from geospatial data and/or images with CNNs, described in our paper "Beam Index Map Prediction in Unseen Environments from Geospatial Data". 

If you find this useful and use our code, please cite our paper:


> [F. Jaensch, G. Caire and B. Demir, "Beam Index Map Prediction in Unseen Environments From Geospatial Data," in IEEE Wireless Communications Letters](https://ieeexplore.ieee.org/document/11363011)
```bibtex
@ARTICLE{11363011,
  author={Jaensch, Fabian and Caire, Giuseppe and Demir, Begüm},
  journal={IEEE Wireless Communications Letters}, 
  title={Beam Index Map Prediction in Unseen Environments From Geospatial Data}, 
  year={2026},
  volume={},
  number={},
  pages={1-1},
  keywords={Tensors;Indexes;Training;Urban areas;Azimuth;Base stations;Vectors;Buildings;Vegetation mapping;Spatial resolution;Convolutional Neural Networks;Machine Learning;MIMO},
  doi={10.1109/LWC.2026.3657504}}
```

<img src="figs/sample_city_map.png" width="150" /> <img src="figs/sample_img.png" width="150" /> <img src="figs/sample_gt.png" width="150" /> <img src="figs/colorbar.png" width="31" />

Dataset sample: City map with Tx position, aerial image, optimal beam index map.

## Requirements

The dataset can be downloaded from [here](https://zenodo.org/uploads/17290206) and is expected to be unpacked in the main directory of this repo.

To install the required packages via conda run:

```
conda env create -f conda_env/env_long.yml
```

The environment has been used on Linux computers with CUDA 12.6 and A100 GPUs. On different OS/hardware, you may need to use the less restrictive file [conda_env/env_short.yml](conda_env/env_short.yml) and/or adjust some package versions.

## Basic Usage

To replicate the experiments from the paper, run this command:

```
python main_cli.py fit --config=<path to config>
```

The configs corresponding to our experiments can be found in the directory [configs](configs). The training procedure will save the results including a model checkpoint, log file, config and Tensorboard log in a subdirectory of the folder [./logs_rework](./logs_rework).

Instead of training from scratch, you can [download](https://zenodo.org/uploads/17290206) the checkpoint and config for the best model we found.

Trained models can be evaluated on the test set by running

```
python main_cli.py test --config=<path to config> --ckpt_path=<path to checkpoint> --trainer.logger.sub_dir=test
```

and inference on the test set is possible with:

```
python main_cli.py predict --config=<path to config> --ckpt_path=<path to checkpoint> --trainer.logger.sub_dir=predict
```

## More options

Arguments for the dataset class (inputs for the model) and hyperparameters of the models and the training procedure can be set with flags. To get an overview of all possible commands, run:

```
python main_cli.py fit --help
python main_cli.py fit --model.help LitUNetDCN
python main_cli.py fit --data.help LitRMBeamIndicesTXRX
```

More information can be found in the documentation of [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) and in particular the [CLI](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html#lightning-cli).

