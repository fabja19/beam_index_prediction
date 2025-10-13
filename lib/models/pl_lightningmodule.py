import yaml
from matplotlib import pyplot as plt, rcParams
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
rcParams.update({'figure.max_open_warning': 0})
from typing import Sequence
from pathlib import Path
import time
from skimage import io
import numpy as np

import torch
from torch import nn, Tensor
from torch.optim.optimizer import Optimizer
import pytorch_lightning as pl
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassJaccardIndex, MulticlassPrecision, Dice
from torchmetrics.segmentation import GeneralizedDiceScore, MeanIoU

from . import torch_layers 
from .. import torch_losses
import pandas as pd
import h5py


class LitCNN(pl.LightningModule):
    '''
    Class defining the training, testing etc logic around the models.
    Takes an arbitrary nn.Module defining the architecture, for specific models we can subclass LitCNN and pass the corresponding model.
    '''
    def __init__(self, 
        model : nn.Module,
        loss_fn : torch_losses.LossAbstract,
        lr : float = 1e-4, 
        optimizer : str = "Adam",
        optimizer_params : dict = {},
        scheduler : str | None = 'ReduceLROnPlateau',
        scheduler_params : dict[str, int | float | bool | str] | None = dict(
            threshold=1e-4, 
            patience=4, 
            # verbose=True,
            threshold_mode='abs'
        ),
        scheduler_interval : str = "epoch",
        scheduler_frequency : int = 1,
        channels_last : bool = True,
        model_weights : str | None = None,
        previous_model  :   str | None = None,
        train_previous_model    :   bool = False,
        pred_dir : str | None = None,
        gt_dir : str | None = None,
        **kwargs_tracking
        ) -> None:
        '''
        Inputs:
            model               -   the torch model to be used
            PL_scale            -  based on the dataset, only to convert grayscale loss/error to dB
            lr                  -  base learning rate
            optimizer           -  optimizer name
            optimizer_params    -  parameters for initialization of optimizer
            scheduler           -  scheduler name 
            scheduler_params    -  parameters for initialization of scheduler
            scheduler_interval, scheduler_frequency - define how PL handles the scheduler (change e.g. for annealing)
            loss_fn             -  function to calculating loss, subclass of nn.Module, given as string for CLI and logging to work properly
            channels_last       -  use channels_last tensor layout
            model_weights       -  path to checkpoint to load only weights but nothing else saved in the checkpoint (e.g. optimizer states)
            previous_model      -  log directory of an existing model that shall be used before the current one (curriculum training as in RadioUNet)
            train_previous_model-  whether to train the previous_model as well or not (freeze it)
            **kwargs_tracking   -  not used, only to track other parameters (e.g. from the dataset) with tensorboard   
        '''
        super().__init__()
        if previous_model is not None:
            print(f'LitCNN previous: {previous_model}')
        self.save_hyperparameters(ignore=['model'])
        self.model = model
        if model_weights is not None:
            weights = torch.load(Path(model_weights))['state_dict']
            ### remove the "model." in the beginning
            self.model.load_state_dict({k[6:] : v for k, v in weights.items()})
        self.model_weights = model_weights
        self.loss_fn = loss_fn
        # self.PL_scale = PL_scale
        self.lr = lr 
        self.optimizer = optimizer
        self.optimizer_params = optimizer_params
        self.scheduler = scheduler
        self.scheduler_params = scheduler_params
        self.scheduler_interval = scheduler_interval
        self.scheduler_frequency = scheduler_frequency

        
        self.channels_last = channels_last

        if previous_model is None:
            self.previous = previous_model
        else:
            self.previous, _ = load_model_from_dir(previous_model)
            if not train_previous_model:
                self.previous.freeze()

        ### print unused params to the log/terminal to allow recognizing errors, in particular arguments not understood due to typos, and to pass e.g. params from the dataset to Tensorboard
        if kwargs_tracking:
            print(f"\nunused params in LitCNN: {kwargs_tracking}\n")

        self.train_losses = []
        self.val_losses = []

        nant = loss_fn.nant
        self.metrics_gain = MetricCollection( {
                'top-1_gain' :   torch_losses.MetricGainIndicesAvg(top_k=1),
                'top-2_gain' :   torch_losses.MetricGainIndicesAvg(top_k=2),
                'top-3_gain' :   torch_losses.MetricGainIndicesAvg(top_k=3),
                'top-5_gain' :   torch_losses.MetricGainIndicesAvg(top_k=5),
                'top-7_gain' :   torch_losses.MetricGainIndicesAvg(top_k=7),
                'top-10_gain' :   torch_losses.MetricGainIndicesAvg(top_k=10),
                })
        self.metrics_max = MetricCollection({
                'F1-score'    :   MulticlassF1Score(num_classes=nant, average='micro'),
                'Jaccard' :   MulticlassJaccardIndex(num_classes=nant, average='micro'),
                'prec'  :   MulticlassPrecision(num_classes=nant, average='micro'),
                'dice'    :   Dice(num_classes=nant, average='micro'),
                # 'gen_dice'   :   GeneralizedDiceScore(num_classes=nant), 
                # 'meanIoU' :   MeanIoU(num_classes=nant)
                })
        self.metrics_prob = MetricCollection( {
                'top-1_acc' :   MulticlassAccuracy(num_classes=nant, top_k=1, average='micro'),
                'top-2_acc' :   MulticlassAccuracy(num_classes=nant, top_k=2, average='micro'),
                'top-3_acc' :   MulticlassAccuracy(num_classes=nant, top_k=3, average='micro'),
                'top-5_acc' :   MulticlassAccuracy(num_classes=nant, top_k=5, average='micro'),
                'top-7_acc' :   MulticlassAccuracy(num_classes=nant, top_k=7, average='micro'),
                'top-10_acc' :   MulticlassAccuracy(num_classes=nant, top_k=10, average='micro'),
                })#.to(self.device)
        
        self.pos_pixels = []
        self.test_ids = []
        self.pred_dir = pred_dir
        self.gt_dir = gt_dir

    def __repr__(self) -> str:
        if hasattr(self, "name"):
            return self.name
        else:
            return "LitCNN"

    def forward(self, x : Tensor) -> Tensor:
        if self.previous is not None:
            x = torch.cat([x, self.previous(x)], dim=-3)
        return self.model(x)

    def training_step(self, batch : tuple[Tensor, Tensor], batch_idx : int) -> Tensor:
        
        inputs, h_matrix = batch
        output = self(inputs)
        loss = self.loss_fn(output, h_matrix, return_prediction=False)

        loss_detached_cpu = loss.detach().cpu()
        self.log("loss_train_it", loss_detached_cpu, batch_size=inputs.shape[0], on_step=True, prog_bar=True)
        self.log("loss_train_avg", loss_detached_cpu, batch_size=inputs.shape[0], on_epoch=True, on_step=False)

        self.train_losses.append(loss_detached_cpu)

        return loss

    def validation_step(self, batch : tuple[Tensor, Tensor], batch_idx : int) -> Tensor:
        inputs, h_matrix = batch
        output = self(inputs)
        loss, prediction = self.loss_fn(output, h_matrix, return_prediction=True)
        loss = loss.detach().cpu()

        self.log("loss_val_avg", loss, batch_size=h_matrix.shape[0], on_epoch=True, prog_bar=True)
        self.val_losses.append(loss)
        
        if self.logger is not None:
            try:
                h_flat = h_matrix.flatten(4)
                target_flat = torch.argmax(h_flat, -1, keepdim=True)
                probs_flat = torch.permute(prediction['probs'], (0, 5, 6, 1, 2, 3, 4)).unsqueeze(1).flatten(4)
                valid_flat = torch.any(h_flat > 0, -1, keepdim=True)
            except Exception as e:
                error_message = str(e)
                for k, v in prediction.items():
                    error_message += f'{k=}:\t{v.shape=}\n'
                raise Exception(error_message)

                
            self.metrics_prob.update(preds=probs_flat[valid_flat.expand(-1, -1, -1, -1, probs_flat.shape[-1])].reshape(-1, probs_flat.shape[-1]), target=target_flat[valid_flat].squeeze(-1))
            self.metrics_gain.update(pred_probs=probs_flat, h_matrix=h_flat)            
            self.metrics_max.update(torch.argmax(probs_flat, -1, keepdim=True)[valid_flat], target_flat[valid_flat])

            if batch_idx==0:
                fig_list = show_samplesv2(tensor_dict={k : v for k, v in prediction.items() if not 'prob' in k}, 
                    batch_ids=range(min(inputs.shape[0], 20)), cut=False)
                self.logger.experiment.add_figure(f"val_samples", fig_list, global_step=self.current_epoch) # type: ignore
                plt.close('all')

        return loss
        
    def test_step(self, batch : tuple[Tensor, Tensor, list[list]] | tuple[Tensor, Tensor, list], batch_idx : int) -> None:
        inputs, h_matrix, map_id = batch
        output = self(inputs)
        loss, prediction = self.loss_fn(output, h_matrix, return_prediction=True)
        loss = loss.detach().cpu()
        
        try:
            h_flat = h_matrix.flatten(4)
            target_flat = torch.argmax(h_flat, -1, keepdim=True)
            probs_flat = torch.permute(prediction['probs'], (0, 5, 6, 1, 2, 3, 4)).unsqueeze(1).flatten(4)
            valid_flat = torch.any(h_flat > 0, -1, keepdim=True)
        except Exception as e:
            error_message = str(e)
            for k, v in prediction.items():
                error_message += f'{k=}:\t{v.shape=}\n'
            raise Exception(error_message)

            
        prob_preds = probs_flat[valid_flat.expand(-1, -1, -1, -1, probs_flat.shape[-1])].reshape(-1, probs_flat.shape[-1])
        prob_target = target_flat[valid_flat].squeeze(-1)
        gain_preds = probs_flat
        gain_target = h_flat
        max_preds = torch.argmax(probs_flat, -1, keepdim=True)[valid_flat]
        max_target = target_flat[valid_flat]

        # print(f'{prob_preds.shape=}\n{prob_target.shape=}\n{gain_preds.shape=}\n{gain_target.shape=}\n{max_preds.shape=}\n{max_target.shape=}\n\n\n')

        self.test_metrics_prob.update(preds=prob_preds, target=prob_target)
        self.test_metrics_gain.update(pred_probs=gain_preds, h_matrix=gain_target)            
        self.test_metrics_max.update(max_preds, max_target)

        # if batch_idx==0:
        #     fig_list = show_samplesv2(tensor_dict={k : v for k, v in prediction.items() if not 'prob' in k}, 
        #         batch_ids=range(min(inputs.shape[0], 20)), cut=False)
        #     self.logger.experiment.add_figure(f"test_samples", fig_list, global_step=self.current_epoch) # type: ignore
        #     plt.close('all')

        sample_metrics_list = []
        for b in range(inputs.shape[0]):
            sample_metrics_list.append({
                    'sample_id' : ['_'.join([map_id[i][b] for i in range(len(map_id))])]
                }
            )
            
            for k, v in self.test_metrics_prob_sample.items():
                sample_metrics_list[-1][k] = v(preds=probs_flat[b:b+1,...][valid_flat[b:b+1,...].expand(-1, -1, -1, -1, probs_flat.shape[-1])].reshape(-1, probs_flat.shape[-1]), target=target_flat[b:b+1,...][valid_flat[b:b+1,...]].squeeze(-1)).item()
                v.reset()
            for k, v in self.test_metrics_gain_sample.items():
                sample_metrics_list[-1][k] = v(pred_probs=gain_preds[b:b+1,...], h_matrix=gain_target[b:b+1,...]).item()
                v.reset()
            for k, v in self.test_metrics_max_sample.items():
                sample_metrics_list[-1][k] = v(preds=torch.argmax(probs_flat[b:b+1,...], -1, keepdim=True)[valid_flat[b:b+1,...]], target=target_flat[b:b+1,...][valid_flat[b:b+1,...]]).item()
                v.reset()
        if self.sample_metrics_df is None:
            self.sample_metrics_df = pd.DataFrame(sample_metrics_list).set_index('sample_id')
        else:
            self.sample_metrics_df = pd.concat(
                [self.sample_metrics_df, pd.DataFrame(sample_metrics_list).set_index('sample_id')],
                ignore_index=False)

        return loss

    def predict_step(self, batch : tuple[Tensor, Tensor, list[list]] | tuple[Tensor, Tensor, list], batch_idx : int) -> None:
        assert self.pred_dir is not None
        pred_dir = Path(self.pred_dir)
        pred_dir.mkdir(exist_ok=True)
        if self.gt_dir is not None:
            gt_dir = Path(self.gt_dir)
            gt_dir.mkdir(exist_ok=True)
        else:
            gt_dir = None

        inputs, h_matrix, map_id = batch
        output = self(inputs)
        loss, prediction = self.loss_fn(output, h_matrix, return_prediction=True)
        loss = loss.detach().cpu()
        
        try:
            h_flat = h_matrix.flatten(4)
            target_flat = torch.argmax(h_flat, -1, keepdim=True)
            valid_flat = torch.any(h_flat > 0, -1, keepdim=True)
            probs_flat = torch.permute(prediction['probs'], (0, 5, 6, 1, 2, 3, 4)).unsqueeze(1).flatten(4)
        except Exception as e:
            error_message = str(e)
            for k, v in prediction.items():
                error_message += f'{k=}:\t{v.shape=}\n'
            raise Exception(error_message)

        # top1_ind = torch.argmax(probs_flat, -1, keepdim=True)
        # top5_ind = torch.topk(probs_flat, 5, -1)[1]
        # top10_ind = torch.topk(probs_flat, 10, -1)[1]

        titles = ['_'.join([map_id[i][b] for i in range(len(map_id))]) for b in range(probs_flat.shape[0])]
        # sample_dict = {}
        # sample_dict['target_classes'] = torch.where(valid_flat, target_flat, torch.nan).squeeze(-1)
        # sample_dict['predicted_classes'] = torch.where(valid_flat, top1_ind, torch.nan).squeeze(-1)
        # sample_dict['correct_top1'] = torch.where(valid_flat, top1_ind==target_flat, torch.nan).squeeze(-1)
        # sample_dict['correct_top5'] = torch.where(valid_flat, torch.any((top5_ind==target_flat), dim=-1, keepdim=True).to(torch.float), torch.nan).squeeze(-1)
        # sample_dict['correct_top10'] = torch.where(valid_flat, torch.any((top10_ind==target_flat), dim=-1, keepdim=True).to(torch.float), torch.nan).squeeze(-1)
        # gain_target = torch.amax(h_flat, -1, keepdim=True)
        # gain_top1 = torch.take_along_dim(h_flat, top1_ind, -1)
        # sample_dict['gain_diff_top1'] = torch.where(valid_flat, (gain_top1 - gain_target) * 87, torch.nan).squeeze(-1)
        # gain_top5 = torch.take_along_dim(h_flat, top5_ind, -1)
        # gain_top5_max = torch.amax(gain_top5, -1, keepdim=True)
        # # print(f'{valid_flat.shape=}\n{gain_top5_max.shape=}\n{gain_target.shape=}')
        # sample_dict['gain_diff_top5'] = torch.where(valid_flat, (gain_top5_max - gain_target) * 87, torch.nan).squeeze(-1)
        # gain_top10 = torch.take_along_dim(h_flat, top10_ind, -1)
        # gain_top10_max = torch.amax(gain_top10, -1, keepdim=True)
        # sample_dict['gain_diff_top10'] = torch.where(valid_flat, (gain_top10_max - gain_target) * 87, torch.nan).squeeze(-1)
        # show_samplesv2(sample_dict, filename=pred_dir / str(batch_idx), titles=titles)

        ####
        pred_file = pred_dir / f'batch{batch_idx}_probs_flat.h5'
        if not pred_file.is_file():
            with h5py.File(pred_file, 'w') as f:
                f.create_dataset('probs_flat', data=probs_flat.cpu().numpy(), dtype=np.float16)
                f.create_dataset('sample_ids', data=titles)
        
        if gt_dir is not None:
            gt_file = gt_dir / f'batch{batch_idx}_h_flat.h5'
            if not gt_file.is_file():
                with h5py.File(gt_file, 'w') as f:
                    f.create_dataset('h_flat', data=h_flat.cpu().numpy(), dtype=np.float16)                   
                    f.create_dataset('sample_ids', data=titles)
        ####

    def on_train_epoch_start(self) -> None:
        self.train_losses = []

    def on_validation_epoch_start(self) -> None:
        self.val_losses = []

    def on_test_epoch_start(self) -> None:
        self.test_ids = []

        self.test_metrics_prob = self.metrics_prob.clone()
        self.test_metrics_gain = self.metrics_gain.clone()
        self.test_metrics_max = self.metrics_max.clone()

        self.test_metrics_prob.reset()
        self.test_metrics_gain.reset()
        self.test_metrics_max.reset()

        # I believe that we cannot use the previously defined metrics, which calculate values averaged over the whole test set, also for single samples, so we clone again
        self.test_metrics_prob_sample = self.test_metrics_prob.clone()
        self.test_metrics_gain_sample = self.test_metrics_gain.clone()
        self.test_metrics_max_sample = self.test_metrics_max.clone()

        self.sample_metrics_df = None

    def on_train_epoch_end(self) -> None:
        '''Add average losses of this epoch to the log file and check whether val loss improved.'''
        ### in case we continue training from a checkpoint, this hook gets triggered before training actually starts again
        if len(self.train_losses)==0:
            return
        avg_loss_train = float(torch.mean(torch.stack(self.train_losses)))
        avg_loss_val = float(torch.mean(torch.stack(self.val_losses))) if len(self.val_losses) > 0 else 1e5
        

        ### we are using "loss_val_avg" to track the avg loss over all epochs
        ### hp_metric is instead used to track the best avg loss so far
        if avg_loss_val < self.best_val[0]:
            self.best_val = (avg_loss_val, self.current_epoch)
        self.log('hp_metric', self.best_val[0])

        self.log_dict(self.metrics_gain)
        self.log_dict(self.metrics_max)
        self.log_dict(self.metrics_prob)

        if self.trainer.log_dir is not None:
            with open(Path(self.trainer.log_dir) / "log_file.txt", "a", encoding='utf-8') as f:
                f.write(f'Epoch\t{self.current_epoch}/{self.trainer.max_epochs}\t{time.strftime("%d.%m.%y-%H:%M:%S")}\t\ttrain: {avg_loss_train:.7f}\t\tval: {avg_loss_val:.7f} (best: {self.best_val[0]:.7f} in ep. {self.best_val[1]})\t\tlr: {self.trainer.optimizers[0].param_groups[0]["lr"]:.7f}\n')

    def on_test_epoch_end(self) -> None:
        '''
        Add average losses of this epoch to the log file and TB.
        '''
        torch.set_printoptions(precision=6)
        if not hasattr(self.trainer, 'log_dir') or self.trainer.log_dir is None:
            print(f'on_test_epoch_end: trainer has no log_dir or is None, cannot save results')
            return
        save_dir = Path(self.trainer.log_dir)

        # print(f'\n\ntest log TBD!\n\n')
        with open(save_dir / "log_file_test.txt", "a", encoding='utf-8') as f:
            f.write(f'Test \t{time.strftime("%d.%m.%y-%H:%M:%S")}\nmetrics\n\n')
            ### calculate averages, save to test_log
            for k, v in (self.test_metrics_prob.compute() | self.test_metrics_gain.compute() | self.test_metrics_max.compute()).items(): # type: ignore
                message = f'{k}:\t{v}\n'
                print(message)
                f.write(message)



        if self.sample_metrics_df is not None:
            self.sample_metrics_df.to_csv(save_dir / "metrics_per_sample.csv")#, index=False)

        print(f'log_file:\t{save_dir / "log_file_test.txt"}\nmetrics_file: {save_dir / "metrics_per_sample.csv"}')

        # plot CDF of test loss
        # plt.figure()
        # plt.ecdf(df['test_loss'])
        # plt.savefig(save_dir / "errors_cdf.png")

    def configure_optimizers(self) -> dict[str, dict]: # type: ignore
        if hasattr(torch.optim, self.optimizer):
            opt_class = getattr(torch.optim, self.optimizer)
            opt = opt_class(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.lr, **self.optimizer_params)
            if self.scheduler is None:
                return {'optimizer' : opt}
            elif hasattr(torch.optim.lr_scheduler, self.scheduler):
                sched_class = getattr(torch.optim.lr_scheduler, self.scheduler)
                sched = sched_class(opt, **self.scheduler_params) if self.scheduler_params is not None else sched_class(opt)
                return {
                "optimizer" : opt,
                "lr_scheduler" : {
                        "scheduler" : sched,
                        "interval" : self.scheduler_interval,
                        "frequency": self.scheduler_frequency,
                        "monitor": "loss_val_avg",
                        "strict": True,
                        "name": "lr"
                    }
                }
            else:
                raise ValueError(f"scheduler {self.scheduler} not found")        
        else:
            raise ValueError(f"optimizer {self.optimizer} not found")

    def optimizer_zero_grad(self, epoch: int, batch_idx: int, optimizer: Optimizer) -> None:
        optimizer.zero_grad(set_to_none=True)
    
    def on_before_batch_transfer(self, batch: tuple, dataloader_idx: int) -> tuple:
        ### can we do a nicer check here?
        if self.channels_last:
            for inp in batch:
                if isinstance(inp, torch.Tensor) and inp.dim() == 4:
                    try:
                        inp = inp.to(memory_format=torch.channels_last)
                    except RuntimeError as e:
                        raise RuntimeError(f'{e}, shape {inp.shape}')
        
        return batch

    # def on_test_start(self) -> None:
    #     self.test_metrics_comb = self.metrics_max_comb.clone(prefix='test_comb_')
    #     if self.metrics_max_tx is not None:
    #         self.test_metrics_tx = self.metrics_max_tx.clone(prefix='test_tx_')
    #     if self.metrics_max_rx is not None:
    #         self.test_metrics_rx = self.metrics_max_rx.clone(prefix='test_rx_')
    #     self.test_metrics_prob_comb = self.metrics_prob_comb.clone(prefix='test_prob_comb_')
    #     if self.metrics_prob_tx is not None:
    #         self.test_metrics_prob_tx = self.metrics_prob_tx.clone(prefix='test_prob_tx_')
    #     if self.metrics_prob_rx is not None:
    #         self.test_metrics_prob_rx = self.metrics_prob_rx.clone(prefix='test_prob_rx_')
    #     self.test_metrics_prob_h = self.metrics_prob_h.clone(prefix='test_prob_h_')
    #     if self.channels_last:
    #         self = self.to(memory_format=torch.channels_last)
    
    def on_validation_start(self) -> None:
        if self.channels_last:
            self = self.to(memory_format=torch.channels_last)

    def on_predict_epoch_start(self) -> None:
        self.predict_dir = Path(self.trainer.logger.log_dir).parent / 'predictions' # type: ignore
        self.predict_dir.mkdir(exist_ok=True)
        self.start_time = time.time()

    # def on_predict_epoch_end(self) -> None:
    #     time_diff = time.time() - self.start_time
    #     days = int(time_diff // (24 * 60 * 60))
    #     left = time_diff % (24 * 60 * 60)
    #     hours = int(left // (60 * 60))
    #     left = left % (60 * 60)
    #     mins = int(left // 60)
    #     secs = int(left % 60)
        # if self.trainer.log_dir is not None: ##could be None in fast_dev_run
        #     with open(Path(self.trainer.log_dir) / "log_file_predict.txt", "a", encoding='utf-8') as f:
        #         f.write(message)
        # print(message)

    def on_fit_start(self) -> None:
        ### store best val loss and corresponding epoch
        self.best_val = (1e5, -1)

        ### store all the losses for a single train, validation epoch to calculate average afterwards
        ### reset them here in case we load an already trained model
        self.train_losses = []
        self.val_losses = []

        # self.val_metrics_azi, self.val_metrics_ele, self.val_metrics_comb, self.val_metrics_prob, self.val_metrics_prob_h = self.metrics_max.clone(prefix='val_azi_'), self.metrics_max.clone(prefix='val_ele_'), self.metrics_max.clone(prefix='val_comb_'), self.metrics_prob.clone(prefix='val_prob_'), self.metrics_prob_h.clone(prefix='val_prob_h_')
        # self.val_metrics_comb, self.val_metrics_prob, self.val_metrics_prob_h = self.metrics_max.clone(prefix='val_comb_'), self.metrics_prob.clone(prefix='val_prob_'), self.metrics_prob_h.clone(prefix='val_prob_h_')
        
        self.start_time = time.time()

        if self.channels_last:
            self = self.to(memory_format=torch.channels_last)

        message = f"\ntraining started at {time.strftime('%y%m%d-%H:%M:%S')}\n"
        if self.model_weights is not None:
            message = f'\nLoaded weights from {self.model_weights}\n' + message
        if self.trainer.log_dir is not None: ##could be None in fast_dev_run
            message += f'saving to {self.trainer.log_dir}\n'
            with open(Path(self.trainer.log_dir) / "log_file.txt", "a", encoding='utf-8') as f:
                f.write(message)
        print(message)
        print(f'Optimizers: {self.optimizers()}\tSchedulers: {self.lr_schedulers()}')

    def on_fit_end(self) -> None:
        time_diff = time.time() - self.start_time
        days = int(time_diff // (24 * 60 * 60))
        left = time_diff % (24 * 60 * 60)
        hours = int(left // (60 * 60))
        left = left % (60 * 60)
        mins = int(left // 60)
        secs = int(left % 60)
        message = f"training ended at {time.strftime('%y%m%d-%H:%M:%S')} after {days} days, {hours}:{mins}:{secs}\nbest loss:\t{self.best_val[0]} in epoch {self.best_val[1]}"
        if self.trainer.log_dir is not None: ##could be None in fast_dev_run
            with open(Path(self.trainer.log_dir) / "log_file.txt", "a", encoding='utf-8') as f:
                f.write(message)
        print(message)

def load_model_from_dir(previous_model_dir : Path | str) -> tuple[nn.Module, dict]: 
    import yaml
    sub_dir = list(Path(previous_model_dir).iterdir())
    if not len(sub_dir)==1:
        print(f'run_dir of {previous_model_dir} could not be determined uniquely, found sub_dirs {sub_dir}, using {previous_model_dir} instead')
        sub_dir = Path(previous_model_dir)
    else:
        sub_dir = sub_dir[0]
    ckpt1 = list((sub_dir / 'checkpoints').glob('*loss*.ckpt'))
    assert len(ckpt1) == 1, f'checkpoint for model1 ({previous_model_dir}) not (uniquely) determined, found {ckpt1}'
    ckpt1 = ckpt1[0]
    config = sub_dir / 'config.yaml'
    assert config.is_file(), f'config for model1 ({previous_model_dir})not existing/not a file'
    with open(config, 'r') as f:
        params = yaml.safe_load(f)
    model1_class = LitModelDict[params['model']['class_path'].split('.')[-1]]
    previous = model1_class.load_from_checkpoint(ckpt1)
    print(f'loaded {model1_class} from {ckpt1} using {config}')
    return previous, params

class LitUNetDCN(LitCNN):
    '''UNet with deformable convolutions'''
    def __init__(self, 
                 in_ch : int,
                 loss_fn : str,
                 loss_fn_params : dict,
                 down_sampling : int,
                 lr = 1e-4,
                 params_down={},
                 params_up={},
                 dropout=0,
                 channel=32,
                 depth=5,
                 img_size=256,
                 batchnorm=True,
                 res=True,
                 batchnorm_dcn=True,
                 deactivate_last_res=False,
                 previous_model : str | None = None,
                 skip_first=True,
                 **kwargs) -> None:
        self.name = 'LitUNetDCN'
        outBlock = [('nConvBlocks', {})] if not deactivate_last_res else [('nConvBlocks', {'res' : False})]
        if down_sampling==1:
            inBlock = [('nConvBlocks', {})]  
        else:
            down_factor = int(np.log2(down_sampling))
            assert(2**down_factor==down_sampling), f'could not determine how to downsample for {down_sampling=}, {down_factor=}'
            inBlock = down_factor * [('nConvBlocks', {}), ('down', params_down)]
        if hasattr(torch_losses, loss_fn):
            loss_fn_mod = getattr(torch_losses, loss_fn)(**loss_fn_params)
        else:
            raise ValueError(f'{loss_fn=} not defined')
        out_ch = loss_fn_mod.get_out_ch()
        super().__init__(
            model = torch_layers.Modular(
                in_ch=in_ch + 1 * (previous_model is not None), 
                # out_ch=out_ch + torch_losses.dict_losses_out_ch[loss_fn] if loss_fn in torch_losses.dict_losses_out_ch.keys() else out_ch, # not nice, make this better later!
                out_ch=out_ch,
                channel=channel,
                depth=depth,
                res=res,
                batchnorm=batchnorm,
                inBlock=inBlock,
                outBlock=outBlock,
                decoderBlock=[('nConvBlocks', {}), ('DCNBlock', dict(batchnorm=batchnorm_dcn))],
                bottleneck=[('nConvBlocks', {}), ('DCNBlock', dict(batchnorm=batchnorm_dcn))],
                encoderBlock=[('convBlock', {}), ('DCNBlock', dict(batchnorm=batchnorm_dcn))],
                skipBlock=('Identity', {}),
                params_down=params_down,
                params_up=params_up,
                dropout=dropout,
                img_size=img_size,
                img_size_out=img_size // down_sampling,
                skip_first=skip_first
            ),
            loss_fn=loss_fn_mod,
            previous_model=previous_model,
            lr=lr,
            **kwargs)


### register all our LitModels in this dict to link strings to class names
### this is needed if we want to train more than one model in curricuum (as in RadioUNet)
LitModelDict = {
    'LitUNetDCN'    :   LitUNetDCN,
}


# for colorbars of the same size as the image
def colorbar(mappable) -> Colorbar:
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    import matplotlib.pyplot as plt
    last_axes = plt.gca()
    ax = mappable.axes
    fig = ax.figure
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = fig.colorbar(mappable, cax=cax)
    plt.sca(last_axes)
    return cbar

def show_samples(
        batch : tuple, 
        batch_id : int = 0, 
        output : None | torch.Tensor = None, 
        filename : None | str | Path = None,
        normalize_out : bool = True,
        title : str | None = None,
        tx_coords : None | torch.Tensor = None
    ) -> Figure:
    inputs, target_masks = batch[0][batch_id,:].detach().cpu().to(torch.float32), batch[1][batch_id,:].detach().cpu().to(torch.float32)
    n_inp = inputs.shape[0]
    cols = 5
    rows = n_inp + target_masks.shape[0]
    if output is not None:
        rows += output.shape[1]
    rows = int(np.ceil(rows / 5))
    fig = plt.figure(figsize=(4*cols, 3*rows))
    if title is not None:
        fig.suptitle(title)
    for i in range(target_masks.shape[0]):
        fig.add_subplot(rows, cols, 1 + i)
        plt.imshow(target_masks[i], vmin=0 if normalize_out else None, vmax=1 if normalize_out else None)
        plt.colorbar()
        plt.title(f'target/mask {i}')
        if tx_coords is not None:
            plt.scatter(tx_coords[batch_id,:,1].detach().cpu(), tx_coords[batch_id,:,0].detach().cpu(), c='r')
    b = target_masks.shape[0] + 1
    if output is not None:
        output = output[batch_id,:].detach().cpu().to(torch.float32)
        for i in range(output.shape[0]):
            fig.add_subplot(rows, cols, b + i)
            if normalize_out:
                plt.imshow(output[i,:], vmin=0, vmax=1)
            else:
                plt.imshow(output[i,:])
            plt.colorbar()
            plt.title(f'output {i}')
            if tx_coords is not None:
                try:
                    plt.scatter([tx_coords[batch_id,i,1].item()], [tx_coords[batch_id,i,0].item()], c='r')
                except Exception:
                    continue
        b += output.shape[0]
    for i in range(n_inp):
        fig.add_subplot(rows, cols, i + b)
        ### inputs are either in the range [0,1] or [-1,1] or [-1,0]
        if torch.all(inputs[i,:] >=0):
            vmin = 0
        else:
            vmin = -1
        if torch.all(inputs[i,:] <=0):
            vmax = 0
        else:
            vmax = 1
        plt.imshow(inputs[i,:], vmin=vmin, vmax=vmax)
        plt.colorbar()
        plt.title(f'input {i}')
    if filename is not None:
        plt.savefig(filename)
    return fig

def show_samplesv2(
        tensor_dict :   dict[str, Sequence[torch.Tensor] | torch.Tensor | None],
        batch_ids : Sequence | None = None,
        filename : str | Path | None = None,
        titles : list[str] | str | None = None,
        cut : bool = False,
    ) -> list:
    '''
    Args:
        tensor_dict     -   dict, keys are names and values are either tensors to be displayed or tuple of these plus coordinates in another tensor 
                            tensors to be displayed must have dim B x C x H x W (display each channel separately) or B x H x W
        batch_ids       -   ids of samples to be displayed, if None, we display all
        filename        -   give to save the fig automatically
        title           -   title of the fig
        cut             -   cut all tensors to range [0,1] in imshow
    '''
    ### generate a list of figures, one for each batch_id
    fig_list = []
    if batch_ids is None:
        first = list(tensor_dict.values())[0]
        if isinstance(first, Sequence) and isinstance(first[0], Tensor):
            batch_ids = range(first[0].shape[0]) # type: ignore
        elif isinstance(first, Tensor):
            batch_ids = range(first.shape[0]) # type: ignore
        else:
            raise ValueError(f'could not determine batch size from first value in tensor_dict')
    if batch_ids is None:
        raise ValueError(f'batch_ids still None')
    if isinstance(titles, str):
        titles = [titles for b in batch_ids]
    for batch_id in batch_ids:
        ### generate a list of tensors to be displayed together with title and maybe coordinates to be scattered, this is needed to plan the size of the figure
        display_list = []
        for k, v in tensor_dict.items():
            if isinstance(v, torch.Tensor):
                t_curr = v[batch_id,:].detach().cpu()
                if t_curr.ndim == 2:
                    display_list.append((k, t_curr, None))
                elif t_curr.ndim == 3:
                    display_list.extend([(f'{k} {c}', t_curr[c,:], None) for c in range(t_curr.shape[0])])
                else:
                    raise ValueError(f'got shape {t_curr.shape} for tensor {k}')
            elif isinstance(v, Sequence):
                assert len(v)==2, f'got tensor/coords {v}'
                t_curr, coords_curr = v[0][batch_id,:].detach().cpu(), v[1][batch_id,:].detach().cpu()
                if t_curr.ndim == 2:
                    display_list.append((k, t_curr, coords_curr))
                elif t_curr.ndim == 3:
                    if t_curr.shape[0] == coords_curr.shape[0]:
                        display_list.extend([(f'{k} {c}', t_curr[c,:], coords_curr[c,:]) for c in range(t_curr.shape[0])])
                    else:
                        ### plot all coordinates on all maps
                        if coords_curr.ndim == 1:
                            display_list.extend([(f'{k} {c}', t_curr[c,:], coords_curr) for c in range(t_curr.shape[0])])
                        else:
                            display_list.extend([(f'{k} {c}', t_curr[c,:], torch.transpose(coords_curr, -1,-2)) for c in range(t_curr.shape[0])])
                else:
                    raise ValueError(f'got shape {t_curr.shape} for tensor {k}')
            elif v is None:
                continue
            else:
                raise ValueError(f'found {type(v)=} in tensor_dict')
        cols = 5
        rows = int(np.ceil(len(display_list) / 5))
        fig = plt.figure(figsize=(4*cols, 3*rows))
        if titles is not None:
            fig.suptitle(titles[batch_id])
        for idf, t in  enumerate(display_list):
            fig.add_subplot(rows, cols, idf + 1)
            if cut:
                plt.imshow(t[1], vmin=0, vmax=1)    
            else:
                plt.imshow(t[1])
            plt.colorbar()
            plt.title(t[0])
            plt.tick_params(
                axis='both',          # changes apply to both
                which='both',      # both major and minor ticks are affected
                bottom=False,      # ticks along the bottom edge are off
                top=False,         # ticks along the top edge are off
                labelbottom=False,
                labelleft=False,
                left=False, 
                right=False
                ) 
            if t[2] is not None:
                plt.scatter(t[2][1], t[2][0], c='r', s=10)
        if filename is not None:
            plt.savefig(f'{filename}_{batch_id}.png')
        fig_list.append(fig)
    return fig_list

### functions for conversion betweeen power scales
def dBm_to_W_torch(x : Tensor) -> Tensor:
    return 10**((x - 30) / 10)

def W_to_dBm_tensor(x : Tensor) -> Tensor:
    return torch.log10(x) * 10 + 30