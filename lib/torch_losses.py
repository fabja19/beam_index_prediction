import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torchmetrics import Metric

class LossAbstract(nn.Module):
    '''Abstract loss class for classification.'''
    def __init__(self, nant : int, *args, **kwargs) -> None:
        super().__init__()
        self.nant = nant

    def get_out_ch(self) -> int:
        raise NotImplementedError(f'Overwrite get_out_ch in childs')

    def forward(self, prediction : Tensor, h_matrix : Tensor, return_prediction : bool) -> Tensor | tuple[Tensor, Tensor] | tuple[Tensor, dict[str, Tensor]] | tuple[Tensor, Tensor, dict[str, Tensor]]:
        '''Returns loss and potentially the prediction (argmax/probabilities, only Tx/Rx or combined,...)'''
        raise NotImplementedError(f'Overwrite forward in childs')
    
    def __repr__(self) -> str:
        if hasattr(self, "name"):
            return self.name
        else:
            return 'LossAbstract'
        
class LossPairAdd(LossAbstract):
    '''Pair of loss functions, one for Tx one for Rx or for different dim of the array at Tx/Rx. Losses are calculated separately and added.'''
    def __init__(self,  nant1 : int, nant2 : int, loss_fn1 : str, loss_fn1_params : dict, target_dim2 : int, loss_fn2 : str, loss_fn2_params : dict, *args, **kwargs) -> None:
        super().__init__(nant1 * nant2)
        loss_fn1 = globals().get(loss_fn1) # type: ignore
        loss_fn2 = globals().get(loss_fn2) # type: ignore
        self.loss_fn1 = loss_fn1(nant=nant1, **loss_fn1_params) # type: ignore
        self.loss_fn2 = loss_fn2(nant=nant2, **loss_fn2_params) # type: ignore
        self.out_channels1 = self.loss_fn1.get_out_ch()
        self.target_dim2 = target_dim2
        self.name = f'LossPairAdd_{self.loss_fn1}_{self.loss_fn2}'

    def get_out_ch(self) -> int:
        return self.loss_fn1.get_out_ch() + self.loss_fn2.get_out_ch()
    
    def forward(self, prediction : Tensor, h_matrix : Tensor, return_prediction : bool) -> Tensor | tuple[Tensor, Tensor] | tuple[Tensor, Tensor, dict[str, Tensor]]:
        pred1, pred2 = prediction[:,:self.out_channels1,...], prediction[:,self.out_channels1:,...]
        h2, h1 = torch.amax(h_matrix, list(range(4, self.target_dim2))), torch.amax(h_matrix, list(range(self.target_dim2, h_matrix.ndim)))

        B, _, H, W = h_matrix.shape[:4]
        nants = h_matrix.shape[4:]

        if not return_prediction:
            l1 = self.loss_fn1(pred1, h1, return_prediction) 
            l2 = self.loss_fn2(pred2, h2, return_prediction)
            return l1 + l2
        else:
            l1, dict1 = self.loss_fn1(pred1, h1, return_prediction)
            l2, dict2 = self.loss_fn2(pred2, h2, return_prediction)
            dict_comb = {f'{k}_1' : v for k, v in dict1.items()}
            dict_comb.update({f'{k}_2' : v for k, v in dict2.items()})
            dict_comb['prediction_index'] = comb_ind([dict1['prediction_index'], dict2['prediction_index']], self.loss_fn2.nant, 1)
            dict_comb['probs'] = comb_probs(dict1['probs'], dict2['probs']).reshape((B, *nants, H, W))
            dict_comb['target_index'] = torch.where(torch.all(h_matrix.flatten(4) <= 0, dim=-1), torch.nan, torch.argmax(h_matrix.flatten(4),-1))
            # dict_comb['target_combined_test'] = comb_ind([dict1['target_index'], dict2['target_index']], self.loss_fn2.nant, 1)
            # dict_comb['target_combined_test'] = comb_ind([dict2['target_index'], dict1['target_index']], self.loss_fn1.nant, 1)
            # if not torch.all(torch.where(torch.isnan(dict_comb['target_index'] ), True, (dict_comb['target_index'] == dict_comb['target_combined_test']))):
            #     numel = torch.numel(dict_comb['target_index'])
            #     t = dict_comb['target_index']
            #     tt = dict_comb['target_combined_test']
            #     for b in range(t.shape[0]):
            #         from matplotlib import pyplot as plt
            #         if not torch.all((t[b,0,...] == tt[b,0,...]) | torch.isnan(t[b,0,...])):
            #             fig = plt.figure(figsize=(12,3))
            #             fig.add_subplot(131)
            #             plt.imshow(t[b,0,...].cpu().numpy())
            #             plt.colorbar()
            #             plt.title(f'target_index')
            #             fig.add_subplot(132)
            #             plt.imshow(tt[b,0,...].cpu().numpy())
            #             plt.colorbar()
            #             plt.title(f'target test')
            #             fig.add_subplot(133)
            #             plt.imshow((t-tt)[b,0,...].cpu().numpy())
            #             plt.colorbar()
            #             plt.title(f'diff')
            #             plt.suptitle(f'{b=} / {t.shape[0]}')
            #             plt.savefig(f'TEST_DEBUG_{b=}')

            #     raise Exception(f'{torch.sum((t == tt) | torch.isnan(t))} values agree or NaN,\t({numel - torch.sum((t == tt) | torch.isnan(t))} left) \n' + 
                                # f'{torch.sum((t == tt))} values agree,\t({numel - torch.sum(t == tt)} left) \n' + 
                                # f'{torch.sum(~((t == tt) | torch.isnan(t)))} do not or NaN, \n' + 
                                # f'{torch.sum((t != tt))} values do not agree, \n' + 
                                # f'{ torch.sum(torch.isnan(t ))} NaN, {numel} elements in total')                   
            return l1 + l2, dict_comb # type: ignore

def comb_ind(t : Tensor | list[Tensor], n : int, dim : int) -> Tensor:
    if isinstance(t, list):
        assert len(t)==2, f'{len(t)=} is not 2'
        c1, c2 = t
    else:
        assert t.shape[dim] == 2, f'{t.shape[dim] =} is not 2'
        c1, c2 = t.chunk(2, dim=dim)
    return c1 * n + c2

def comb_probs(t1 : Tensor, t2 : Tensor) -> Tensor:
    t1dim, t2dim = t1.ndim, t2.ndim
    for k in range(t2dim - 3):
        t1 = t1.unsqueeze(-3)
    for k in range(t1dim - 3):
        t2 = t2.unsqueeze(1)
    return t1 * t2

def sep_ind(t : Tensor, n : int, dim : int) -> Tensor:
    assert t.shape[dim] == 1, f'{t.shape[dim] =} is not 1'
    return torch.cat([t // n, t%n], dim)

   
class LossCE(LossAbstract):
    '''Calculates standard CrossEntropy for classification. All pixels that have label -1 (no beam indices) or PL according to h-matrix smaller than or equal to thresh are assigned to one class that the network is not expected to learn, these areas are excluded from the loss.'''
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.name = 'LossCE'

    def get_out_ch(self) -> int:
        return self.nant

    def forward(self, prediction : Tensor, h_matrix : Tensor, return_prediction : bool) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        B, _, H, W = h_matrix.shape[:4]
        ant_dims = h_matrix.shape[4:]
        below_thresh = torch.amax(h_matrix, tuple(range(4, h_matrix.ndim))) <= 0
        target = torch.where(below_thresh, 0, torch.argmax(h_matrix.flatten(4), -1) + 1)
        loss = F.cross_entropy(input=torch.cat([torch.zeros_like(prediction)[:,:1,...], prediction], 1), target=target.squeeze(1), ignore_index=0)
        if not return_prediction:
            return loss
        else:
            pred = torch.argmax(prediction, dim=1, keepdim=True)
            return loss, {
                'target_index'    :   torch.where(below_thresh, torch.nan, target - 1).detach(),
                'prediction_index' : torch.where(below_thresh, torch.nan, pred).detach(), 
                'probs' : torch.where(below_thresh, torch.nan, F.softmax(prediction, 1).detach()).reshape(B, *ant_dims, H, W).detach()
                }

class LossCEWeighted(LossAbstract):
    '''CrossEntropy using H-Matrix for weighting the classes (not binary true/false).'''
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.name = 'LossCEWeighted'

    def forward(self, prediction: Tensor, h_matrix: Tensor, return_prediction : bool) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        B, _, H, W = h_matrix.shape[:4]
        ant_dims = h_matrix.shape[4:]
        below_thresh = torch.amax(h_matrix, tuple(range(4, h_matrix.ndim))) <= 0
        target = h_matrix.flatten(4).squeeze(1).permute(0,3,1,2)
        loss = F.cross_entropy(input=prediction, target=target)
        if not return_prediction:
            return loss
        else:
            pred = torch.argmax(prediction, dim=1, keepdim=True).detach()
            return loss, {
                'target_index'    :   torch.where(below_thresh, torch.nan, torch.argmax(target, 1, keepdim=True)).detach(),
                # 'target'    :   torch.where(below_thresh, torch.nan, target).detach(),
                'prediction_index' : torch.where(below_thresh, torch.nan, pred).detach(), 
                'probs' : torch.where(below_thresh, torch.nan, F.softmax(prediction, 1).detach()).reshape(B, *ant_dims, H, W).detach()
                }

    def get_out_ch(self) -> int:
        return self.nant

class LossRegGain(LossAbstract):
    '''Regression to basically predict the radio map for each single beam.'''
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.name = 'LossRegGain'

    def forward(self, prediction: Tensor, h_matrix: Tensor, return_prediction : bool) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        below_thresh = torch.amax(h_matrix, tuple(range(4, h_matrix.ndim))) <= 0
        target = h_matrix.flatten(4).squeeze(1).permute(0,3,1,2)
        loss = F.mse_loss(prediction, target)
        if not return_prediction:
            return loss
        else:
            pred = torch.argmax(prediction, dim=1, keepdim=True).detach()
            pred_prob = F.softmax(prediction, dim=1).detach()
            return loss, {
                'target_index'    :   torch.where(below_thresh, torch.nan, torch.argmax(h_matrix.flatten(4), -1)).detach(),
                # 'target'    :   torch.where(below_thresh.unsqueeze(-1), torch.nan, h_matrix.flatten(4)).squeeze(1).detach().permute(0,3,1,2),
                'prediction_index' : torch.where(below_thresh, torch.nan, pred).detach(), 
                'prediction'    :   torch.where(below_thresh, torch.nan, prediction).detach(),
                'probs' : torch.where(below_thresh, torch.nan, pred_prob).unflatten(1, h_matrix.shape[4:]).detach(),
                }
    
    def get_out_ch(self) -> int:
        return self.nant
    
class LossRegInd(LossAbstract):
    '''Regression to predict the beam index.'''
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.name = 'LossRegInd'

    def forward(self, prediction: Tensor, h_matrix: Tensor, return_prediction : bool) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        below_thresh = torch.amax(h_matrix, tuple(range(4, h_matrix.ndim))) <= 0
        target = torch.argmax(h_matrix.flatten(4), -1)#.squeeze(1).permute(0,3,1,2)
        loss = torch.sum(torch.where(below_thresh, 0*prediction, (prediction - target)**2)) / torch.sum(~below_thresh)
        if not return_prediction:
            return loss
        else:
            pred = torch.clip(torch.round(prediction), 0, self.nant-1).detach()
            B, _, H, W = prediction.shape
            pred_prob = torch.zeros(B, self.nant, H, W, device=pred.device, dtype=pred.dtype)
            fl = torch.clip(torch.floor(pred), 0, self.nant - 2)
            ce = torch.clip(torch.ceil(pred), 1, self.nant -1)
            prob_ceil = pred - fl
            prob_floor = 1 - prob_ceil
            if not torch.all((prob_floor <= 1) & (prob_floor >= 0)):
                from warnings import warn
                warn(f'{prob_floor.min()=}\t{prob_floor.max()=}')
            pred_prob = pred_prob.scatter_add_(1, fl.to(torch.int64), prob_floor)
            pred_prob = pred_prob.scatter_add_(1, ce.to(torch.int64), prob_ceil)

            return loss, {
                'target_index'    :   torch.where(below_thresh, torch.nan, target).detach(),
                'prediction_index' : torch.where(below_thresh, torch.nan, pred).detach(), 
                'prediction'    :   torch.where(below_thresh, torch.nan, prediction).detach(),
                'probs' : torch.where(below_thresh, torch.nan, pred_prob).detach(),
                }
        
    def get_out_ch(self) -> int:
        return 1
    
class LossWass(LossAbstract):
    def __init__(self, p : float = 2, inf_thresh : float | None = None, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.name = 'LossWass'
        
        p = float(p)
        nant_steps = torch.arange(self.nant)
        # nant_grid = torch.meshgrid(nant_steps, ne_steps)
        # na_grid_flat, ne_grid_flat = torch.flatten(na_grid), torch.flatten(ne_grid)
        dist_nant  = nant_steps.reshape((-1, 1)) - nant_steps.reshape((1, -1))
        # dist_ne  = ne_grid_flat.reshape((-1, 1)) - ne_grid_flat.reshape((1, -1))

        # distance_matrix = torch.sqrt(dist_na**2 + dist_ne**2)      # TBD
        distance_matrix = (torch.abs(dist_nant)**p)**(1/p)  # TBD
        if inf_thresh is not None:
            distance_matrix[distance_matrix >= float(inf_thresh)] = torch.inf

        self.register_buffer('distance_matrix', distance_matrix)

    def forward(self, prediction: Tensor, h_matrix: Tensor, return_prediction : bool) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        below_thresh = torch.amax(h_matrix, tuple(range(4, h_matrix.ndim))) <= 0
        target = torch.argmax(h_matrix.flatten(4), -1)
        # print(f'{target.shape=}')

        targets_one_hot = F.one_hot(target.squeeze(1), num_classes=self.nant).permute(0, 3, 1, 2).float()
        probs = F.softmax(prediction, dim=1)  
        dist_expanded = self.distance_matrix.view(1, *self.distance_matrix.shape, 1, 1)
        pixel_wise_wasserstein = torch.sum(dist_expanded * probs.unsqueeze(2) * targets_one_hot.unsqueeze(1), dim=(1, 2))
        loss = torch.sum(torch.where(below_thresh, 0, pixel_wise_wasserstein)) / torch.sum(~below_thresh)

        if not return_prediction:
            return loss
        else:
            pred = torch.argmax(probs, dim=1, keepdim=True)
            # pred_prob = probs
            return loss, {
                'target_index'    :   torch.where(below_thresh, torch.nan, target).detach(),
                'prediction_index' : torch.where(below_thresh, torch.nan, pred).detach(), 
                'probs' : torch.where(below_thresh, torch.nan, probs.detach()).detach(),
                }

    def get_out_ch(self) -> int:
        return self.nant

class LossWass2D(LossAbstract):
    def __init__(self, nant1 : int, nant2 : int, p : float = 2, inf_thresh : float | None = None, *args, **kwargs) -> None:
        super().__init__(nant1 * nant2)
        self.name = 'LossWass2D'
        
        p = float(p)
        nant1_steps = torch.arange(nant1)
        nant2_steps = torch.arange(nant2)
        nant1_grid, nant2_grid = torch.meshgrid(nant1_steps, nant2_steps)
        nant1_grid_flat, nant2_grid_flat = torch.flatten(nant1_grid), torch.flatten(nant2_grid)
        dist_nant1  = nant1_grid_flat.reshape((-1, 1)) - nant1_grid_flat.reshape((1, -1))
        dist_nant2  = nant2_grid_flat.reshape((-1, 1)) - nant2_grid_flat.reshape((1, -1))

        # distance_matrix = torch.sqrt(dist_na**2 + dist_ne**2)      # TBD
        distance_matrix = (torch.abs(dist_nant1)**p + torch.abs(dist_nant2)**p)**(1/p)  # TBD
        if inf_thresh is not None:
            distance_matrix[distance_matrix >= float(inf_thresh)] = torch.inf

        self.register_buffer('distance_matrix', distance_matrix)

    def forward(self, prediction: Tensor, h_matrix: Tensor, return_prediction : bool) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        below_thresh = torch.amax(h_matrix, tuple(range(4, h_matrix.ndim))) <= 0
        target = torch.argmax(h_matrix.flatten(4), -1)
        # print(f'{target.shape=}')

        targets_one_hot = F.one_hot(target.squeeze(1), num_classes=self.nant).permute(0, 3, 1, 2).float()
        probs = F.softmax(prediction, dim=1)  
        dist_expanded = self.distance_matrix.view(1, *self.distance_matrix.shape, 1, 1)
        pixel_wise_wasserstein = torch.sum(dist_expanded * probs.unsqueeze(2) * targets_one_hot.unsqueeze(1), dim=(1, 2))
        loss = torch.sum(torch.where(below_thresh, 0, pixel_wise_wasserstein)) / torch.sum(~below_thresh)

        if not return_prediction:
            return loss
        else:
            pred = torch.argmax(probs, dim=1, keepdim=True)
            # pred_prob = probs
            return loss, {
                'target_index'    :   torch.where(below_thresh, torch.nan, target).detach(),
                'prediction_index' : torch.where(below_thresh, torch.nan, pred).detach(), 
                'probs' : torch.where(below_thresh, torch.nan, probs.detach()).unflatten(1, h_matrix.shape[-2:]).detach(),
                }

    def get_out_ch(self) -> int:
        return self.nant
    
class LossWass3D(LossAbstract):
    def __init__(self, nant1 : int, nant2 : int, nant3 : int, p : float = 2, inf_thresh : float | None = None, *args, **kwargs) -> None:
        super().__init__(nant1 * nant2 * nant3)
        self.name = 'LossWass3D'
        
        p = float(p)
        nant1_steps = torch.arange(nant1)
        nant2_steps = torch.arange(nant2)
        nant3_steps = torch.arange(nant3)
        nant1_grid, nant2_grid, nant3_grid = torch.meshgrid(nant1_steps, nant2_steps, nant3_steps)
        nant1_grid_flat, nant2_grid_flat, nant3_grid_flat = torch.flatten(nant1_grid), torch.flatten(nant2_grid), torch.flatten(nant3_grid)
        dist_nant1  = nant1_grid_flat.reshape((-1, 1)) - nant1_grid_flat.reshape((1, -1))
        dist_nant2  = nant2_grid_flat.reshape((-1, 1)) - nant2_grid_flat.reshape((1, -1))
        dist_nant3  = nant3_grid_flat.reshape((-1, 1)) - nant3_grid_flat.reshape((1, -1))

        # distance_matrix = torch.sqrt(dist_na**2 + dist_ne**2)      # TBD
        distance_matrix = (torch.abs(dist_nant1)**p + torch.abs(dist_nant2)**p + torch.abs(dist_nant3)**p)**(1/p)  # TBD
        if inf_thresh is not None:
            distance_matrix[distance_matrix >= float(inf_thresh)] = torch.inf

        self.register_buffer('distance_matrix', distance_matrix)

    def forward(self, prediction: Tensor, h_matrix: Tensor, return_prediction : bool) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        below_thresh = torch.amax(h_matrix, tuple(range(4, h_matrix.ndim))) <= 0
        target = torch.argmax(h_matrix.flatten(4), -1)

        targets_one_hot = F.one_hot(target.squeeze(1), num_classes=self.nant).permute(0, 3, 1, 2).float()
        probs = F.softmax(prediction, dim=1)  
        dist_expanded = self.distance_matrix.view(1, *self.distance_matrix.shape, 1, 1)
        pixel_wise_wasserstein = torch.sum(dist_expanded * probs.unsqueeze(2) * targets_one_hot.unsqueeze(1), dim=(1, 2))
        loss = torch.sum(torch.where(below_thresh, 0, pixel_wise_wasserstein)) / torch.sum(~below_thresh)

        if not return_prediction:
            return loss
        else:
            pred = torch.argmax(probs, dim=1, keepdim=True)
            # pred_prob = probs
            return loss, {
                'target_index'    :   torch.where(below_thresh, torch.nan, target).detach(),
                'prediction_index' : torch.where(below_thresh, torch.nan, pred).detach(), 
                'probs' : torch.where(below_thresh, torch.nan, probs.detach()).unflatten(1, h_matrix.shape[4:]).detach(),
                }

    def get_out_ch(self) -> int:
        return self.nant


class MetricGainIndicesAvg(Metric):
    def __init__(self, top_k : int =1, **kwargs) -> None:
        super().__init__(**kwargs)
        self.name = 'MetricGainIndicesAvg'
        self.add_state("ratios", default=torch.tensor(0.), dist_reduce_fx='sum')
        self.add_state("numel", default=torch.tensor(1.), dist_reduce_fx='sum')
        self.top_k = top_k
    
    def update(self, pred_probs : Tensor, h_matrix : Tensor) -> None:     
        h_flat = h_matrix.flatten(4).squeeze()
        pred_probs_flat = pred_probs.flatten(4).squeeze()
        assert pred_probs_flat.shape==h_flat.shape, f'{pred_probs_flat.shape=}, {h_flat.shape=}'
        gain_target = torch.amax(h_flat, -1)
        _, indices_topk = torch.topk(pred_probs_flat, self.top_k, -1)
        gain_topk = torch.take_along_dim(h_flat, indices_topk, -1)
        gain_topk_max = torch.amax(gain_topk, -1)

        self.ratios += torch.sum(gain_topk_max - gain_target)
        self.numel += torch.sum(gain_target > 0)
    
    def compute(self) -> Tensor:
        return self.ratios / self.numel

def nanmaxmin(t):   
    return torch.amax(torch.where(torch.isnan(t), -torch.inf, t)), torch.amin(torch.where(torch.isnan(t), torch.inf, t))