import math
import random
import numpy as np
import torch
from torch.utils.data import Subset
import tsl.datasets as tsl_datasets
from omegaconf import DictConfig
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from scipy.sparse import csr_matrix
from tsl import logger
from tsl.data import SpatioTemporalDataset, SpatioTemporalDataModule
from tsl.data.preprocessing import scalers
from tsl.experiment import Experiment
from tsl.metrics import torch_metrics
from tsl.nn import models as tsl_models

from lib import datasets
from lib.nn import models
from lib.nn.predictors import MultiScalePredictor
from lib.pooling.utils import make_graph_connected_
from lib.utils import add_missing_values

from lib.nn.samoe.samoe_model_v0 import Meta_SEE_MoE_v2
from lib.nn.samoe.samoe_model import SAMOE


def get_model_class(model_str):
    if model_str.startswith('hd_tts'):
        model = models.HDTTSModel
    # Baseline models  ##################################################
    elif model_str == 'rnni':
        model = models.RNNIPredictionModel
    elif model_str == 'grin':
        model = models.GRINPredictionModel
    elif model_str == 'grud':
        model = models.GRUDModel
    # Forecasting models  ###############################################
    elif model_str == 'tts_imp':
        model = models.TimeThenGraphIsoModel
    elif model_str == 'tts_amp':
        model = models.TimeThenGraphAnisoModel
    elif model_str == 'tas_imp':
        model = models.TimeAndGraphIsoModel
    elif model_str == 'tas_amp':
        model = models.TimeAndGraphAnisoModel
    elif model_str == 'rnn':
        model = tsl_models.RNNModel
    elif model_str == 'dcrnn':
        model = tsl_models.DCRNNModel
    elif model_str == 'agcrn':
        model = tsl_models.AGCRNModel
    elif model_str == 'gwnet':
        model = tsl_models.GraphWaveNetModel
    elif model_str == 'samoe_a':
        from lib.nn.samoe.samoe_a import SAMOE_A
        # model = Meta_SEE_MoE_v2
        model = SAMOE_A
    elif model_str == 'samoe_h' or model_str == 'samoe':
        model = SAMOE
    elif model_str == 'samoe_g':
        from lib.nn.samoe.samoe_model_g import SAMOE_G
        model = SAMOE_G
    else:
        raise NotImplementedError(f'Model "{model_str}" not available.')
    return model


def make_graph_connected(dataset, dataset_cfg):
    # Check for unconnected components
    import scipy.sparse as sp
    dscfg = dict(dataset_cfg.connectivity)
    dscfg['layout'] = 'coo'
    adj = dataset.get_connectivity(**dscfg)

    num_components, _ = sp.csgraph.connected_components(adj, connection='weak')
    delta = num_components

    dscfg['layout'] = 'dense'
    adj = dataset.get_connectivity(**dscfg)

    sim = dataset.get_similarity()

    while num_components > 1 and delta > 0:
        adj = make_graph_connected_(
            adj, sim, dataset_cfg.connectivity.get('threshold', 0.1))
        new_components, _ = sp.csgraph.connected_components(
            sp.csr_matrix(adj), connection='weak')
        delta = num_components - new_components
        num_components = new_components

    # convert layout
    if dataset_cfg.connectivity.layout == 'edge_index':
        from tsl.ops.connectivity import adj_to_edge_index
        return adj_to_edge_index(adj)
    elif dataset_cfg.connectivity.layout == 'csr':
        return csr_matrix(adj)
    else:
        raise NotImplementedError()


def get_dataset(dataset_cfg):
    # Get the dataset
    name: str = dataset_cfg.name
    # Environmental datasets  ####
    if name.startswith('air36'):
        dataset = tsl_datasets.AirQuality(impute_nans=False, small=True)
        dataset.target.fillna(0, inplace=True)
    elif name.startswith('air'):
        dataset = tsl_datasets.AirQuality(impute_nans=False)
        dataset.target.fillna(0, inplace=True)
    elif name.startswith('engrad'):
        dataset = datasets.EngRad(**dataset_cfg.hparams)
    elif name.startswith('pvus'):
        dataset = datasets.PvUS(**dataset_cfg.hparams)
        # Remove broken node
        node_index = [i for i in range(dataset.n_nodes) if i != 485]
        dataset.reduce_(node_index=node_index)
    # Traffic datasets
    elif name.startswith('la'):
        dataset = tsl_datasets.MetrLA(impute_zeros=True)
    elif name.startswith('bay'):
        dataset = tsl_datasets.PemsBay()
    elif name.startswith('pems08'):
        from tsl.datasets import PeMS08
        dataset = PeMS08()
    elif name.startswith('pems04'):
        from tsl.datasets import PeMS04
        dataset = PeMS04()
    elif name.startswith('nyc'):
        from lib.datasets.nyctaxi import NYC_TAXI
        dataset = NYC_TAXI()
    elif name.startswith('ele'):
        from lib.datasets.ele import ELE
        dataset = ELE()
    else:
        raise ValueError(f"Dataset {name} not available.")
    # Get connectivity
    if dataset_cfg.make_graph_connected:
        # Connect disconnected components
        adj = make_graph_connected(dataset, dataset_cfg)
    else:
        adj = dataset.get_connectivity(**dataset_cfg.connectivity)
    # Get original mask
    mask = dataset.get_mask().copy()  # [time, node, feature]
    # Add missing values to dataset
    if dataset_cfg.mode.name != 'normal':
        add_missing_values(dataset,
                           p_fault=dataset_cfg.mode.p_fault,
                           p_noise=dataset_cfg.mode.p_noise,
                           min_seq=dataset_cfg.mode.min_seq,
                           max_seq=dataset_cfg.mode.max_seq,
                           p_propagation=dataset_cfg.mode.get(
                               'p_propagation', 0),
                           connectivity=adj,
                           propagation_hops=dataset_cfg.mode.get(
                               'propagation_hops', 0),
                           seed=dataset_cfg.mode.seed)
        dataset.set_mask(dataset.training_mask)
    # Add just one valid night values for MinMaxScaler
    if isinstance(dataset, (datasets.PvUS, datasets.EngRad)):
        dataset.mask[0] = True
    return dataset, adj, mask


def run(cfg: DictConfig):
    ########################################
    # Get Dataset                          #
    ########################################
    if hasattr(cfg, "pf"):
        cfg.dataset.mode.p_fault = float(cfg.pf)

    dataset, adj, original_mask = get_dataset(cfg.dataset)

    train_keep_ratio = cfg.get('fsr', 1.0)

    only_fewshot = cfg.get('ofs', False)
    if train_keep_ratio < 1.0:
        cfg.model.hparams.fewshot_exp = True
        fewshot_ratio = additional_mask_ratio = math.sqrt(train_keep_ratio)
        if only_fewshot:
            fewshot_ratio = train_keep_ratio
            additional_mask_ratio = 1
        if not cfg.dataset.name.startswith('air'):
            train_len = int(dataset.shape[0] * (1 - cfg.dataset.splitting["val_len"] - cfg.dataset.splitting["test_len"]))
            additional_mask = (torch.rand((train_len, dataset.shape[1], dataset.shape[2])) > (1 - additional_mask_ratio))
            val_test_mask = torch.ones((dataset.shape[0] - train_len, dataset.shape[1], dataset.shape[2])).bool()
            additional_mask = torch.cat([additional_mask, val_test_mask], dim=0)
            cur_mask = dataset.mask
            additional_mask = additional_mask & cur_mask
            dataset.set_mask(additional_mask)
        else:
            train_month = [12, 7, 10, 4, 3, 9, 6, 1]  # [4, 11, 2, 8, 7, 1, 10, 5]
            test_month = [11, 2, 5, 8]
            month_days = torch.tensor([31, 30,
                                       31, 31, 30,
                                       31, 30, 31,
                                       31, 28, 31,
                                       30])
            train_month = train_month[:int(len(train_month) * fewshot_ratio) + 1]
            cur_mask = dataset.mask
            val_test_mask = torch.zeros(cur_mask.shape)
            for m in test_month:
                val_test_mask[month_days[:m-1].sum() * 24: month_days[:m].sum() * 24] = 1
            val_test_mask = val_test_mask.bool()
            additional_mask = (torch.rand((dataset.shape[0], dataset.shape[1], dataset.shape[2])) > (1 - additional_mask_ratio))
            additional_mask = additional_mask | val_test_mask
            additional_mask = additional_mask & cur_mask
            dataset.set_mask(additional_mask)


    # Get mask
    mask = dataset.mask

    # Get covariates
    u = []
    if cfg.dataset.covariates.year:
        u.append(dataset.datetime_encoded('year').values)
    if cfg.dataset.covariates.day:
        u.append(dataset.datetime_encoded('day').values)
    if cfg.dataset.covariates.weekday:
        u.append(dataset.datetime_onehot('weekday').values)
    if cfg.dataset.covariates.mask:
        u.append(mask.astype(np.float32))
    if 'u' in dataset.covariates:
        u.append(dataset.get_frame('u', return_pattern=False))

    # Concatenate covariates
    assert len(u)
    ndim = max(u_.ndim for u_ in u)
    u = np.concatenate([np.repeat(u_[:, None], dataset.n_nodes, 1)
                        if u_.ndim < ndim else u_
                        for u_ in u], axis=-1)

    # Get data and set missing values to nan
    data = dataset.dataframe()
    masked_data = data.where(mask.reshape(mask.shape[0], -1), np.nan)

    if isinstance(dataset, datasets.PvUS):
        # Fill nan with Last -24h Observation Carried Forward
        data = masked_data.groupby([data.index.hour, data.index.minute]).ffill()
        data = data.groupby([data.index.hour, data.index.minute]).bfill()
    else:
        # Fill nan with Last Observation Carried Forward
        if hasattr(cfg, "zf") and cfg.zf == 1:
            data = masked_data.fillna(0)
        else:
            data = masked_data.ffill().bfill()

    # Fill remaining nan with 0, if any
    data.fillna(0, inplace=True)

    torch_dataset = SpatioTemporalDataset(target=data,
                                          mask=mask,
                                          covariates=dict(u=u),
                                          connectivity=adj,
                                          horizon=cfg.horizon,
                                          window=cfg.window,
                                          stride=cfg.stride)

    # Add mask to model's inputs as 'input_mask'
    torch_dataset.update_input_map(input_mask=['mask'])

    # Scale input features
    scaler_cfg = cfg.get('scaler')
    if scaler_cfg is not None:
        scale_axis = (0,) if scaler_cfg.axis == 'node' else (0, 1)
        scaler_cls = getattr(scalers, f'{scaler_cfg.method}Scaler')
        transform = dict(target=scaler_cls(axis=scale_axis))
    else:
        transform = None

    dm = SpatioTemporalDataModule(
        dataset=torch_dataset,
        scalers=transform,
        splitter=dataset.get_splitter(**cfg.dataset.splitting),
        mask_scaling=True,
        batch_size=cfg.batch_size,
        workers=cfg.workers
    )
    dm.setup()
    if train_keep_ratio < 1.0:
        if not cfg.dataset.name.startswith('air'):
            fewshot_start = int(dm.train_slice[0])
            fewshot_end = int(dm.train_slice[-1]) - int(dm.train_len * fewshot_ratio)
            random_slice_0 = random.randint(fewshot_start, fewshot_end)
            random_slice = dm.train_slice[random_slice_0:random_slice_0 + int(dm.train_len * fewshot_ratio)]
            # dm.train_slice = random_slice
            dm.trainset = Subset(dm.torch_dataset, random_slice)
        else:
            train_month_slice = torch.zeros(dataset.shape[0])
            for m in train_month:
                train_month_slice[month_days[:m - 1].sum() * 24: month_days[:m].sum() * 24] = 1
            max_index = dm.trainset.indices.max()
            train_month_slice[max_index:] = 0
            train_month_slice = torch.nonzero(train_month_slice).squeeze()
            dm.trainset = Subset(dm.torch_dataset, train_month_slice)

            # from omegaconf import OmegaConf
    #
    # print(OmegaConf.to_yaml(cfg))
    # print("cfg.model keys =", list(cfg.model.keys()) if hasattr(cfg.model, "keys") else type(cfg.model))

    if cfg.model.name == 'grud':
        x_mean = (masked_data.iloc[dm.train_slice].mean().values
                  .reshape(dataset.n_nodes, dataset.n_channels))
        dm.torch_dataset.add_covariate('x_mean', x_mean)

    ########################################
    # Create model                         #
    ########################################

    model_cls = get_model_class(cfg.model.name)

    d_exog = torch_dataset.input_map.u.shape[-1] if 'u' in torch_dataset else 0


    if cfg.model.name[:5] != "samoe":
        model_kwargs = dict(n_nodes=torch_dataset.n_nodes,
                            input_size=torch_dataset.n_channels,
                            mask_size=torch_dataset.n_channels,
                            exog_size=d_exog,
                            output_size=torch_dataset.n_channels,
                            horizon=torch_dataset.horizon)

        model_cls.filter_model_args_(model_kwargs)
        model_kwargs.update(cfg.model.hparams)
    else:
        if cfg.model.name[-1] != 't':
            model_kwargs = dict(mask_size=torch_dataset.n_channels,
                                exog_size=d_exog)
        else:
            model_kwargs = dict()
            cfg.model.hparams.input_dim = int(d_exog + 1)
        cfg.model.hparams.num_nodes = torch_dataset.n_nodes
        cfg.model.hparams.device = "cuda:" + str(cfg.dv)
        if cfg.dataset.name.startswith('air'):
            cfg.model.hparams.adj_path = "../../../data/AQI/adj.npy"
            if cfg.dataset.name.startswith('air36'):
                cfg.model.hparams.adj_path = "../../../data/AQI36/adj36.npy"
        elif cfg.dataset.name.startswith('pems08'):
            cfg.model.hparams.adj_path = "../../../data/PEMS08/adj.npy"
        elif cfg.dataset.name.startswith('pems04'):
            cfg.model.hparams.adj_path = "../../../data/PEMS04/adj.npy"
        elif cfg.dataset.name.startswith('pvus'):
            cfg.model.hparams.adj_path = "../../../data/PvUS/adj.npy"
            # cfg.model.hparams.num_nodes = 1082
            cfg.model.hparams.ET_H = 3
        elif cfg.dataset.name.startswith('nyc'):
            cfg.model.hparams.adj_path = "../../../data/NYCTAXI/adj.npy"
            # cfg.model.hparams.whiten_missing = True
        elif cfg.dataset.name.startswith('la'):
            cfg.model.hparams.adj_path = "../../../data/METR-LA/adj.npy"
        elif cfg.dataset.name.startswith('ele'):
            cfg.model.hparams.adj_path = "../../../data/Electricity/adj.npy"
        elif cfg.dataset.name.startswith('bay'):
            cfg.model.hparams.adj_path = "../../../data/BAY/adj.npy"

        if hasattr(cfg, 'ni') and cfg.ni == 1:
            cfg.model.hparams.use_impt = False
        if hasattr(cfg, 'nd') and cfg.nd == 1:
            cfg.model.hparams.use_dmoe = False
        if hasattr(cfg, 'ns') and cfg.ns == 1:
            cfg.model.hparams.use_smoe = False
        if hasattr(cfg, 'ffn') and cfg.ffn == 1:
            cfg.model.hparams.use_ffn = True
        if hasattr(cfg, 'wm') and cfg.wm == 1:
            cfg.model.hparams.whiten_missing = True
        if hasattr(cfg, 'uas') and cfg.uas == 1:
            cfg.model.hparams.use_adp_smoe = True
        if hasattr(cfg, 'ncn') and cfg.ncn == 1:
            cfg.model.hparams.cluster_norm = False
        if hasattr(cfg, 'usg') and cfg.usg == 1:
            cfg.model.hparams.use_sig = True
        if hasattr(cfg, 's012') and cfg.s012 == 1:
            cfg.model.hparams.sig_dim = 3
        if hasattr(cfg, 'usl') and cfg.usl == 1:
            cfg.model.hparams.use_smoe_loss = True
        if hasattr(cfg, 'tfs') and cfg.tfs == 0:
            cfg.model.hparams.tf_st = False
        if hasattr(cfg, 'uasn'):
            cfg.model.hparams.uas_enum = int(cfg.uasn)
        if hasattr(cfg, 'dpt'):
            cfg.model.hparams.dropout = float(cfg.dpt)
        if hasattr(cfg, 'fe') and cfg.fe == 1:
            cfg.model.hparams.fewshot_exp = True

        model_kwargs.update({"args": cfg.model.hparams})

    ########################################
    # predictor                            #
    ########################################

    loss_fn = torch_metrics.MaskedMAE()
    if cfg.imputation_loss:
        imputation_loss_fn = torch_metrics.MaskedMAE()
    else:
        imputation_loss_fn = None

    log_metrics = {'mae': torch_metrics.MaskedMAE(),
                   'mse': torch_metrics.MaskedMSE(),
                   'mre': torch_metrics.MaskedMRE()}

    if cfg.get('lr_scheduler') is not None:
        scheduler_class = getattr(torch.optim.lr_scheduler,
                                  cfg.lr_scheduler.name)
        scheduler_kwargs = dict(cfg.lr_scheduler.hparams)
    else:
        scheduler_class = scheduler_kwargs = None

    # setup predictor
    lambda_oeL = cfg.get("lol", None)
    alpha_oeL = cfg.get("aol", None)
    predictor = MultiScalePredictor(
        model_class=model_cls,
        model_kwargs=model_kwargs,
        optim_class=getattr(torch.optim, cfg.optimizer.name),
        optim_kwargs=dict(cfg.optimizer.hparams),
        loss_fn=loss_fn,
        metrics=log_metrics,
        scheduler_class=scheduler_class,
        scheduler_kwargs=scheduler_kwargs,
        scale_target=False if scaler_cfg is None else scaler_cfg.scale_target,
        whiten_prob=cfg.whiten_prob,
        imputation_loss_fn=imputation_loss_fn,
        imputation_loss_weight=cfg.imputation_loss_weight,
        imputation_warm_up=cfg.imputation_warm_up,
        lambda_oeL=lambda_oeL,
        alpha_oeL=alpha_oeL
    )

    if hasattr(cfg, "olw"):
        predictor.oe_loss_weight = float(cfg.olw)
    if hasattr(cfg, "slw"):
        predictor.smoe_loss_weight = float(cfg.slw)
    if hasattr(cfg, "olf"):
        predictor.oeL_filter = bool(cfg.olf)

    ########################################
    # training                             #
    ########################################

    early_stop_callback = EarlyStopping(
        monitor='val_mae',
        patience=cfg.patience,
        mode='min'
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.run.dir,
        save_top_k=1,
        monitor='val_mae',
        mode='min',
    )

    exp_logger = TensorBoardLogger(save_dir=cfg.run.dir)

    trainer = Trainer(max_epochs=cfg.epochs,
                      limit_train_batches=cfg.train_batches,
                      default_root_dir=cfg.run.dir,
                      logger=exp_logger,
                      accelerator='gpu' if torch.cuda.is_available() else 'cpu',
                      devices=[cfg.dv],
                      gradient_clip_val=cfg.grad_clip_val,
                      callbacks=[early_stop_callback, checkpoint_callback],
                      # strategy='ddp_find_unused_parameters_true'
                      )

    load_model_path = cfg.get('load_model_path')
    if load_model_path is not None:
        predictor.load_model(load_model_path)
    else:
        if hasattr(cfg, "flp"):
            from lib.nn.samoe.samoe_model_v0 import safe_load_transfer_model
            load_path = f"fewshot_load/{cfg.flp}"
            pt_model_dict = safe_load_transfer_model(load_path, predictor.model)
            predictor.model.load_state_dict(pt_model_dict, strict=False)
        trainer.fit(predictor, train_dataloaders=dm.train_dataloader(),
                    val_dataloaders=dm.val_dataloader())
        predictor.load_model(checkpoint_callback.best_model_path)

    predictor.freeze()

    if load_model_path is not None:
        result = "load model."
    else:
        result = checkpoint_callback.best_model_score.item()



    ########################################
    # testing                              #
    ########################################

    trainer.test(predictor, dataloaders=dm.test_dataloader())

    ########################################
    # Test on unmasked data                #
    ########################################

    # Restore original mask
    torch_dataset.set_mask(original_mask)
    # Restore target
    torch_dataset.set_data(dataset.numpy())
    # Add data with imputations as input
    torch_dataset.add_covariate('x', data, 't n f',
                                add_to_input_map=True, preprocess=True)
    # Add again scaler for input
    torch_dataset.add_scaler('x', torch_dataset.scalers['target'])
    # Add mask only to mask input
    torch_dataset.add_covariate('input_mask', mask, 't n f',
                                add_to_input_map=True)

    from torchmetrics import MetricCollection
    predictor.test_metrics = MetricCollection(
        metrics={k: predictor._check_metric(m)
                 for k, m in log_metrics.items()},
        prefix='test_', postfix='_unmasked'
    )
    trainer.test(predictor, dataloaders=dm.test_dataloader())

    if hasattr(trainer.model.model, 'encoder_time') and hasattr(trainer.model.model.encoder_time, 'sig_embeddings') and hasattr(trainer.model.model.encoder_time.sig_embeddings, 'sig_weight'):
        print(trainer.model.model.encoder_time.sig_embeddings.sig_weight)

    return result


if __name__ == '__main__':
    import os, torch

    # os.environ["CUDA_LAUNCH_BLOCKING"] = "1"  # 让报错发生在真正出错的那一行
    # os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "1"  # C++ 扩展栈更完整（有时有用）
    # torch.autograd.set_detect_anomaly(True)  # 会打印“哪个 forward 导致这个 backward 报错”

    exp = Experiment(run_fn=run, config_path='./config/',
                     config_name='default')
    res = exp.run()
    logger.info(res)
