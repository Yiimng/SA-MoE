import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from tsl.datasets.prototypes import DatetimeDataset
from tsl.data import SpatioTemporalDataset
from tsl.datasets.air_quality import *


class AIR36(DatetimeDataset):
    """从 data.npz + adj.npy 构造 tsl Dataset，并可用 SpatioTemporalDataset.from_dataset 读取。"""
    similarity_options = None
    def __init__(self,
                 root: str = None,
                 data_filename: str = "data36.npz",
                 adj_filename: str = "adj36.npy",
                 target_key: str = None,          # npz里数组的key；None则取第一个
                 timestamps_key: str = "timestamps",  # 可选：npz里若存了时间戳，用它做index
                 start_date: str = "2014-05-01 00:00",
                 base_freq: str = "1H",           # 如果npz没timestamps，用它生成date_range
                 freq: str = None,                # 传给DatetimeDataset，可触发重采样 :contentReference[oaicite:3]{index=3}
                 mask_nans: bool = True,
                 mask_zeros: bool = False,
                 test_months: Sequence = (3, 6, 9, 12),
                 name: str = "MyDataset"):
        self.root = root
        self.data_filename = data_filename
        self.adj_filename = adj_filename
        self.target_key = target_key
        self.timestamps_key = timestamps_key
        self.start_date = start_date
        self.base_freq = base_freq
        self.mask_nans = mask_nans
        self.mask_zeros = mask_zeros
        self.test_months = test_months

        df, mask, self.adj = self.load()

        super().__init__(
            target=df,
            mask=mask,
            # freq=freq,                  # 可选：强制采样率/重采样 :contentReference[oaicite:4]{index=4}
            # temporal_aggregation="mean",
            # spatial_aggregation="mean",
            name="AIR36",
            # similarity_score='distance'
        )

        # 保存邻接矩阵（作为静态属性/协变量都行；这里用 covariate 方便访问 ds.adj）
        # self.add_covariate("adj", adj.astype(np.float32), pattern="n n")

    @property
    def raw_file_names(self):
        # maybe_download 会检查这些文件是否存在 :contentReference[oaicite:5]{index=5}
        return [self.data_filename, self.adj_filename]

    @property
    def required_file_names(self):
        # 你没有 build 步骤，required 就等同 raw
        return self.raw_file_names

    def download(self):
        # 如果你希望自动下载，就在这里写 download_url/extract_zip；否则给出清晰报错
        raise RuntimeError(
            f"未找到数据文件。请把 {self.data_filename} 和 {self.adj_filename} 放到目录:\n"
            f"  {self.root_dir}\n"
            f"或在初始化时传 root=你的数据目录。"
        )

    def load_raw(self):
        # 仅检查文件是否在位；不存在就触发 download() 报错 :contentReference[oaicite:6]{index=6}
        self.maybe_download()

        # -------- load data.npz --------
        npz_path = os.path.join(self.root_dir, self.data_filename)
        fp = np.load(npz_path)

        if self.target_key is None:
            key = fp.files[0]
        else:
            key = self.target_key if self.target_key in fp.files else fp.files[0]

        x = fp[key]
        # 可选时间戳
        if self.timestamps_key in fp.files:
            index = pd.to_datetime(fp[self.timestamps_key])
        else:
            index = pd.date_range(start=self.start_date, periods=x.shape[0], freq=self.base_freq)
        fp.close()

        # 统一成 (T, N, F)
        if x.ndim == 2:
            x = x[..., None]  # (T, N, 1)
        elif x.ndim != 3:
            raise ValueError(f"期望 data 为 2D/3D，实际 x.ndim={x.ndim}, shape={x.shape}")

        T, N, F = x.shape

        # 转成带 MultiIndex 列的 DataFrame（nodes × channels）
        cols = pd.MultiIndex.from_product([range(N), range(F)], names=["nodes", "channels"])
        df = pd.DataFrame(x.reshape(T, N * F), index=index, columns=cols).astype("float32")

        # -------- load adj.npy --------
        adj_path = os.path.join(self.root_dir, self.adj_filename)
        adj = np.load(adj_path).astype("float32")
        if adj.shape != (N, N):
            raise ValueError(f"adj 形状应为 ({N},{N})，实际为 {adj.shape}")

        return df, adj

    def load(self):
        df, adj = self.load_raw()

        mask = None
        if self.mask_nans:
            mask = ~df.isna()
        if self.mask_zeros:
            m0 = (df.values != 0)
            m0 = pd.DataFrame(m0, index=df.index, columns=df.columns)
            mask = m0 if mask is None else (mask & m0)

        return df, mask, adj

    def get_connectivity(self, **kwargs):

        return csr_matrix(self.adj)

    def get_splitter(self, method: Optional[str] = None, **kwargs):
        if method == 'air_quality':
            val_len = kwargs.get('val_len')
            return AirQualitySplitter(test_months=self.test_months,
                                      val_len=val_len)
