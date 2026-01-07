# 文件名: code/tt_layer.py
import torch
import torch.nn as nn


class TTLayer(nn.Module):
    def __init__(self, num_dims, dim_size, tt_rank, output_dim=1):
        """
        初始化 TT 层 (Tensor Train Layer)
        参数:
        - num_dims: 状态维度数量
        - dim_size: 每个维度的离散化网格数
        - tt_rank: TT 的秩
        """
        super(TTLayer, self).__init__()
        self.num_dims = num_dims
        self.dim_size = dim_size
        self.tt_rank = tt_rank

        self.cores = nn.ParameterList()

        # 1. 第一个 Core: (1, n, r)
        self.cores.append(nn.Parameter(torch.randn(1, dim_size, tt_rank) * 0.01))

        # 2. 中间的 Cores: (r, n, r)
        for _ in range(num_dims - 2):
            self.cores.append(nn.Parameter(torch.randn(tt_rank, dim_size, tt_rank) * 0.01))

        # 3. 最后一个 Core: (r, n, output_dim)
        self.cores.append(nn.Parameter(torch.randn(tt_rank, dim_size, output_dim) * 0.01))

    def forward(self, x_indices):
        """
        x_indices: (Batch_Size, num_dims) 的整数索引
        """
        batch_size = x_indices.shape[0]
        # 初始向量 (Batch, 1, 1)
        curr_state = torch.ones(batch_size, 1, 1, device=x_indices.device)

        for i, core in enumerate(self.cores):
            idx = x_indices[:, i]  # (Batch,)
            # 选出对应的切片: (Batch, r_in, r_out)
            selected_slices = core[:, idx, :].permute(1, 0, 2)
            # 矩阵乘法
            curr_state = torch.bmm(curr_state, selected_slices)

        return curr_state.squeeze(1)  # (Batch, output_dim)