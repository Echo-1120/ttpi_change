import torch
import torch.optim as optim
import numpy as np

# 1. 导入我们刚才写的网络
from tt_layer import TTLayer
# 2. 导入现有的物理环境
from dynamic_systems import PointMass


def train_with_gradient():
    # --- 配置 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 初始化环境 (删除 batch_size 参数)
    sys = PointMass(device=device)

    # 离散化设置
    n_states = sys.dim_state  # 状态维度 (通常是 2)
    n_bins = 200  # 每个状态切成 50 格

    # --- 核心改变：实例化 TT 网络 ---
    v_net = TTLayer(num_dims=n_states, dim_size=n_bins, tt_rank=10).to(device)

    # 定义优化器
    optimizer = optim.Adam(v_net.parameters(), lr=0.01)

    print(f"开始训练! 设备: {device}, TT Rank: 10")

    # --- 模拟训练循环 (Policy Evaluation) ---
    for epoch in range(100):

        # 1. 采样数据 (Batch Sampling)
        # 随机生成一批状态索引 (Batch=256)
        batch_size = 256
        state_indices = torch.randint(0, n_bins, (batch_size, n_states)).to(device)

        # 将索引转为物理状态值 (0 -> -100.0, 50 -> 100.0)
        # 注意：dynamic_systems.py 里定义 min=-100, max=100
        state_phys = (state_indices.float() / n_bins) * 200.0 - 100.0

        # 2. 计算目标值 (Bellman Target)
        # 假设当前策略是随机的，我们先只学 V(s) = Reward(s) 作为演示
        # 构造一个全0的动作来计算奖励
        dummy_action = torch.zeros(batch_size, sys.dim_action).to(device)

        # PointMass 的 reward_state_action 返回两个值: (r_total, r_all)
        # 我们只需要 r_total
        reward, _ = sys.reward_state_action(state_phys, dummy_action)
        target_value = reward.view(-1, 1)  # 目标值

        # 3. 前向传播 (预测)
        pred_value = v_net(state_indices)

        # 4. 计算 Loss (均方误差)
        loss = torch.mean((pred_value - target_value) ** 2)

        # 5. 反向传播 (梯度下降)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.6f}")


if __name__ == "__main__":
    train_with_gradient()