import torch
import torch.optim as optim
import time
import numpy as np
import copy  # 引入 copy 用于处理 Target Network

# 导入模块
from tt_layer import TTLayer
from dynamic_systems import PointMass


class GDPOTrainer:
    def __init__(self, device='cpu'):
        self.device = device

        # 1. 环境初始化 (权重与 compare_methods 保持一致)
        x_obst = [torch.tensor([0., -0.4]).to(device)]
        r_obst = [0.2]

        # 注意: 这里的默认权重会被 compare_methods.py 外部覆盖
        # 但为了独立运行，我们也设为优化后的低权重
        self.sys = PointMass(
            order=1, dt=0.01, dim=2,
            x_obst=x_obst, r_obst=r_obst,
            w_obst=1.0, w_action=0.9, w_goal=200, w_scale=1,
            device=device
        )

        self.pos_bound = 1.0
        self.vel_bound = 0.25
        self.gamma = 0.99
        self.n_bins = 100  # 高分辨率

        # 2. 初始化网络
        # 关键改进: 初始化两个网络 (Current 和 Target)
        self.v_net = TTLayer(num_dims=2, dim_size=self.n_bins, tt_rank=20).to(device)
        self.v_target = copy.deepcopy(self.v_net)  # Target Network
        self.v_target.eval()  # Target 网络不需要梯度

        self.optimizer = optim.Adam(self.v_net.parameters(), lr=1e-3)

    def state_to_idx(self, state):
        # 增加安全性 clip，防止索引越界
        norm = (state + self.pos_bound) / (2 * self.pos_bound)
        idx = (norm * (self.n_bins - 1)).long()
        return torch.clamp(idx, 0, self.n_bins - 1)

    def get_best_action_value(self, state_batch, n_samples=100, use_target=False):
        """
        使用 Random Shooting 寻找最优动作和对应价值
        """
        B = state_batch.shape[0]
        D = self.sys.dim_action

        # 1. 采样动作 (B, N, D)
        actions = (torch.rand(B, n_samples, D, device=self.device) * 2 - 1) * self.vel_bound

        # 2. 预测下一状态
        states_exp = state_batch.unsqueeze(1).expand(-1, n_samples, -1)
        flat_s = states_exp.reshape(-1, self.sys.dim_state)
        flat_a = actions.reshape(-1, D)

        # 动力学前向
        next_s_flat = self.sys.forward_simulate(flat_s, flat_a)
        r_flat, _ = self.sys.reward_state_action(flat_s, flat_a)

        # 3. 计算 V(s')
        # 关键改进: 如果计算 Target，必须用 v_target 网络！
        net = self.v_target if use_target else self.v_net

        with torch.no_grad():
            next_idx = self.state_to_idx(next_s_flat)
            v_next_flat = net(next_idx)

        q_flat = r_flat + self.gamma * v_next_flat.squeeze()
        q_vals = q_flat.view(B, n_samples)

        # 4. 取最大值
        max_q, best_idx = torch.max(q_vals, dim=1)
        return max_q.unsqueeze(1)

    def train(self, steps=5000, batch_size=256):  # 增加步数到 5000
        print(f"Start Gradient Training for {steps} steps (Target Network Enabled)...")
        start_time = time.time()
        loss_history = []

        # 同步频率
        target_update_freq = 200

        for step in range(steps):
            # 1. 采样状态
            state_idx = torch.randint(0, self.n_bins, (batch_size, 2), device=self.device)
            norm_s = state_idx.float() / (self.n_bins - 1)
            state_phys = norm_s * 2 * self.pos_bound - self.pos_bound

            # 2. 计算 Target (使用 v_target 网络)
            # 采样数增加到 200 以获得更准的 Target
            target_v = self.get_best_action_value(state_phys, n_samples=200, use_target=True)

            # 3. 预测 Current (使用 v_net 网络)
            pred_v = self.v_net(state_idx)

            # 4. 梯度更新
            loss = torch.mean((pred_v - target_v) ** 2)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # 5. 更新 Target Network
            if step % target_update_freq == 0:
                self.v_target.load_state_dict(self.v_net.state_dict())
                print(f"Step {step}, Loss: {loss.item():.5f} | Target Net Updated")
                loss_history.append(loss.item())

        duration = time.time() - start_time
        print(f"Training Done. Time: {duration:.2f}s")
        return duration, loss_history

    def evaluate(self):
        # 简单的内部测试，实际对比使用 compare_methods.py 的外部评估
        return 0.0


if __name__ == "__main__":
    trainer = GDPOTrainer()
    trainer.train(steps=1000)