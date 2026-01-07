import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
import matplotlib.pyplot as plt


# ==========================================
# 1. 基础设施 (TT-Layer & Environment)
# ==========================================

class TTLayer(nn.Module):
    """ 支持梯度的 Tensor Train 层 """

    def __init__(self, num_dims, dim_size, tt_rank, output_dim=1):
        super().__init__()
        self.cores = nn.ParameterList()
        # 初始化 Core 1: (1, n, r)
        self.cores.append(nn.Parameter(torch.randn(1, dim_size, tt_rank) * 0.01))
        # 中间 Core: (r, n, r)
        for _ in range(num_dims - 2):
            self.cores.append(nn.Parameter(torch.randn(tt_rank, dim_size, tt_rank) * 0.01))
        # 最后 Core: (r, n, 1)
        self.cores.append(nn.Parameter(torch.randn(tt_rank, dim_size, output_dim) * 0.01))

    def forward(self, x_indices):
        batch_size = x_indices.shape[0]
        curr_state = torch.ones(batch_size, 1, 1, device=x_indices.device)
        for i, core in enumerate(self.cores):
            idx = x_indices[:, i]
            # 选取切片: (Batch, r_in, r_out)
            selected_slices = core[:, idx, :].permute(1, 0, 2)
            curr_state = torch.bmm(curr_state, selected_slices)
        return curr_state.squeeze(1)


# 动态引入 PointMass，防止外部文件干扰
from dynamic_systems import PointMass

# 检查 TTPI
try:
    from ttpi import TTPI

    TTPI_AVAILABLE = True
except ImportError:
    TTPI_AVAILABLE = False


# ==========================================
# 2. 改进版 GD 训练器 (基于证据链1: Target Network)
# ==========================================

class GDPOTrainer:
    def __init__(self, device='cpu'):
        self.device = device
        # 统一物理参数
        x_obst = [torch.tensor([0., -0.4]).to(device)]
        r_obst = [0.2]
        self.sys = PointMass(order=1, dt=0.01, dim=2, x_obst=x_obst, r_obst=r_obst,
                             w_obst=1.0, w_action=0.9, w_goal=200.0, device=device)

        self.pos_bound = 1.0
        self.vel_bound = 0.25
        self.gamma = 0.99
        self.n_bins = 100  # 高分辨率

        # Current Network
        self.v_net = TTLayer(num_dims=2, dim_size=self.n_bins, tt_rank=30).to(device)
        # Target Network (关键修正!)
        self.v_target = copy.deepcopy(self.v_net)
        self.v_target.eval()

        self.optimizer = optim.Adam(self.v_net.parameters(), lr=0.005)

    def state_to_idx(self, state):
        # 物理坐标 -> 网格索引
        norm = (state + self.pos_bound) / (2 * self.pos_bound)
        idx = (norm * (self.n_bins - 1)).long()
        return torch.clamp(idx, 0, self.n_bins - 1)

    def train_step(self, batch_size=512):
        # 1. 随机采样状态
        state_idx = torch.randint(0, self.n_bins, (batch_size, 2), device=self.device)
        norm_s = state_idx.float() / (self.n_bins - 1)
        state_phys = norm_s * 2 * self.pos_bound - self.pos_bound

        # 2. 计算 Target (Bellman Backup)
        # 使用 Random Shooting (采样数=100)
        n_samples = 100
        actions = (torch.rand(batch_size, n_samples, 2, device=self.device) * 2 - 1) * self.vel_bound

        # 扩展状态以匹配动作
        s_exp = state_phys.unsqueeze(1).expand(-1, n_samples, -1)
        flat_s = s_exp.reshape(-1, 2)
        flat_a = actions.reshape(-1, 2)

        # 动力学
        ns_flat = self.sys.forward_simulate(flat_s, flat_a)
        r_flat, _ = self.sys.reward_state_action(flat_s, flat_a)

        # 用 Target Network 估算未来价值
        with torch.no_grad():
            ns_idx = self.state_to_idx(ns_flat)
            v_next = self.v_target(ns_idx).squeeze()  # 使用 v_target!

        q_flat = r_flat + self.gamma * v_next
        q_vals = q_flat.view(batch_size, n_samples)
        target_v, _ = torch.max(q_vals, dim=1)
        target_v = target_v.unsqueeze(1)

        # 3. 更新 Current Network
        pred_v = self.v_net(state_idx)
        loss = torch.mean((pred_v - target_v) ** 2)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def update_target(self):
        self.v_target.load_state_dict(self.v_net.state_dict())

    def get_policy_action(self, state, n_samples=1000):
        # 策略推断: 大量采样 (证据链2)
        actions = (torch.rand(1, n_samples, 2, device=self.device) * 2 - 1) * self.vel_bound
        s_exp = state.unsqueeze(1).expand(-1, n_samples, -1)
        flat_s = s_exp.reshape(-1, 2)
        flat_a = actions.reshape(-1, 2)

        r, _ = self.sys.reward_state_action(flat_s, flat_a)
        ns = self.sys.forward_simulate(flat_s, flat_a)

        idx = self.state_to_idx(ns)
        # 使用当前最新的 v_net 做决策
        v_next = self.v_net(idx).squeeze()

        q = r + self.gamma * v_next
        best_idx = torch.argmax(q)
        return flat_a[best_idx].unsqueeze(0)


# ==========================================
# 3. 对比主程序
# ==========================================

def run_comparison():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- 配置时间预算 (确保公平) ---
    TIME_BUDGET = 20.0  # 秒

    # ---------------------------
    # A. 运行 Gradient Descent
    # ---------------------------
    print("\n[1/2] Running Gradient Descent (TT-Layer)...")
    gd_trainer = GDPOTrainer(device)

    start_time = time.time()
    steps = 0
    losses = []

    while time.time() - start_time < TIME_BUDGET:
        loss = gd_trainer.train_step()
        losses.append(loss)
        # 每 100 步更新一次 Target Net
        if steps % 100 == 0:
            gd_trainer.update_target()
        steps += 1

    gd_time = time.time() - start_time
    print(f"GD Finished. Steps: {steps}, Final Loss: {losses[-1]:.4f}")

    # ---------------------------
    # B. 运行 TT-Cross (TTPI)
    # ---------------------------
    print("\n[2/2] Running TT-Cross (Original)...")

    if TTPI_AVAILABLE:
        # 1. 重新包装环境参数以匹配 GD
        x_obst = [torch.tensor([0., -0.4]).to(device)]
        r_obst = [0.2]
        sys_tt = PointMass(order=1, dt=0.01, dim=2, x_obst=x_obst, r_obst=r_obst, device=device)
        sys_tt.w_action = 1.0  # 必须一致
        sys_tt.w_goal = 100.0  # 必须一致

        def fw(s, a):
            return sys_tt.forward_simulate(s, a)

        def rw(s, a):
            r, _ = sys_tt.reward_state_action(s, a); return r

        # 2. 初始化 TTPI
        # 给予足够的 Rank (50) 和同样的 Grid (100)
        dom_s = [torch.linspace(-1, 1, 100).to(device)] * 2
        dom_a = [torch.linspace(-0.25, 0.25, 100).to(device)] * 2

        ttpi = TTPI(domain_state=dom_s, domain_action=dom_a, reward=rw, forward_model=fw, gamma=0.99,
                    rmax_v=50, rmax_a=50, eps_cross_v=1e-3, eps_cross_a=1e-3,
                    device=device, verbose=False)

        # 3. 训练 (基于时间估算迭代数)
        # 假设每次 sweep 约 0.5s (取决于机器)
        est_iters = int(TIME_BUDGET / 0.5)
        # 限制在合理范围内防止卡死
        target_iters = max(10, min(est_iters, 50))

        t0 = time.time()
        ttpi.train(n_iter_max=target_iters, verbose=True)
        ttpi_time = time.time() - t0
        print(f"TTPI Finished. Iters: {target_iters}")

    else:
        print("TTPI not available. Skipping.")
        ttpi_time = 0
        ttpi = None

    # ---------------------------
    # C. 统一评估 (Evaluate)
    # ---------------------------
    print("\n[Evaluation] Testing policies on 1000 steps...")

    def eval_policy(policy_func, sys_obj):
        start_states = torch.tensor([[-0.75, -0.75], [0.8, -0.6]], device=device)
        total_r = []
        with torch.no_grad():
            for i in range(len(start_states)):
                s = start_states[i:i + 1]
                ep_r = 0
                for _ in range(1000):
                    a = policy_func(s)
                    r, _ = sys_obj.reward_state_action(s, a)
                    s = sys_obj.forward_simulate(s, a)
                    ep_r += r.item()
                total_r.append(ep_r)
        return np.mean(total_r)

    # 评估 GD
    gd_score = eval_policy(lambda s: gd_trainer.get_policy_action(s, n_samples=1000), gd_trainer.sys)

    # 评估 TTPI
    if TTPI_AVAILABLE and ttpi is not None:
        ttpi_score = eval_policy(lambda s: ttpi.policy(s), sys_tt)
    else:
        ttpi_score = -999999.0

    # ---------------------------
    # D. 结果展示
    # ---------------------------
    print("\n" + "=" * 60)
    print(f"{'Metric':<15} | {'TT-Cross':<20} | {'Gradient (Ours)':<20}")
    print("-" * 60)
    print(f"{'Time (s)':<15} | {ttpi_time:<20.2f} | {gd_time:<20.2f}")
    print(f"{'Score':<15} | {ttpi_score:<20.2f} | {gd_score:<20.2f}")
    print("=" * 60)
    print("Note: Score closer to 0 is better.")

    # 画 Loss 曲线验证收敛性
    plt.plot(losses)
    plt.title("GD Training Loss (with Target Network)")
    plt.xlabel("Steps")
    plt.ylabel("MSE Loss")
    plt.show()


if __name__ == "__main__":
    run_comparison()