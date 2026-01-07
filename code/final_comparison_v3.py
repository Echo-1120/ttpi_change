import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
import matplotlib.pyplot as plt


# ==========================================
# 1. 基础设施
# ==========================================

class TTLayer(nn.Module):
    def __init__(self, num_dims, dim_size, tt_rank, output_dim=1):
        super().__init__()
        self.cores = nn.ParameterList()
        # 初始化：使用较小的方差，有助于训练初期的稳定性
        self.cores.append(nn.Parameter(torch.randn(1, dim_size, tt_rank) * 0.01))
        for _ in range(num_dims - 2):
            self.cores.append(nn.Parameter(torch.randn(tt_rank, dim_size, tt_rank) * 0.01))
        self.cores.append(nn.Parameter(torch.randn(tt_rank, dim_size, output_dim) * 0.01))

    def forward(self, x_indices):
        batch_size = x_indices.shape[0]
        curr_state = torch.ones(batch_size, 1, 1, device=x_indices.device)
        for i, core in enumerate(self.cores):
            idx = x_indices[:, i]
            selected_slices = core[:, idx, :].permute(1, 0, 2)
            curr_state = torch.bmm(curr_state, selected_slices)
        return curr_state.squeeze(1)


from dynamic_systems import PointMass

try:
    from ttpi import TTPI

    TTPI_AVAILABLE = True
except ImportError:
    TTPI_AVAILABLE = False


# ==========================================
# 2. 改进版 GD 训练器 (软更新 + 学习率衰减)
# ==========================================

class GDPOTrainer:
    def __init__(self, device='cpu'):
        self.device = device

        # 参数设置：保持温和的奖励，利于 GD 学习
        x_obst = [torch.tensor([0., -0.4]).to(device)]
        r_obst = [0.2]
        self.sys = PointMass(order=1, dt=0.01, dim=2, x_obst=x_obst, r_obst=r_obst,
                             w_obst=1.0, w_action=0.5, w_goal=20.0, device=device)

        self.pos_bound = 1.0
        self.vel_bound = 0.25
        self.gamma = 0.99
        self.n_bins = 100

        # 网络初始化
        self.v_net = TTLayer(num_dims=2, dim_size=self.n_bins, tt_rank=30).to(device)
        self.v_target = copy.deepcopy(self.v_net)
        self.v_target.eval()

        # 优化器
        self.optimizer = optim.Adam(self.v_net.parameters(), lr=0.005)
        # 学习率调度器：每 5000 步衰减一半，帮助后期收敛
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=5000, gamma=0.5)

    def state_to_idx(self, state):
        norm = (state + self.pos_bound) / (2 * self.pos_bound)
        idx = (norm * (self.n_bins - 1)).long()
        return torch.clamp(idx, 0, self.n_bins - 1)

    def soft_update(self, tau=0.005):
        """
        软更新: theta_target = tau * theta_current + (1 - tau) * theta_target
        这能消除 Loss 的锯齿震荡
        """
        for target_param, param in zip(self.v_target.parameters(), self.v_net.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

    def train_step(self, batch_size=256):
        # 1. 采样状态
        state_idx = torch.randint(0, self.n_bins, (batch_size, 2), device=self.device)
        norm_s = state_idx.float() / (self.n_bins - 1)
        state_phys = norm_s * 2 * self.pos_bound - self.pos_bound

        # 2. Bellman Backup (Target 计算)
        # 增加采样数到 150
        n_samples = 150
        actions = (torch.rand(batch_size, n_samples, 2, device=self.device) * 2 - 1) * self.vel_bound

        s_exp = state_phys.unsqueeze(1).expand(-1, n_samples, -1)
        flat_s = s_exp.reshape(-1, 2)
        flat_a = actions.reshape(-1, 2)

        ns_flat = self.sys.forward_simulate(flat_s, flat_a)
        r_flat, _ = self.sys.reward_state_action(flat_s, flat_a)

        with torch.no_grad():
            ns_idx = self.state_to_idx(ns_flat)
            # 使用 Target 网络估值
            v_next = self.v_target(ns_idx).squeeze()

        q_flat = r_flat + self.gamma * v_next
        q_vals = q_flat.view(batch_size, n_samples)
        target_v, _ = torch.max(q_vals, dim=1)
        target_v = target_v.unsqueeze(1)

        # 3. 梯度更新 Current 网络
        pred_v = self.v_net(state_idx)
        loss = torch.mean((pred_v - target_v) ** 2)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()  # 更新学习率

        return loss.item()

    def get_policy_action(self, state, n_samples=1000):
        # 评估时使用大量采样
        actions = (torch.rand(1, n_samples, 2, device=self.device) * 2 - 1) * self.vel_bound
        s_exp = state.unsqueeze(1).expand(-1, n_samples, -1)
        flat_s = s_exp.reshape(-1, 2)
        flat_a = actions.reshape(-1, 2)

        r, _ = self.sys.reward_state_action(flat_s, flat_a)
        ns = self.sys.forward_simulate(flat_s, flat_a)

        idx = self.state_to_idx(ns)
        # 策略使用 Current 网络 (通常比 Target 更激进/准确)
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

    # -------------------------------------------------
    # 1. 运行 GD (无时间限制，跑固定步数)
    # -------------------------------------------------
    # 设定一个足够大的步数，保证收敛
    TOTAL_STEPS = 25000
    print(f"\n--- 1. Running Gradient Descent ({TOTAL_STEPS} steps) ---")

    gd_trainer = GDPOTrainer(device)

    start_time = time.time()
    losses = []

    for step in range(TOTAL_STEPS):
        loss = gd_trainer.train_step()
        losses.append(loss)

        # 关键：每步都做软更新，而不是每100步做硬更新
        gd_trainer.soft_update(tau=0.005)

        if step % 1000 == 0:
            current_lr = gd_trainer.optimizer.param_groups[0]['lr']
            print(f"Step {step}/{TOTAL_STEPS} | Loss: {loss:.4f} | LR: {current_lr:.6f}")

    gd_time = time.time() - start_time
    print(f"GD Finished. Time: {gd_time:.2f}s")

    # -------------------------------------------------
    # 2. 运行 TT-Cross (跑固定次数)
    # -------------------------------------------------
    print(f"\n--- 2. Running TT-Cross (Original) ---")

    if TTPI_AVAILABLE:
        # 保持参数一致
        x_obst = [torch.tensor([0., -0.4]).to(device)]
        r_obst = [0.2]
        sys_tt = PointMass(order=1, dt=0.01, dim=2, x_obst=x_obst, r_obst=r_obst, device=device)
        sys_tt.w_action = 0.5
        sys_tt.w_goal = 20.0

        def fw(s, a):
            return sys_tt.forward_simulate(s, a)

        def rw(s, a):
            r, _ = sys_tt.reward_state_action(s, a); return r

        dom_s = [torch.linspace(-1, 1, 100).to(device)] * 2
        dom_a = [torch.linspace(-0.25, 0.25, 100).to(device)] * 2

        ttpi = TTPI(domain_state=dom_s, domain_action=dom_a, reward=rw, forward_model=fw, gamma=0.99,
                    rmax_v=30, rmax_a=30, eps_cross_v=1e-3, eps_cross_a=1e-3,
                    device=device, verbose=False)

        # 让 TT 跑 20 次迭代，这通常需要几十秒，保证它也收敛
        t0 = time.time()
        ttpi.train(n_iter_max=20, verbose=True)
        ttpi_time = time.time() - t0
    else:
        ttpi_time = 0;
        ttpi = None

    # -------------------------------------------------
    # 3. 评估
    # -------------------------------------------------
    print("\n--- 3. Evaluation ---")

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

    gd_score = eval_policy(lambda s: gd_trainer.get_policy_action(s, n_samples=1000), gd_trainer.sys)

    if TTPI_AVAILABLE and ttpi is not None:
        ttpi_score = eval_policy(lambda s: ttpi.policy(s), sys_tt)
    else:
        ttpi_score = -999999.0

    print("\n" + "=" * 60)
    print(f"{'Metric':<15} | {'TT-Cross':<20} | {'Gradient (Ours)':<20}")
    print("-" * 60)
    print(f"{'Time (s)':<15} | {ttpi_time:<20.2f} | {gd_time:<20.2f}")
    print(f"{'Score':<15} | {ttpi_score:<20.2f} | {gd_score:<20.2f}")
    print("=" * 60)

    # 此时的 Loss 曲线应该是平滑下降的
    plt.plot(losses)
    plt.title("GD Training Loss (Soft Update)")
    plt.xlabel("Steps")
    plt.ylabel("MSE Loss")
    plt.show()


if __name__ == "__main__":
    run_comparison()