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
        # 初始化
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
# 2. 带有 CEM 优化的 GD 训练器
# ==========================================

class GDPOTrainer:
    def __init__(self, device='cpu'):
        self.device = device

        # 参数设置：
        x_obst = [torch.tensor([0., -0.4]).to(device)]
        r_obst = [0.2]
        self.sys = PointMass(order=1, dt=0.01, dim=2, x_obst=x_obst, r_obst=r_obst,
                             w_obst=1.0, w_action=0.5, w_goal=20.0, device=device)

        self.pos_bound = 1.0
        self.vel_bound = 0.25
        self.gamma = 0.99
        self.n_bins = 100

        self.v_net = TTLayer(num_dims=2, dim_size=self.n_bins, tt_rank=30).to(device)
        self.v_target = copy.deepcopy(self.v_net)
        self.v_target.eval()

        self.optimizer = optim.Adam(self.v_net.parameters(), lr=0.005)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=5000, gamma=0.5)

    def state_to_idx(self, state):
        norm = (state + self.pos_bound) / (2 * self.pos_bound)
        idx = (norm * (self.n_bins - 1)).long()
        return torch.clamp(idx, 0, self.n_bins - 1)

    def soft_update(self, tau=0.005):
        for target_param, param in zip(self.v_target.parameters(), self.v_net.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

    def compute_q_values(self, state, action, use_target=True):
        """ 辅助函数：计算一批 (s, a) 的 Q 值 """
        ns_flat = self.sys.forward_simulate(state, action)
        r_flat, _ = self.sys.reward_state_action(state, action)

        with torch.no_grad():
            ns_idx = self.state_to_idx(ns_flat)
            net = self.v_target if use_target else self.v_net
            v_next = net(ns_idx).squeeze()

        q_vals = r_flat + self.gamma * v_next
        return q_vals

    def get_best_action_cem(self, state, n_iters=2, n_samples=64, n_elites=10):
        """
        关键改进：CEM (Cross-Entropy Method) 动作优化
        不再只随机撒一次点，而是"撒点->挑最好的->在最好的附近再撒点"
        """
        batch_size = state.shape[0]
        # 初始分布：均值=0，方差=vel_bound
        mu = torch.zeros(batch_size, 2, device=self.device)
        std = torch.ones(batch_size, 2, device=self.device) * self.vel_bound

        for _ in range(n_iters):
            # 1. 从分布中采样动作 (B, n_samples, 2)
            # 使用重参数化技巧采样
            eps = torch.randn(batch_size, n_samples, 2, device=self.device)
            actions = mu.unsqueeze(1) + eps * std.unsqueeze(1)
            actions = torch.clamp(actions, -self.vel_bound, self.vel_bound)

            # 2. 评估这些动作
            s_exp = state.unsqueeze(1).expand(-1, n_samples, -1)
            flat_s = s_exp.reshape(-1, 2)
            flat_a = actions.reshape(-1, 2)

            # 这是一个近似计算，为了速度
            q_flat = self.compute_q_values(flat_s, flat_a, use_target=True)
            q_vals = q_flat.view(batch_size, n_samples)

            # 3. 挑选精英 (Elites)
            topk_vals, topk_inds = torch.topk(q_vals, n_elites, dim=1)

            # 收集精英动作
            # 索引技巧：我们需要从 actions 中取出 topk_inds 对应的动作
            # actions: (B, N, 2) -> gather 需要一些 tensor 魔法，这里简化处理
            # 为了代码清晰，我们用 mask 或者简单循环（Batch小的时候循环并不慢）

            # 高效写法：
            batch_inds = torch.arange(batch_size, device=self.device).unsqueeze(1).expand(-1, n_elites)
            elite_actions = actions[batch_inds, topk_inds]  # (B, n_elites, 2)

            # 4. 更新分布 (新均值和新方差)
            mu = elite_actions.mean(dim=1)
            std = elite_actions.std(dim=1) + 1e-5  # 防止方差为0

        return mu, topk_vals.max(dim=1)[0].unsqueeze(1)  # 返回优化后的均值动作和最大价值

    def train_step(self, batch_size=256):
        state_idx = torch.randint(0, self.n_bins, (batch_size, 2), device=self.device)
        norm_s = state_idx.float() / (self.n_bins - 1)
        state_phys = norm_s * 2 * self.pos_bound - self.pos_bound

        # --- 关键修改：使用 CEM 计算更精准的 Target ---
        # 以前是随机猜，现在是"瞄准"后再射击
        _, target_v = self.get_best_action_cem(state_phys, n_iters=2, n_samples=100, n_elites=10)

        # 更新网络
        pred_v = self.v_net(state_idx)
        loss = torch.mean((pred_v - target_v.detach()) ** 2)  # detach 确保不反传给 target

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()

        return loss.item()

    def get_policy_action_test(self, state):
        # 测试时也使用 CEM 寻找最优动作，确保发挥全部实力
        best_action, _ = self.get_best_action_cem(state, n_iters=3, n_samples=200, n_elites=20)
        return best_action


# ==========================================
# 3. 对比主程序
# ==========================================

def run_comparison():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # -------------------------------------------------
    # 1. 运行 GD (不限时，跑足够步数)
    # -------------------------------------------------
    TOTAL_STEPS = 20000
    print(f"\n--- 1. Running Gradient Descent (CEM-Enhanced, {TOTAL_STEPS} steps) ---")

    gd_trainer = GDPOTrainer(device)
    start_time = time.time()
    losses = []

    for step in range(TOTAL_STEPS):
        loss = gd_trainer.train_step()
        losses.append(loss)
        gd_trainer.soft_update(tau=0.005)

        if step % 2000 == 0:
            print(f"Step {step}/{TOTAL_STEPS} | Loss: {loss:.4f}")

    gd_time = time.time() - start_time
    print(f"GD Finished. Time: {gd_time:.2f}s")

    # -------------------------------------------------
    # 2. 运行 TT-Cross
    # -------------------------------------------------
    print(f"\n--- 2. Running TT-Cross (Original) ---")

    if TTPI_AVAILABLE:
        # 参数一致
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

        t0 = time.time()
        ttpi.train(n_iter_max=20, verbose=True)  # 跑20轮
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

    # 使用 CEM 增强的策略函数进行评估
    gd_score = eval_policy(gd_trainer.get_policy_action_test, gd_trainer.sys)

    if TTPI_AVAILABLE and ttpi is not None:
        ttpi_score = eval_policy(lambda s: ttpi.policy(s), sys_tt)
    else:
        ttpi_score = -999999.0

    print("\n" + "=" * 60)
    print(f"{'Metric':<15} | {'TT-Cross':<20} | {'Gradient (CEM)':<20}")
    print("-" * 60)
    print(f"{'Time (s)':<15} | {ttpi_time:<20.2f} | {gd_time:<20.2f}")
    print(f"{'Score':<15} | {ttpi_score:<20.2f} | {gd_score:<20.2f}")
    print("=" * 60)

    plt.plot(losses)
    plt.title("GD Loss (CEM + Soft Update)")
    plt.show()


if __name__ == "__main__":
    run_comparison()