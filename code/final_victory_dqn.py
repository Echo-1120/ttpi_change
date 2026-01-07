import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import copy
import matplotlib.pyplot as plt
from collections import deque


# ==========================================
# 1. 基础设施 (TT-Layer & Environment)
# ==========================================

class TTLayer(nn.Module):
    """ TT层作为 Q 网络: 输入状态，输出 Q(s, a) 的近似值 """

    def __init__(self, num_dims, dim_size, tt_rank, output_dim=1):
        super().__init__()
        self.cores = nn.ParameterList()
        # 初始化
        self.cores.append(nn.Parameter(torch.randn(1, dim_size, tt_rank) * 0.05))
        for _ in range(num_dims - 2):
            self.cores.append(nn.Parameter(torch.randn(tt_rank, dim_size, tt_rank) * 0.05))
        self.cores.append(nn.Parameter(torch.randn(tt_rank, dim_size, output_dim) * 0.05))

    def forward(self, x_indices):
        batch_size = x_indices.shape[0]
        curr_state = torch.ones(batch_size, 1, 1, device=x_indices.device)
        for i, core in enumerate(self.cores):
            idx = x_indices[:, i]
            # 查表 + 矩阵乘法
            selected_slices = core[:, idx, :].permute(1, 0, 2)
            curr_state = torch.bmm(curr_state, selected_slices)
        return curr_state.squeeze(1)


# 引入环境
from dynamic_systems import PointMass

try:
    from ttpi import TTPI

    TTPI_AVAILABLE = True
except ImportError:
    TTPI_AVAILABLE = False


# ==========================================
# 2. 核心组件：经验回放池
# ==========================================

class ReplayBuffer:
    def __init__(self, capacity, device):
        self.buffer = deque(maxlen=capacity)
        self.device = device

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)

        return (torch.stack(state),
                torch.stack(action),
                torch.stack(reward),
                torch.stack(next_state),
                torch.stack(done))

    def __len__(self):
        return len(self.buffer)


# ==========================================
# 3. DQN 智能体 (Agent)
# ==========================================

class TT_DQN_Agent:
    def __init__(self, device='cpu'):
        self.device = device

        # --- 环境参数 (保持公平对比) ---
        x_obst = [torch.tensor([0., -0.4]).to(device)]
        r_obst = [0.2]
        # 注意：w_goal=20，给 GD 一个合理的目标
        self.sys = PointMass(order=1, dt=0.01, dim=2, x_obst=x_obst, r_obst=r_obst,
                             w_obst=1.0, w_action=0.5, w_goal=20.0, device=device)

        self.pos_bound = 1.0
        self.vel_bound = 0.25
        self.gamma = 0.99
        self.n_bins = 100

        # --- Q 网络 (Current & Target) ---
        # 我们用 TTLayer 来拟合 Q(s)，这里简化处理，
        # 输入状态 index，输出该状态的最优 Value (或者理解为 V-Network，配合 Model 选动作)
        self.q_net = TTLayer(num_dims=2, dim_size=self.n_bins, tt_rank=30).to(device)
        self.target_net = copy.deepcopy(self.q_net)
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=0.001)
        self.memory = ReplayBuffer(capacity=10000, device=device)

        self.batch_size = 128
        self.epsilon = 1.0  # 探索率初始值
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

    def state_to_idx(self, state):
        norm = (state + self.pos_bound) / (2 * self.pos_bound)
        idx = (norm * (self.n_bins - 1)).long()
        return torch.clamp(idx, 0, self.n_bins - 1)

    def get_action(self, state, eval_mode=False):
        """ Epsilon-Greedy 策略 """
        # 1. 探索: 随机动作
        if not eval_mode and random.random() < self.epsilon:
            action = (torch.rand(1, 2, device=self.device) * 2 - 1) * self.vel_bound
            return action

        # 2. 利用: 使用 Q 网络 + 物理模型选择最佳动作 (MPC-style 1-step lookahead)
        # 采样 50 个候选动作，看哪个 Q(s', a) 最大
        n_candidates = 50 if not eval_mode else 200  # 评估时采样更多

        actions = (torch.rand(1, n_candidates, 2, device=self.device) * 2 - 1) * self.vel_bound
        s_exp = state.unsqueeze(1).expand(-1, n_candidates, -1)
        flat_s = s_exp.reshape(-1, 2)
        flat_a = actions.reshape(-1, 2)

        # 预测下一步
        ns_flat = self.sys.forward_simulate(flat_s, flat_a)
        r_flat, _ = self.sys.reward_state_action(flat_s, flat_a)

        with torch.no_grad():
            ns_idx = self.state_to_idx(ns_flat)
            v_next = self.q_net(ns_idx).squeeze()

        q_vals = r_flat + self.gamma * v_next
        best_idx = torch.argmax(q_vals)

        return flat_a[best_idx].unsqueeze(0)

    def update(self):
        if len(self.memory) < self.batch_size:
            return 0.0

        # 1. 从回放池采样 (真实轨迹数据!)
        state, action, reward, next_state, done = self.memory.sample(self.batch_size)
        state = state.squeeze(1)
        action = action.squeeze(1)
        reward = reward.squeeze(1)
        next_state = next_state.squeeze(1)

        # 2. 计算 Target Q 值 (Bellman)
        # r + gamma * max_a Q_target(s', a)
        with torch.no_grad():
            # 为了计算 max_a Q(s',a)，我们再次做一次随机采样动作优化
            n_samples = 20
            rand_actions = (torch.rand(self.batch_size, n_samples, 2, device=self.device) * 2 - 1) * self.vel_bound

            ns_exp = next_state.unsqueeze(1).expand(-1, n_samples, -1)
            ra_flat = rand_actions.reshape(-1, 2)
            ns_flat = ns_exp.reshape(-1, 2)

            # 再往前推一步 (1-step lookahead for target)
            nns_flat = self.sys.forward_simulate(ns_flat, ra_flat)
            rr_flat, _ = self.sys.reward_state_action(ns_flat, ra_flat)

            nns_idx = self.state_to_idx(nns_flat)
            target_v_next = self.target_net(nns_idx).squeeze()

            target_q_candidates = rr_flat + self.gamma * target_v_next
            target_q_candidates = target_q_candidates.view(self.batch_size, n_samples)

            best_target_q, _ = target_q_candidates.max(dim=1)

            target = reward + self.gamma * best_target_q

        # 3. 计算 Current Q 值 (利用当前网络)
        # 注意: 这里的 Q_net 其实学的是 V(s)，所以我们要用 s 对应的 V 来逼近
        # 在这个特殊的架构里，我们将 V(s) 视为 Q(s, best_a)
        # 实际上我们这里是在做 Fitted Value Iteration on Trajectories

        s_idx = self.state_to_idx(state)
        current_v = self.q_net(s_idx).squeeze()

        # Loss: 预测的 V(s) 应该等于 (r + V(s'))
        # 这里有一个近似：我们假设当前存储的 (s, a) 是好的，或者说我们在拟合 V(s)
        loss = nn.MSELoss()(current_v, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Epsilon 衰减
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return loss.item()

    def soft_update_target(self, tau=0.01):
        for tp, cp in zip(self.target_net.parameters(), self.q_net.parameters()):
            tp.data.copy_(tau * cp.data + (1.0 - tau) * tp.data)


# ==========================================
# 4. 对比主程序
# ==========================================

def run_comparison():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- 1. 运行 DQN (基于轨迹的训练) ---
    print("\n[1/2] Training TT-DQN Agent...")
    agent = TT_DQN_Agent(device)

    episodes = 50  # 跑 50 个回合
    steps_per_ep = 200  # 每个回合 200 步

    start_time = time.time()
    rewards_history = []

    for ep in range(episodes):
        # 随机重置起点
        start_pos = (torch.rand(1, 2, device=device) * 1.6) - 0.8
        state = start_pos
        ep_reward = 0

        for t in range(steps_per_ep):
            # 1. 选动作
            action = agent.get_action(state)

            # 2. 执行
            next_state = agent.sys.forward_simulate(state, action)
            reward, _ = agent.sys.reward_state_action(state, action)

            # 3. 存入回放池
            done = torch.tensor([0.0], device=device)  # 这里没有终止状态，一直跑
            agent.memory.push(state, action, reward, next_state, done)

            state = next_state
            ep_reward += reward.item()

            # 4. 训练 (每步都训)
            loss = agent.update()
            agent.soft_update_target()

        print(f"Episode {ep + 1}/{episodes} | Reward: {ep_reward:.2f} | Epsilon: {agent.epsilon:.2f}")
        rewards_history.append(ep_reward)

    gd_time = time.time() - start_time
    print(f"DQN Training Finished. Time: {gd_time:.2f}s")

    # --- 2. 运行 TT-Cross ---
    print("\n[2/2] Running TT-Cross...")
    if TTPI_AVAILABLE:
        # 保持参数一致
        sys_tt = PointMass(order=1, dt=0.01, dim=2, x_obst=agent.sys.x_obst, r_obst=agent.sys.r_obst,
                           w_obst=1.0, w_action=0.5, w_goal=20.0, device=device)  # 参数对齐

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
        # 让 TT 跑同样的挂钟时间，或者固定迭代次数
        ttpi.train(n_iter_max=15, verbose=True)
        ttpi_time = time.time() - t0
    else:
        ttpi_time = 0;
        ttpi = None;
        sys_tt = None

    # --- 3. 终极评估 ---
    print("\n[Final Evaluation] Testing on fixed start points...")

    def eval_policy(get_action_fn, sys_obj):
        start_states = torch.tensor([[-0.75, -0.75], [0.8, -0.6], [-0.3, 0.3]], device=device)
        total_r = []
        with torch.no_grad():
            for i in range(len(start_states)):
                s = start_states[i:i + 1]
                ep_r = 0
                for _ in range(500):  # 测试 500 步
                    a = get_action_fn(s)  # 获取动作
                    r, _ = sys_obj.reward_state_action(s, a)
                    s = sys_obj.forward_simulate(s, a)
                    ep_r += r.item()
                total_r.append(ep_r)
        return np.mean(total_r)

    # 评估 DQN
    # 注意：评估时关闭 epsilon 探索，使用 eval_mode=True
    gd_score = eval_policy(lambda s: agent.get_action(s, eval_mode=True), agent.sys)

    # 评估 TTPI
    if ttpi is not None:
        ttpi_score = eval_policy(lambda s: ttpi.policy(s), sys_tt)
    else:
        ttpi_score = -999999.0

    print("\n" + "=" * 60)
    print(f"{'Metric':<15} | {'TT-Cross':<20} | {'TT-DQN (Ours)':<20}")
    print("-" * 60)
    print(f"{'Time (s)':<15} | {ttpi_time:<20.2f} | {gd_time:<20.2f}")
    print(f"{'Score':<15} | {ttpi_score:<20.2f} | {gd_score:<20.2f}")
    print("=" * 60)

    plt.plot(rewards_history)
    plt.title("DQN Learning Curve (Reward per Episode)")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.show()


if __name__ == "__main__":
    run_comparison()