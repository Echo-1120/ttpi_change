import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import copy
import matplotlib.pyplot as plt
from collections import deque

# 引入环境
from dynamic_systems import PointMass

try:
    from ttpi import TTPI

    TTPI_AVAILABLE = True
except ImportError:
    TTPI_AVAILABLE = False


# ==========================================
# 1. DDPG 网络结构 (Actor & Critic)
# ==========================================

class Actor(nn.Module):
    """ 演员网络: 输入状态 -> 输出精确的连续动作 """

    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.layer1 = nn.Linear(state_dim, 400)
        self.layer2 = nn.Linear(400, 300)
        self.layer3 = nn.Linear(300, action_dim)
        self.max_action = max_action
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.max_action * self.tanh(self.layer3(x))
        return x


class Critic(nn.Module):
    """ 评论家网络: 输入(状态, 动作) -> 输出 Q值 """

    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.l1 = nn.Linear(state_dim + action_dim, 400)
        self.l2 = nn.Linear(400, 300)
        self.l3 = nn.Linear(300, 1)
        self.relu = nn.ReLU()

    def forward(self, state, action):
        q = self.relu(self.l1(torch.cat([state, action], 1)))
        q = self.relu(self.l2(q))
        return self.l3(q)


# ==========================================
# 2. 经验回放池 (修复版)
# ==========================================

class ReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size=100000):
        self.ptr = 0
        self.size = 0
        self.max_size = max_size

        # Numpy 默认就是 float64 (Double)，这与 dynamic_systems 一致
        self.state = np.zeros((max_size, state_dim))
        self.action = np.zeros((max_size, action_dim))
        self.next_state = np.zeros((max_size, state_dim))
        self.reward = np.zeros((max_size, 1))

    def add(self, state, action, next_state, reward):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        # 【关键修复】使用 torch.tensor 而不是 FloatTensor
        # 这样会自动继承 numpy 的 float64 类型，匹配网络权重
        return (
            torch.tensor(self.state[ind]),
            torch.tensor(self.action[ind]),
            torch.tensor(self.next_state[ind]),
            torch.tensor(self.reward[ind])
        )


# ==========================================
# 3. DDPG 算法核心 (修复版)
# ==========================================

class DDPG:
    def __init__(self, state_dim, action_dim, max_action, device):
        self.device = device

        # 这些网络会自动使用默认的数据类型 (如果 dynamic_systems 设了 Double，这里就是 Double)
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-3)

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)

        self.max_action = max_action
        self.replay_buffer = ReplayBuffer(state_dim, action_dim)
        self.batch_size = 128
        self.gamma = 0.99
        self.tau = 0.005

    def select_action(self, state):
        # 【关键修复】将 numpy 数组转为 tensor 时，不要强制转为 Float
        # 使用 torch.tensor 会保留 float64 属性
        state = torch.tensor(state.reshape(1, -1), device=self.device)
        # 如果 dtype 还是不对，这里可以加 .to(torch.get_default_dtype())

        return self.actor(state).cpu().data.numpy().flatten()

    def train(self):
        if self.replay_buffer.size < self.batch_size:
            return 0

        # 1. 采样 (ReplayBuffer 已经修复，返回的都是匹配的 Tensor)
        state, action, next_state, reward = self.replay_buffer.sample(self.batch_size)
        state = state.to(self.device)
        action = action.to(self.device)
        next_state = next_state.to(self.device)
        reward = reward.to(self.device)

        # 2. 更新 Critic
        with torch.no_grad():
            target_Q = self.critic_target(next_state, self.actor_target(next_state))
            target_Q = reward + self.gamma * target_Q

        current_Q = self.critic(state, action)
        critic_loss = nn.MSELoss()(current_Q, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # 3. 更新 Actor
        actor_loss = -self.critic(state, self.actor(state)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 4. 软更新
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return critic_loss.item()


# ==========================================
# 4. 主程序
# ==========================================

def run_comparison():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 初始化环境
    x_obst = [torch.tensor([0., -0.4]).to(device)]
    r_obst = [0.2]

    # 物理环境参数
    sys = PointMass(order=1, dt=0.01, dim=2, x_obst=x_obst, r_obst=r_obst,
                    w_obst=1.0, w_action=0.5, w_goal=20.0, device=device)

    state_dim = 2
    action_dim = 2
    max_action = 0.25

    print("\n[1/2] Training DDPG Agent (Continuous Control)...")
    agent = DDPG(state_dim, action_dim, max_action, device)

    episodes = 50
    steps_per_ep = 200
    noise_std = 0.1

    rewards_history = []
    start_time = time.time()

    for ep in range(episodes):
        obs = ((np.random.rand(2) * 1.6) - 0.8)
        # 确保这里转 tensor 也不要强制类型
        state_tensor = torch.tensor([obs], device=device)
        ep_reward = 0

        for t in range(steps_per_ep):
            action = agent.select_action(obs)
            action = (action + np.random.normal(0, noise_std, size=action_dim)).clip(-max_action, max_action)

            action_tensor = torch.tensor([action], device=device)
            reward, _ = sys.reward_state_action(state_tensor, action_tensor)
            next_state_tensor = sys.forward_simulate(state_tensor, action_tensor)

            next_obs = next_state_tensor.cpu().numpy().flatten()
            agent.replay_buffer.add(obs, action, next_obs, reward.item())

            state_tensor = next_state_tensor
            obs = next_obs
            ep_reward += reward.item()

            agent.train()

        rewards_history.append(ep_reward)
        if (ep + 1) % 5 == 0:
            print(f"Episode {ep + 1}/{episodes} | Reward: {ep_reward:.2f}")

    gd_time = time.time() - start_time
    print(f"DDPG Finished. Time: {gd_time:.2f}s")

    # --- 运行 TT-Cross ---
    print("\n[2/2] Running TT-Cross...")
    if TTPI_AVAILABLE:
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
        ttpi.train(n_iter_max=15, verbose=True)
        ttpi_time = time.time() - t0
    else:
        ttpi_time = 0;
        ttpi = None;
        sys_tt = None

    # --- 终极评估 ---
    print("\n[Final Evaluation]")

    def eval_model(get_action_fn, sys_obj, is_tensor=True):
        start_pts = [[-0.75, -0.75], [0.8, -0.6], [-0.3, 0.3]]
        total_r = []
        with torch.no_grad():
            for pt in start_pts:
                # 统一使用 torch.tensor
                s_init = torch.tensor([pt], device=device)
                if not is_tensor:
                    # DDPG 使用 numpy 状态进行决策
                    s_curr_np = np.array(pt)

                s_curr = s_init.clone()
                ep_r = 0
                for _ in range(500):
                    if is_tensor:
                        # TT-Cross
                        a = get_action_fn(s_curr)
                        r, _ = sys_obj.reward_state_action(s_curr, a)
                        s_curr = sys_obj.forward_simulate(s_curr, a)
                    else:
                        # DDPG
                        a = get_action_fn(s_curr_np)
                        a_tensor = torch.tensor([a], device=device)
                        r, _ = sys_obj.reward_state_action(s_curr, a_tensor)
                        s_curr = sys_obj.forward_simulate(s_curr, a_tensor)
                        s_curr_np = s_curr.cpu().numpy().flatten()

                    ep_r += r.item()
                total_r.append(ep_r)
        return np.mean(total_r)

    ddpg_score = eval_model(agent.select_action, sys, is_tensor=False)

    if ttpi is not None:
        ttpi_score = eval_model(lambda s: ttpi.policy(s), sys_tt, is_tensor=True)
    else:
        ttpi_score = -999999.0

    print("\n" + "=" * 60)
    print(f"{'Metric':<15} | {'TT-Cross':<20} | {'DDPG (Gradient)':<20}")
    print("-" * 60)
    print(f"{'Time (s)':<15} | {ttpi_time:<20.2f} | {gd_time:<20.2f}")
    print(f"{'Score':<15} | {ttpi_score:<20.2f} | {ddpg_score:<20.2f}")
    print("=" * 60)

    plt.plot(rewards_history)
    plt.title("DDPG Learning Curve")
    plt.show()


if __name__ == "__main__":
    run_comparison()