import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
import matplotlib.pyplot as plt
from collections import deque

# 引入 3D 环境
from dynamic_systems_3d import PointMass3D

try:
    from ttpi import TTPI

    TTPI_AVAILABLE = True
except ImportError:
    TTPI_AVAILABLE = False


# ==========================================
# 1. DDPG 组件 (保持不变)
# ==========================================

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.l1 = nn.Linear(state_dim, 512)
        self.l2 = nn.Linear(512, 256)
        self.l3 = nn.Linear(256, action_dim)
        self.max_action = max_action
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.relu(self.l1(x))
        x = self.relu(self.l2(x))
        return self.max_action * self.tanh(self.l3(x))


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        self.l1 = nn.Linear(state_dim + action_dim, 512)
        self.l2 = nn.Linear(512, 256)
        self.l3 = nn.Linear(256, 1)
        self.relu = nn.ReLU()

    def forward(self, state, action):
        q = self.relu(self.l1(torch.cat([state, action], 1)))
        q = self.relu(self.l2(q))
        return self.l3(q)


class ReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size=100000):
        self.ptr, self.size, self.max_size = 0, 0, max_size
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
        return (torch.tensor(self.state[ind]), torch.tensor(self.action[ind]),
                torch.tensor(self.next_state[ind]), torch.tensor(self.reward[ind]))


class DDPG:
    def __init__(self, state_dim, action_dim, max_action, device):
        self.device = device
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=1e-3)

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=1e-3)

        self.replay_buffer = ReplayBuffer(state_dim, action_dim)
        self.batch_size = 256
        self.gamma = 0.99
        self.tau = 0.005

    def select_action(self, state):
        state = torch.tensor(state.reshape(1, -1), device=self.device)
        return self.actor(state).cpu().data.numpy().flatten()

    def train(self):
        if self.replay_buffer.size < self.batch_size: return

        state, action, ns, reward = self.replay_buffer.sample(self.batch_size)
        state, action, ns, reward = state.to(self.device), action.to(self.device), ns.to(self.device), reward.to(
            self.device)

        with torch.no_grad():
            target_Q = self.critic_target(ns, self.actor_target(ns))
            target_Q = reward + self.gamma * target_Q

        current_Q = self.critic(state, action)
        critic_loss = nn.MSELoss()(current_Q, target_Q)

        self.critic_opt.zero_grad();
        critic_loss.backward();
        self.critic_opt.step()

        actor_loss = -self.critic(state, self.actor(state)).mean()
        self.actor_opt.zero_grad();
        actor_loss.backward();
        self.actor_opt.step()

        for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        for p, tp in zip(self.actor.parameters(), self.actor_target.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)


# ==========================================
# 2. 主对比程序
# ==========================================

def run_3d_comparison():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 3D Optimization on Device: {device}")

    # 初始化环境
    sys = PointMass3D(dt=0.01, device=device)

    # --- 1. 运行 DDPG (Gradient Method) ---
    print("\n[1/2] Training DDPG on 3D Drone Task (6D Tensor)...")
    agent = DDPG(state_dim=6, action_dim=3, max_action=0.5, device=device)

    episodes = 60
    steps_per_ep = 200
    noise = 0.1

    t0 = time.time()
    scores_ddpg = []

    for ep in range(episodes):
        obs = (np.random.rand(6) * 1.6) - 0.8
        obs[3:] = 0

        ep_reward = 0
        state_tensor = torch.tensor([obs], device=device)

        for t in range(steps_per_ep):
            action = agent.select_action(obs)
            action = (action + np.random.normal(0, noise, size=3)).clip(-0.5, 0.5)

            action_tensor = torch.tensor([action], device=device)
            reward, _ = sys.reward_state_action(state_tensor, action_tensor)
            ns_tensor = sys.forward_simulate(state_tensor, action_tensor)

            ns_np = ns_tensor.cpu().numpy().flatten()
            agent.replay_buffer.add(obs, action, ns_np, reward.item())

            state_tensor = ns_tensor
            obs = ns_np
            ep_reward += reward.item()

            agent.train()

        scores_ddpg.append(ep_reward)
        if (ep + 1) % 10 == 0:
            print(f"Ep {ep + 1} | Reward: {ep_reward:.1f}")

    ddpg_time = time.time() - t0

    # --- 2. 运行 TT-Cross (Original Tensor Train) ---
    print("\n[2/2] Running TT-Cross on 3D Task...")

    if TTPI_AVAILABLE:
        def fw(s, a):
            return sys.forward_simulate(s, a)

        # 【关键修复】: 增加 .squeeze(-1) 以返回 1D Tensor
        def rw(s, a):
            r, _ = sys.reward_state_action(s, a)
            return r.squeeze(-1)

        n_grid = 20
        print(f"Discretizing 6D space with {n_grid} points per dim (Total States: {n_grid ** 6})...")

        dom_s = [torch.linspace(-1, 1, n_grid).to(device)] * 3 + \
                [torch.linspace(-1, 1, n_grid).to(device)] * 3
        dom_a = [torch.linspace(-0.5, 0.5, n_grid).to(device)] * 3

        ttpi = TTPI(domain_state=dom_s, domain_action=dom_a, reward=rw, forward_model=fw, gamma=0.99,
                    rmax_v=40, rmax_a=40, eps_cross_v=1e-3, eps_cross_a=1e-3,
                    device=device, verbose=False)

        t0 = time.time()
        ttpi.train(n_iter_max=10, verbose=True)
        ttpi_time = time.time() - t0
    else:
        ttpi_time = 0;
        ttpi = None

    # --- 3. 终极评估 ---
    print("\n[Final Evaluation]")

    def eval_agent(get_action_fn, is_tensor=True):
        test_pts = [
            [-0.8, -0.8, -0.8, 0, 0, 0],
            [0.5, -0.5, 0.5, 0, 0, 0],
            [-0.2, 0.8, 0.1, 0, 0, 0]
        ]

        scores = []
        with torch.no_grad():
            for pt in test_pts:
                s_init = torch.tensor([pt], device=device)
                if not is_tensor: s_np = np.array(pt)

                s_curr = s_init.clone()
                ep_r = 0
                for _ in range(300):
                    if is_tensor:
                        a = get_action_fn(s_curr)
                        r, _ = sys.reward_state_action(s_curr, a)
                        s_curr = sys.forward_simulate(s_curr, a)
                    else:
                        a = get_action_fn(s_np)
                        a_t = torch.tensor([a], device=device)
                        r, _ = sys.reward_state_action(s_curr, a_t)
                        s_curr = sys.forward_simulate(s_curr, a_t)
                        s_np = s_curr.cpu().numpy().flatten()
                    ep_r += r.item()
                scores.append(ep_r)
        return np.mean(scores)

    score_ddpg = eval_agent(agent.select_action, is_tensor=False)

    if ttpi is not None:
        score_tt = eval_agent(lambda s: ttpi.policy(s), is_tensor=True)
    else:
        score_tt = -999999.0

    print("\n" + "=" * 60)
    print(f"{'Metric':<15} | {'TT-Cross (6D Tensor)':<25} | {'DDPG (Gradient)':<20}")
    print("-" * 65)
    print(f"{'Time (s)':<15} | {ttpi_time:<25.2f} | {ddpg_time:<20.2f}")
    print(f"{'Score':<15} | {score_tt:<25.2f} | {score_ddpg:<20.2f}")
    print("=" * 60)

    plt.plot(scores_ddpg)
    plt.title("3D DDPG Training Curve")
    plt.show()


if __name__ == "__main__":
    run_3d_comparison()