import torch
import numpy as np

# 强制使用 Double 精度以保证物理计算准确性
torch.set_default_dtype(torch.float64)


class PointMass3D:
    def __init__(self, dt=0.01, device='cpu'):
        self.device = device
        self.dt = dt

        # --- 3D 空间定义 ---
        # 状态: [x, y, z, vx, vy, vz] (6维)
        self.dim_state = 6
        # 动作: [ax, ay, az] (3维)
        self.dim_action = 3

        # 边界 (空间范围)
        self.pos_min = -1.0
        self.pos_max = 1.0
        self.vel_max = 1.0
        self.action_max = 0.5  # 加速度限制

        # 目标: 悬停在原点 [0, 0, 0]
        self.target_pos = torch.tensor([0., 0., 0.], device=device)

        # 障碍物 (3D 球体)
        # 在 (0.3, 0.3, 0.3) 处放一个半径 0.2 的球
        self.obst_center = torch.tensor([[0.3, 0.3, 0.3]], device=device)
        self.obst_radius = 0.2

        # 权重
        self.w_goal = 50.0  # 目标奖励
        self.w_action = 0.1  # 节能奖励
        self.w_obst = 100.0  # 避障惩罚

    def forward_simulate(self, state, action):
        """ 3D 动力学方程: s' = s + v*dt; v' = v + a*dt """
        # state: (Batch, 6) -> [pos(3), vel(3)]
        pos = state[:, :3]
        vel = state[:, 3:]

        # 限制动作范围
        action = torch.clamp(action, -self.action_max, self.action_max)

        # 欧拉积分
        new_pos = pos + vel * self.dt
        new_vel = vel + action * self.dt

        # 边界限制 (撞墙停下)
        new_pos = torch.clamp(new_pos, self.pos_min, self.pos_max)
        new_vel = torch.clamp(new_vel, -self.vel_max, self.vel_max)

        return torch.cat([new_pos, new_vel], dim=1)

    def reward_state_action(self, state, action):
        """ 3D 奖励函数 """
        pos = state[:, :3]

        # 1. 目标距离惩罚 (L2 Distance)
        dist_goal = torch.norm(pos - self.target_pos, dim=1)
        r_goal = -self.w_goal * dist_goal

        # 2. 动作能耗惩罚
        dist_action = torch.norm(action, dim=1)
        r_action = -self.w_action * dist_action

        # 3. 障碍物惩罚 (3D 距离)
        # 计算到球心的距离
        dist_obst = torch.norm(pos - self.obst_center, dim=1)
        # 如果距离 < 半径，产生巨大惩罚
        is_collision = (dist_obst < self.obst_radius).float()
        r_obst = -self.w_obst * is_collision

        total_reward = r_goal + r_action + r_obst
        return total_reward.view(-1, 1), None