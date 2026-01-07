import torch

torch.set_default_dtype(torch.float64)


class PointMass:
    def __init__(self, dt=0.01,
                 x_obst=[], r_obst=[], order=1, dim=2,
                 w_obst=0., w_action=0.1, w_goal=0.9, w_scale=1.0, device='cpu'):
        ''' 
            PointMass 动力学系统
            修改记录:
            - 调整了默认权重，降低 w_action 以突出路径规划能力
        '''
        self.device = device
        self.dim = dim
        self.dim_state = dim
        self.dim_action = dim

        self.position_min = -100
        self.position_max = 100

        self.velocity_max = 100
        self.velocity_min = -100

        self.action_max = 100
        self.action_min = -100

        self.dt = dt
        self.order = order

        if order == 1:  # velocity control
            self.forward_simulate = self.forward_simulate_1
        else:  # acceleration control
            self.forward_simulate = self.forward_simulate_2

        self.x_obst = x_obst
        self.r_obst = r_obst

        self.margin = 0.01

        # --- 关键修改：降低动作惩罚的基准分母，避免权重过大 ---
        self.b_action = 1.0
        self.b_obst = 1.0
        self.b_goal = 1.0
        self.b_velocity = 1.0

        # 使用传入的权重 (在外部类初始化时会覆盖这些)
        self.w_obst = w_obst
        self.w_goal = w_goal
        self.w_action = w_action
        self.w_scale = w_scale

        self.target_position = torch.tensor([[0] * self.dim]).to(self.device)
        self.target_velocity = torch.tensor([[0] * self.dim]).to(self.device)

    def forward_simulate_2(self, state, action):
        position = state[:, :self.dim]
        velocity = state[:, self.dim:]
        action = torch.clip(action, self.action_min, self.action_max)
        d_position = velocity * self.dt
        d_velocity = action * self.dt

        position_new = torch.clip(position + d_position, self.position_min, self.position_max)
        velocity_new = torch.clip(velocity + d_velocity, self.velocity_min, self.velocity_max)

        state_new = torch.cat((position_new, velocity_new), dim=-1)
        return state_new

    def forward_simulate_1(self, state, action):
        action = torch.clip(action, self.action_min, self.action_max)
        d_position = action * self.dt
        state_new = torch.clip(state + d_position, self.position_min, self.position_max)
        return state_new

    def dist_position(self, position):
        d_x = torch.linalg.norm(position - self.target_position, dim=1)
        return d_x

    def dist_collision(self, position):
        batch_size = position.shape[0]
        dist_obst = torch.zeros(batch_size).to(self.device)
        for i in range(len(self.x_obst)):
            dist_i = -1.0 + (torch.linalg.norm(position - self.x_obst[i], dim=1) / (self.r_obst[i] + self.margin)).view(
                -1)
            dist_obst = dist_obst + dist_i * (dist_i < 0)
        return dist_obst.view(-1)

    def reward_state_action(self, state, action):
        '''
            计算奖励函数
        '''
        next_state = self.forward_simulate(state, action)
        if self.order == 1:
            position_1 = state
            d_goal = (self.dist_position(state)).view(-1)
        else:
            d_goal_1 = torch.linalg.norm(state, dim=-1)
            position_1 = state[:, :self.dim]
            d_goal = d_goal_1

        # 障碍物惩罚
        d_obst_1 = 1.0 * (self.dist_collision(position_1)).view(-1)
        # 归一化障碍物距离
        d_obst = (d_obst_1 / 0.1).abs()
        r_obst = -1 * d_obst

        # 动作惩罚 (L2 Norm)
        d_action = torch.linalg.norm(action, dim=-1)
        # 直接使用线性惩罚，不使用指数，使梯度更平滑
        r_action = -1 * d_action

        # 目标距离惩罚 (Quadratic)
        # 使用平方惩罚引导机器人加速靠近
        r_goal = -1 * (d_goal / 0.1).abs()

        # 总奖励 (加权)
        r_total = (r_goal * self.w_goal + r_obst * self.w_obst + r_action * self.w_action)

        # 返回 r_total 和分项 (为了兼容接口)
        r_all = torch.cat((r_goal.view(-1, 1), r_action.view(-1, 1), r_obst.view(-1, 1)), dim=1)
        return r_total, r_all