import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from modules.actor_critic import ActorCriticRMA
from runner.rollout_storage import RolloutStorageWithCost
from utils import unpad_trajectories

class PPO_RMA:
    actor_critic: ActorCriticRMA
    def __init__(self,
                 actor_critic,            # 演员-评论家网络模型 (包含策略网络和价值网络)
                 depth_encoder,           # 深度图像编码器 (用于视觉感知)
                 depth_encoder_paras,     # 深度编码器参数
                 depth_actor,             # 基于深度的Actor策略 (通常作为学生网络)
                 k_value,                 # 约束拉格朗日乘子 (惩罚系数)，用于安全强化学习中控制代价(cost)越界的惩罚力度
                 num_learning_epochs=1,   # PPO 每次收集完数据后，重复学习这些数据的轮数 (Epochs)
                 num_mini_batches=1,      # 每次学习时，将收集到的数据划分为多少个小批次 (Mini-batches)
                 clip_param=0.2,          # PPO 截断参数 (epsilon)，限制新旧策略更新幅度，防止步子迈太大
                 gamma=0.998,             # 奖励折扣因子 (Discount factor)，越接近1越看重长远未来
                 lam=0.95,                # GAE (广义优势估计) 的平滑参数 lambda，权衡方差和偏差
                 value_loss_coef=1.0,     # 奖励价值网络损失 (Value Loss) 在总损失中的权重
                 cost_value_loss_coef=1.0,# 代价价值网络损失 (Cost Value Loss) 在总损失中的权重
                 cost_viol_loss_coef=1.0, # 代价违规惩罚 (Cost Violation Loss) 在总损失中的权重
                 entropy_coef=0.0,        # 策略熵惩罚权重，用于鼓励网络多探索不同的动作 (Exploration)
                 learning_rate=1e-3,      # 初始学习率
                 max_grad_norm=1.0,       # 梯度裁剪阈值，防止梯度爆炸
                 use_clipped_value_loss=True, # 是否对价值网络(Critic)也使用截断(Clip)更新机制
                 schedule="fixed",        # 学习率调度策略 (fixed:固定, adaptive:基于KL散度自适应调节)
                 desired_kl=0.01,         # 目标 KL 散度，仅在 schedule='adaptive' 时生效，用于动态调整学习率
                 device='cpu',            # 运行设备 (cpu 或 cuda)
                 dagger_update_freq=20,   # DAgger (一种模仿学习算法) 的更新频率
                 priv_reg_coef_schedual = [0, 0, 0], # 特权信息正则化系数的调度计划
                 **kwargs
                 ):
        
        self.device = device
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate

        # PPO 核心组件初始化
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # 数据缓冲区 (Buffer)，后续调用 init_storage 初始化
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate) # Adam 优化器

        # 检查是否开启模仿学习 (RMA 的核心：学生网络模仿包含特权信息的教师网络)
        if hasattr(self.actor_critic, 'imitation_learning_loss') and self.actor_critic.imi_flag:
            self.imi_flag = True
            print('running with imi loss on')
        else:
            self.imi_flag = False
            print('running with imi loss off')

        self.imi_weight = 1 # 模仿学习损失的权重

        # 初始化单步过渡数据结构，用于暂存 (s, a, r, v, cost) 等信息
        self.transition = RolloutStorageWithCost.Transition()

        # 保存 PPO 超参数
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.cost_value_loss_coef = cost_value_loss_coef
        self.cost_viol_loss_coef = cost_viol_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.k_value = k_value

        self.substeps = 1

    # 初始化经验回放区 (Buffer)，包含了代价(Cost)相关的维度
    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape,cost_shape,cost_d_values):
        self.storage = RolloutStorageWithCost(num_envs, num_transitions_per_env, actor_obs_shape,  critic_obs_shape, action_shape,cost_shape,cost_d_values,self.device)

    def test_mode(self):
        self.actor_critic.test() # 切换到评估模式 (禁用 Dropout 等)
    
    def train_mode(self):
        self.actor_critic.train() # 切换到训练模式

    def set_imi_flag(self,flag):
        self.imi_flag = flag
        if self.imi_flag:
            print("runing with imitation")
        else:
            print("runing without imitation")
    
    def set_imi_weight(self,value):
        self.imi_weight = value

    # 动作采样函数：根据当前状态观测给出动作，用于与环境交互收集数据
    def act(self, obs, critic_obs, info):
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        
        # 记录不含梯度的各个变量到 transition 结构中
        self.transition.actions = self.actor_critic.act(obs).detach() # Actor 采样动作
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach() # Critic 评估当前状态的奖励价值
        self.transition.cost_values = self.actor_critic.evaluate_cost(critic_obs).detach() # Critic 评估当前状态的代价(危险)价值
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach() # 动作的对数概率
        self.transition.action_mean = self.actor_critic.action_mean.detach() # 动作分布均值
        self.transition.action_sigma = self.actor_critic.action_std.detach() # 动作分布标准差
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs

        return self.transition.actions
    
    # 步进处理函数：执行动作后，接收环境反馈，存入 Buffer
    def process_env_step(self, rewards, costs, dones, infos):
        self.transition.rewards = rewards.clone()
        self.transition.costs = costs.clone() # 安全约束的代价惩罚
        self.transition.dones = dones
        
        # 处理回合超时(time_outs)的情况：由于时间到了而结束，并非因为失败。需要加上对未来价值的预估 (Bootstrapping)
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)
            self.transition.costs += self.gamma * (self.transition.costs * infos['time_outs'].unsqueeze(1).to(self.device))
        
        # 将这一步的数据存入 Buffer，并清空临时变量
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones) # 如果回合结束，重置 RNN 的隐藏状态
    
    # 计算奖励回报 (Returns) 和 GAE 优势函数 (Advantages)
    def compute_returns(self, last_critic_obs):
        last_values= self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    # 计算代价(Cost)相关的回报和优势函数
    def compute_cost_returns(self, obs):
        last_cost_values = self.actor_critic.evaluate_cost(obs).detach()
        self.storage.compute_cost_returns(last_cost_values,self.gamma,self.lam)

    # 计算 Actor 网络的代理损失 (Surrogate Loss)，即 PPO 经典的 Clip 公式
    def compute_surrogate_loss(self,actions_log_prob_batch,old_actions_log_prob_batch,advantages_batch):
        # ratio: 新策略动作概率 / 旧策略动作概率
        ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
        surrogate = -torch.squeeze(advantages_batch) * ratio
        # clip 操作：防止策略更新幅度过大
        surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
        return surrogate_loss
    
    # 计算 Cost (代价) 的代理损失
    def compute_cost_surrogate_loss(self,actions_log_prob_batch,old_actions_log_prob_batch,cost_advantages_batch):
        ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
        surrogate = cost_advantages_batch*ratio.view(-1,1)
        surrogate_clipped = cost_advantages_batch*torch.clamp(ratio.view(-1,1), 1.0 - self.clip_param, 1.0 + self.clip_param)
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean(0)
        return surrogate_loss
    
    # 计算 Critic 网络的价值损失 (MSE 均方误差)
    def compute_value_loss(self,target_values_batch,value_batch,returns_batch):
        if self.use_clipped_value_loss:
            # PPO 技巧：对 Value 网络的预测也进行截断，防止单次更新过度拟合当前批次数据
            value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param, self.clip_param)
            value_losses = (value_batch - returns_batch).pow(2)
            value_losses_clipped = (value_clipped - returns_batch).pow(2)
            value_loss = torch.max(value_losses, value_losses_clipped).mean()
        else:
            value_loss = (returns_batch - value_batch).pow(2).mean()
        return value_loss
    
    # 动态更新 K 值 (类似拉格朗日乘子，如果违规严重，K值会呈指数增加，加大违规惩罚)
    def update_k_value(self,i):
        self.k_value = torch.min(torch.ones_like(self.k_value),self.k_value*(1.0004**i))
        return self.k_value
    
    # 计算代价违规总损失
    def compute_viol(self,actions_log_prob_batch,old_actions_log_prob_batch,cost_advantages_batch,cost_volation_batch):
        # 1. 计算 Cost 的代理损失 (策略层面倾向于减小Cost)
        cost_surrogate_loss = self.compute_cost_surrogate_loss(actions_log_prob_batch, old_actions_log_prob_batch, cost_advantages_batch)
        # 2. 计算实际超出阈值的违规量
        cost_volation_loss = cost_volation_batch.mean()
        # 3. 结合两者，乘以 K 值 (利用 ReLU 保证只有超标时才计算惩罚)
        cost_loss = torch.sum(self.k_value*F.relu(cost_surrogate_loss + cost_volation_loss))
        return cost_loss

    # 核心训练方法：利用 Buffer 中的数据更新神经网络参数
    def update(self):
        mean_value_loss = 0
        mean_cost_value_loss = 0
        mean_viol_loss = 0
        mean_surrogate_loss = 0
        mean_imitation_loss = 0
        obs_batch_max = -math.inf
        obs_batch_min = math.inf
        
        # 创建数据生成器 (将 Buffer 里的数据分为 num_mini_batches 块，循环 num_learning_epochs 次)
        if self.actor_critic.is_recurrent:
            generator = self.storage.reccurent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
            
        for obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
            old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch, target_cost_values_batch,cost_advantages_batch,cost_returns_batch,cost_violation_batch in generator:
                
                # 重新用当前的最新网络评估旧观测值，获取新的概率分布和价值预估
                self.actor_critic.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0]) 
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                value_batch = self.actor_critic.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
                cost_value_batch = self.actor_critic.evaluate_cost(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std
                entropy_batch = self.actor_critic.entropy
                
                # KL 散度自适应学习率调整机制
                if self.desired_kl != None and self.schedule == 'adaptive':
                    with torch.inference_mode():
                        # 计算新旧分布的 KL 散度
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                        kl_mean = torch.mean(kl)

                        # 如果策略更新过于激进 (KL太大)，降低学习率；如果太保守 (KL太小)，提高学习率
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        
                        for param_group in self.optimizer.param_groups:
                            param_group['lr'] = self.learning_rate

                # 计算各项 Loss
                surrogate_loss = self.compute_surrogate_loss(actions_log_prob_batch, old_actions_log_prob_batch, advantages_batch)
                viol_loss = self.compute_viol(actions_log_prob_batch, old_actions_log_prob_batch, cost_advantages_batch, cost_violation_batch)
                value_loss = self.compute_value_loss(target_values_batch, value_batch, returns_batch)
                cost_value_loss = self.compute_value_loss(target_cost_values_batch, cost_value_batch, cost_returns_batch)
                entropy_loss = - self.entropy_coef * entropy_batch.mean()

                # 组合总 Loss (代理损失 + 代价违规惩罚 + 奖励价值评估偏差 + 代价价值评估偏差 + 探索熵)
                main_loss = surrogate_loss + self.cost_viol_loss_coef * viol_loss 
                combine_value_loss = self.cost_value_loss_coef * cost_value_loss + self.value_loss_coef * value_loss

                # 加入 RMA 算法专属的 Imitation Loss (让不带特权信息的学生网络模仿带有特权信息的老师网络)
                if self.imi_flag:
                    imitation_loss = self.actor_critic.imitation_learning_loss(obs_batch,self.imi_weight)
                    loss = main_loss + combine_value_loss + entropy_loss + imitation_loss
                else:
                    loss = main_loss + combine_value_loss + entropy_loss

                # 梯度反向传播及优化
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm) # 梯度裁剪
                self.optimizer.step()

                # 记录 Log 信息
                mean_value_loss += value_loss.item()
                mean_cost_value_loss += cost_value_loss.item()
                mean_viol_loss += viol_loss.item()
                mean_surrogate_loss += surrogate_loss.item()

                current_max = obs_batch.max().item()
                current_min = obs_batch.min().item()
                if current_max > obs_batch_max: obs_batch_max = current_max
                if current_min < obs_batch_min: obs_batch_min = current_min
                if self.imi_flag: mean_imitation_loss += imitation_loss.item()

        # 计算整个 Epoch 下来的平均损失
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_cost_value_loss /= num_updates
        mean_viol_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_imitation_loss /= num_updates

        # 清空 Buffer，准备下一次环境采样
        self.storage.clear()
   
        return mean_value_loss,mean_cost_value_loss,mean_viol_loss,mean_surrogate_loss,mean_imitation_loss,obs_batch_min,obs_batch_max
    
    # 单独用于训练 基于深度相机的学生策略网络 (DAgger 或行为克隆)
    def update_depth_actor(self, actions_student_batch, actions_teacher_batch):
        if self.if_depth:
            # 学生动作与老师动作的 L2 距离 (均方误差)
            depth_actor_loss = (actions_teacher_batch.detach() - actions_student_batch).norm(p=2, dim=1).mean()
            self.depth_actor_optimizer.zero_grad()
            depth_actor_loss.backward()
            nn.utils.clip_grad_norm_(self.depth_actor.parameters(), self.max_grad_norm)
            self.depth_actor_optimizer.step()
            return depth_actor_loss.item()