import torch
from PPO import PPO_discrete                # 来自 PPO-Discrete-Pytorch/PPO.py :contentReference[oaicite:7]{index=7}
from stin_gym import STINGymEnv

# 1) 环境
env = STINGymEnv()
state_dim  = env.observation_space.shape[0]
action_dim = int(np.prod(env.action_space.nvec))

# 2) 创建 PPO Agent
ppo = PPO(
    state_dim=state_dim,
    action_dim=action_dim,
    lr=1e-4,
    gamma=0.99,
    K_epochs=4,
    eps_clip=0.2
)