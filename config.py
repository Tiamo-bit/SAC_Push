from dataclasses import dataclass
import torch

@dataclass
class Config:
    hidden_dim:int = 256
    actor_lr:float = 3e-4
    critic_lr:float = 3e-4
    alpha_lr:float = 3e-4

    gamma:float = 0.99
    tau:float = 0.005
    initial_alpha:float = 0.2
    automatic_entropy_tuning:bool = True

    buffer_size:int = 1_000_000
    batch_size:int = 256
    total_steps: int = 500_000
    start_steps: int = 10_000
    update_after: int = 1_000
    seed:int = 42

    eval_interval: int = 5_000
    eval_episodes: int = 10
    save_interval: int = 10_000

    device:torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
