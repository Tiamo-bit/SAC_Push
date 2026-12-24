import random
import torch
import numpy as np

from datetime import datetime
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

from config import Config
from agents.sac import SAC
from utils.replay_buffer import ReplayBuffer
from envs.push_env import make_env, get_env_info, get_env_state

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(agent, eval_env, episodes):
    ## 统计平均回合奖励、回合末成功率和平均最终距离（米）。
    if episodes <= 0:
        raise ValueError("评估回合数必须大于 0")

    total_reward = 0.0
    success_count = 0
    total_distance = 0.0

    for _ in range(episodes):
        obs, _ = eval_env.reset()
        state = get_env_state(obs)
        episode_reward = 0.0

        while True:
            action = agent.select_action(state, evaluate=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            episode_reward += reward
            if terminated or truncated:
                break
            state = get_env_state(obs)

        total_reward += episode_reward
        if info["is_success"]:
            success_count += 1
        total_distance += np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])

    return {
        "avg_reward": float(total_reward / episodes),
        "success_rate": success_count / episodes,
        "avg_distance": float(total_distance / episodes),
    }


def train():
    config = Config()
    set_seed(config.seed)
    env = make_env()
    eval_env = make_env()
    best_success_rate = -1.0
    state_dim, action_dim = get_env_info(env)
    env.action_space.seed(config.seed)
    sac = SAC(state_dim, action_dim, config)
    replaybuffer = ReplayBuffer(config.buffer_size, state_dim, action_dim, config.device)
    run_name = datetime.now().strftime("sac_%Y%m%d_%H%M%S")
    checkpoint_dir = Path("checkpoints") / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(Path("logs") / run_name))
    print(f"模型目录 {checkpoint_dir} | 日志目录 {writer.log_dir}")
    obs, _ = env.reset(seed=config.seed)
    eval_env.reset(seed=config.seed + 1000)
    state = get_env_state(obs)
    episode = 0 
    episode_reward = 0
    episode_steps = 0
    for step in range(1, config.total_steps + 1):
        if step <= config.start_steps:
            action = env.action_space.sample()
        else:
            action = sac.select_action(state=state, evaluate=False)

        obs, reward, terminated, truncated, info = env.step(action)
        next_state = get_env_state(obs)
        replaybuffer.add(state, action, reward, next_state, terminated)
        state = next_state
        episode_reward += reward
        episode_steps += 1

        if (step > config.update_after) and (len(replaybuffer) >= config.batch_size):
            metrics = sac.update(replaybuffer)
            if step % 100 == 0:
                for key, value in metrics.items():
                    writer.add_scalar(f"Train/{key}", value, step)

        if terminated or truncated:
            episode += 1
            print(
                f"当前回合 {episode} | "
                f"累计奖励 {episode_reward:.3f} | "
                f"回合步数 {episode_steps} | "
                f"是否成功 {bool(info['is_success'])}"
            )
            obs, _ = env.reset()
            state = get_env_state(obs)
            writer.add_scalar("回合累计奖励", episode_reward, episode)
            writer.add_scalar("回合是否成功", float(info["is_success"]), episode)

            episode_reward = 0
            episode_steps = 0

        if step % config.eval_interval == 0:
            eval_metrics = evaluate(sac, eval_env, config.eval_episodes)
            for key, value in eval_metrics.items():
                writer.add_scalar(f"Eval/{key}", value, step)

            success_rate = eval_metrics["success_rate"]
            print(
                f"评估步数 {step} | "
                f"平均累计奖励 {eval_metrics['avg_reward']:.3f} | "
                f"成功率 {success_rate:.1%} | "
                f"平均最终距离 {eval_metrics['avg_distance']:.4f} 米"
            )

            if success_rate > best_success_rate:
                best_success_rate = success_rate
                best_path = checkpoint_dir / "best_model.pth"
                sac.save(best_path, step)
                print(f"最佳模型已更新 | 成功率 {best_success_rate:.1%} | {best_path}")

        if step % config.save_interval == 0:
            checkpoint_path = checkpoint_dir / f"sac_{step}.pth"
            sac.save(checkpoint_path, step)
            print(f"已保存第 {step} 步的模型 | {checkpoint_path}")

    writer.close()
    eval_env.close()
    env.close()


if __name__ == "__main__":
    train()

