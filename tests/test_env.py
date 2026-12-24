from envs.push_env import make_env, get_env_info, get_env_state
from agents.sac import SAC
from config import Config 
EPISODES = 10

def test_env(agent,epsiodes=EPISODES):
    env = make_env(render=True)
    state_dim, action_dim = get_env_info(env)
    print(f"State dimension: {state_dim}, Action dimension: {action_dim}")
    successful_episodes = 0
    for episode in range(epsiodes):
        obs, _= env.reset()
        state = get_env_state(obs)
        total_reward = 0
        while True:
            action = agent.select_action(state,evaluate=True)
            obs, reward, terminated, truncated, info = env.step(action)
            state = get_env_state(obs)
            total_reward += reward

            if terminated or truncated:
                break
        sucess = bool(info["is_success"])
        if sucess:
            successful_episodes += 1

        print(f"Episode {episode + 1}: Total Reward: {total_reward}, Success: {sucess}")

    print(f"Successful Episodes: {successful_episodes}, Success Rate: {successful_episodes / epsiodes * 100:.2f}%")

    env.close()

if __name__ == "__main__":
    config = Config()

    env = make_env()
    state_dim, action_dim = get_env_info(env)
    env.close()

    agent = SAC(state_dim, action_dim, config)

    model_path = "checkpoints/sac_20261223_194523/best_model.pth"

    step = agent.load(model_path)

    print(f"成功加载第 {step} 步的模型")

    test_env(agent)











        
        


