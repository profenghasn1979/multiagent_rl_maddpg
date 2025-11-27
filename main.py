"""
MADDPG Training Loop for simple_adversary_v3 Environment
- Initializes PettingZoo environment
- Creates agents and replay buffer
- Implements training loop with mini-batch updates
"""

import numpy as np
import torch
import warnings
warnings.filterwarnings('ignore')
from pettingzoo.mpe import simple_adversary_v3
from maddpg import MADDPGAgent, ReplayBuffer


def make_env():
    """Create the simple_adversary_v3 environment."""
    env = simple_adversary_v3.env(render_mode=None)
    return env


def get_env_specs(env):
    """Extract observation and action specifications from environment."""
    env.reset()
    agent_specs = {}
    
    # Collect all agents' specs by stepping through agent selection
    agents_list = list(env.agents)
    
    for agent_id in agents_list:
        # In agent-by-agent API, set agent_selection to get that agent's data
        env.agent_selection = agent_id
        obs_tuple = env.last()
        obs = obs_tuple[0]
        obs_size = len(obs)
        action_size = env.action_space(agent_id).n
        agent_specs[agent_id] = (obs_size, action_size)
    
    return agent_specs, agents_list


def train(num_episodes=2000, batch_size=32, update_frequency=10):
    """Train MADDPG agents on simple_adversary_v3 environment."""
    # Initialize environment
    env = make_env()
    agent_specs, agents_list = get_env_specs(env)
    
    # Calculate total observation and action sizes (for centralized critic)
    total_obs_size = sum(obs_size for obs_size, _ in agent_specs.values())
    total_action_size = len(agents_list)
    
    print(f"Environment: simple_adversary_v3")
    print(f"Agents: {agents_list}")
    print(f"Total Obs Size: {total_obs_size}, Total Action Size: {total_action_size}")
    print(f"Starting training for {num_episodes} episodes...\n")
    
    # Create MADDPG agents
    maddpg_agents = {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")
    
    for agent_id, (obs_size, action_size) in agent_specs.items():
        maddpg_agents[agent_id] = MADDPGAgent(
            agent_id=agent_id,
            obs_size=obs_size,
            action_size=action_size,
            num_agents=len(agents_list),
            total_obs_size=total_obs_size,
            total_action_size=total_action_size,
            lr_actor=1e-4,
            lr_critic=1e-3,
            tau=0.01,
            gamma=0.95,
            device=device
        )
    
    # Initialize replay buffer
    replay_buffer = ReplayBuffer(max_size=1e6)
    
    # Training loop
    episode_rewards = {agent_id: [] for agent_id in agents_list}
    total_steps = 0
    
    for episode in range(num_episodes):
        env.reset()
        episode_reward = {agent_id: 0.0 for agent_id in agents_list}
        
        # Run episode until all agents are done
        while env.agents:
            # Collect current observations and select actions
            obs_dict = {}
            actions_dict = {}
            
            for agent_id in agents_list:
                if agent_id in env.agents:
                    # IMPORTANT: Set agent_selection BEFORE calling env.last()
                    env.agent_selection = agent_id
                    obs_tuple = env.last()
                    obs = obs_tuple[0]
                    obs_dict[agent_id] = obs
                    action = maddpg_agents[agent_id].act(obs, training=True)
                    actions_dict[agent_id] = action
            
            # Step environment agent by agent
            for agent_id in agents_list:
                if agent_id in env.agents:
                    env.agent_selection = agent_id
                    # Pass None if agent is done, otherwise pass the action
                    action = actions_dict.get(agent_id, None)
                    if env.terminations.get(agent_id, False) or env.truncations.get(agent_id, False):
                        action = None
                    env.step(action)
            
            # Collect rewards and next observations
            rewards_dict = {}
            next_obs_dict = {}
            dones_dict = {}
            
            for agent_id in agents_list:
                reward = env.rewards.get(agent_id, 0.0)
                done = env.terminations.get(agent_id, False) or env.truncations.get(agent_id, False)
                rewards_dict[agent_id] = reward
                dones_dict[agent_id] = done
                episode_reward[agent_id] += reward
                
                # Get next observation only if agent is still active
                if agent_id in env.agents:
                    env.agent_selection = agent_id
                    obs_tuple = env.last()
                    next_obs_dict[agent_id] = obs_tuple[0]
                else:
                    # Use current obs as placeholder for done agents (won't be used in training)
                    next_obs_dict[agent_id] = obs_dict[agent_id]
            
            # Store transition in replay buffer
            replay_buffer.add(obs_dict, actions_dict, rewards_dict, next_obs_dict, dones_dict)
            
            # Update agents if replay buffer has enough samples
            if len(replay_buffer) >= batch_size and total_steps % update_frequency == 0:
                batch = replay_buffer.sample(batch_size)
                
                # Update each agent
                for agent_id in agents_list:
                    maddpg_agents[agent_id].update(batch, list(maddpg_agents.values()))
            
            total_steps += 1
        
        # Store episode rewards
        for agent_id in agents_list:
            episode_rewards[agent_id].append(episode_reward[agent_id])
        
        # Print progress every 100 episodes
        if (episode + 1) % 100 == 0:
            avg_rewards = {
                agent_id: np.mean(episode_rewards[agent_id][-100:])
                for agent_id in agents_list
            }
            print(f"Episode {episode + 1}/{num_episodes}")
            for agent_id, avg_reward in avg_rewards.items():
                print(f"  {agent_id}: {avg_reward:.4f}")
            print()
    
    env.close()
    print("Training completed!")
    
    return maddpg_agents, episode_rewards


def evaluate(trained_agents, num_episodes=10, render=False):
    """Evaluate trained agents without exploration."""
    env = make_env()
    if render:
        env = simple_adversary_v3.env(render_mode="human")
    
    _, agents_list = get_env_specs(env)
    eval_rewards = {agent_id: [] for agent_id in agents_list}
    
    for _ in range(num_episodes):
        env.reset()
        episode_reward = {agent_id: 0.0 for agent_id in agents_list}
        
        while env.agents:
            # Collect observations and select actions
            obs_dict = {}
            actions_dict = {}
            
            for agent_id in agents_list:
                if agent_id in env.agents:
                    env.agent_selection = agent_id
                    obs_tuple = env.last()
                    obs = obs_tuple[0]
                    obs_dict[agent_id] = obs
                    action = trained_agents[agent_id].act(obs, training=False)
                    actions_dict[agent_id] = action
            
            # Step environment
            for agent_id in agents_list:
                if agent_id in env.agents:
                    env.agent_selection = agent_id
                    action = actions_dict.get(agent_id, None)
                    if env.terminations.get(agent_id, False) or env.truncations.get(agent_id, False):
                        action = None
                    env.step(action)
            
            # Collect rewards
            for agent_id in agents_list:
                reward = env.rewards.get(agent_id, 0.0)
                episode_reward[agent_id] += reward
        
        # Store episode rewards
        for agent_id in agents_list:
            eval_rewards[agent_id].append(episode_reward[agent_id])
    
    env.close()
    
    print("\nEvaluation Results (no exploration):")
    for agent_id in agents_list:
        avg_reward = np.mean(eval_rewards[agent_id])
        print(f"  {agent_id}: {avg_reward:.4f}")


if __name__ == "__main__":
    # Train agents
    trained_agents, episode_rewards = train(num_episodes=200, batch_size=32, update_frequency=10)
    
    # Evaluate trained agents
    evaluate(trained_agents, num_episodes=10, render=False)
