"""
MADDPG Agent Implementation with Replay Buffer
- ReplayBuffer: Stores transitions for multi-agent learning
- MADDPGAgent: Actor-Critic agent with centralized training
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
from model import Actor, Critic


class ReplayBuffer:
    """
    Replay Buffer for Multi-Agent Reinforcement Learning.
    
    Stores transitions: (obs, action, reward, next_obs, done) for all agents.
    Samples mini-batches for training.
    """
    
    def __init__(self, max_size=1e6):
        """
        Args:
            max_size (int): Maximum buffer size
        """
        self.max_size = int(max_size)
        self.buffer = deque(maxlen=self.max_size)
    
    def add(self, obs, actions, rewards, next_obs, dones):
        """
        Add a transition step to the buffer.
        
        Args:
            obs (dict): Observations for all agents {agent_id: obs}
            actions (dict): Actions for all agents {agent_id: action}
            rewards (dict): Rewards for all agents {agent_id: reward}
            next_obs (dict): Next observations for all agents {agent_id: next_obs}
            dones (dict): Done flags for all agents {agent_id: done}
        """
        self.buffer.append((obs, actions, rewards, next_obs, dones))
    
    def sample(self, batch_size):
        """
        Sample a mini-batch from the buffer.
        
        Args:
            batch_size (int): Size of mini-batch
            
        Returns:
            tuple: (obs_batch, actions_batch, rewards_batch, next_obs_batch, dones_batch)
                   Each element is a dict of tensors
        """
        batch = random.sample(self.buffer, batch_size)
        
        # Unzip the batch
        obs_list, actions_list, rewards_list, next_obs_list, dones_list = zip(*batch)
        
        # Convert to tensors (batches)
        obs_batch = self._stack_dicts(obs_list)
        actions_batch = self._stack_dicts(actions_list)
        rewards_batch = self._stack_dicts(rewards_list)
        next_obs_batch = self._stack_dicts(next_obs_list)
        dones_batch = self._stack_dicts(dones_list)
        
        return obs_batch, actions_batch, rewards_batch, next_obs_batch, dones_batch
    
    def _stack_dicts(self, dict_list):
        """
        Convert list of dicts to dict of stacked tensors.
        
        Args:
            dict_list (list): List of dictionaries
            
        Returns:
            dict: Dictionary with stacked tensors
        """
        result = {}
        for key in dict_list[0].keys():
            values = [d[key] for d in dict_list]
            tensor = torch.tensor(values, dtype=torch.float32)
            # Ensure actions have shape [batch_size, 1] instead of [batch_size]
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(1)
            result[key] = tensor
        return result
    
    def __len__(self):
        return len(self.buffer)


class MADDPGAgent:
    """
    Multi-Agent DDPG (MADDPG) Agent.
    
    Key Features:
    - Centralized Critic (sees all agents during training)
    - Decentralized Actors (each agent has its own policy)
    - Experience Replay
    - Target Networks for stability
    """
    
    def __init__(self, agent_id, obs_size, action_size, num_agents, 
                 total_obs_size, total_action_size, lr_actor=1e-4, lr_critic=1e-3, 
                 tau=0.01, gamma=0.95, device="cpu"):
        """
        Args:
            agent_id (str): Unique agent identifier
            obs_size (int): Size of this agent's observation
            action_size (int): Size of this agent's action space
            num_agents (int): Total number of agents
            total_obs_size (int): Sum of all agents' observation sizes
            total_action_size (int): Sum of all agents' action sizes
            lr_actor (float): Learning rate for actor
            lr_critic (float): Learning rate for critic
            tau (float): Soft update coefficient (target networks)
            gamma (float): Discount factor
            device (str): "cpu" or "cuda"
        """
        self.agent_id = agent_id
        self.obs_size = obs_size
        self.action_size = action_size
        self.num_agents = num_agents
        self.total_obs_size = total_obs_size
        self.total_action_size = total_action_size
        self.tau = tau
        self.gamma = gamma
        self.device = device
        
        # Actor networks (local and target)
        self.actor = Actor(obs_size, action_size).to(device)
        self.actor_target = Actor(obs_size, action_size).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        
        # Critic networks (local and target)
        self.critic = Critic(total_obs_size, total_action_size).to(device)
        self.critic_target = Critic(total_obs_size, total_action_size).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
    
    def act(self, obs, training=True):
        """
        Select an action based on observation.
        
        Args:
            obs (np.ndarray): Agent's observation
            training (bool): If True, add exploration noise (Gumbel-Softmax)
            
        Returns:
            np.ndarray: Action
        """
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_logits = self.actor(obs_tensor)
        
        if training:
            # Gumbel-Softmax for exploration: adds noise while maintaining differentiability
            # This is better than epsilon-greedy because:
            # 1. Continuous exploration (not binary)
            # 2. Differentiable (can backprop through the sampling)
            # 3. Temperature can be annealed from high (exploration) to low (exploitation)
            action_probs = torch.softmax(action_logits / 0.5, dim=1)  # tau=0.5
        else:
            # Deterministic action (no noise)
            action_probs = torch.softmax(action_logits, dim=1)
        
        action = action_probs.argmax(dim=1).cpu().numpy()[0]
        return action
    
    def update(self, batch, all_agents):
        """
        Update actor and critic networks using a mini-batch.
        
        Args:
            batch (tuple): (obs_batch, actions_batch, rewards_batch, next_obs_batch, dones_batch)
            all_agents (list): List of all MADDPGAgent objects (for centralized critic training)
        """
        obs_batch, actions_batch, rewards_batch, next_obs_batch, dones_batch = batch
        
        obs_all = torch.cat([obs_batch[a.agent_id] for a in all_agents], dim=1).to(self.device)
        actions_all = torch.cat([actions_batch[a.agent_id] for a in all_agents], dim=1).to(self.device)
        next_obs_all = torch.cat([next_obs_batch[a.agent_id] for a in all_agents], dim=1).to(self.device)
        reward = rewards_batch[self.agent_id].to(self.device)
        done = dones_batch[self.agent_id].to(self.device)
        
        obs_self = obs_batch[self.agent_id].to(self.device)
        
        # ============= CRITIC UPDATE =============
        # Compute target Q-value: r + gamma * Q_target(s', a'_target)
        with torch.no_grad():
            # Get next actions from target actors
            next_actions_all = []
            for agent in all_agents:
                next_action_logits = agent.actor_target(next_obs_batch[agent.agent_id].to(self.device))
                next_action_probs = torch.softmax(next_action_logits, dim=1)
                next_actions_all.append(next_action_probs.argmax(dim=1, keepdim=True).float())
            
            next_actions_all = torch.cat(next_actions_all, dim=1)
            
            # Compute target Q-value
            q_target = self.critic_target(next_obs_all, next_actions_all)
            q_target = reward.unsqueeze(1) + self.gamma * q_target * (1 - done.unsqueeze(1))
        
        # Compute current Q-value
        q_current = self.critic(obs_all, actions_all)
        
        # Critic loss: MSE between current and target Q-values
        critic_loss = nn.MSELoss()(q_current, q_target)
        
        # Update critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # ============= ACTOR UPDATE =============
        # Policy gradient: maximize Q(s, a_actor)
        action_logits = self.actor(obs_self)
        action_probs = torch.softmax(action_logits, dim=1)
        actions_pred = action_probs.argmax(dim=1, keepdim=True).float()
        
        # Construct predicted actions for all agents
        actions_pred_all = []
        for agent in all_agents:
            if agent.agent_id == self.agent_id:
                actions_pred_all.append(actions_pred)
            else:
                # Use current actions from batch for other agents
                actions_pred_all.append(actions_batch[agent.agent_id].to(self.device))
        
        actions_pred_all = torch.cat(actions_pred_all, dim=1)
        
        # Actor loss: negative Q-value (we want to maximize Q)
        q_pred = self.critic(obs_all, actions_pred_all)
        actor_loss = -q_pred.mean()
        
        # Update actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # ============= SOFT UPDATE TARGET NETWORKS =============
        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)
    
    def _soft_update(self, local_model, target_model):
        """
        Soft update: target = tau * local + (1 - tau) * target
        
        This prevents target networks from changing too quickly, improving stability.
        
        Args:
            local_model (nn.Module): Local network
            target_model (nn.Module): Target network
        """
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(
                self.tau * local_param.data + (1.0 - self.tau) * target_param.data
            )
