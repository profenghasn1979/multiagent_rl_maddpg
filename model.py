"""
Actor-Critic Networks for MADDPG Algorithm
- Actor: Local policy network (takes only agent's observation)
- Critic: Centralized Q-network (takes all agents' states and actions)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Actor(nn.Module):
    """
    Actor Network: Maps agent's local observation to action probabilities.
    
    Input: Local observation (obs_size)
    Output: Action logits (action_size)
    
    This network is used for DECENTRALIZED EXECUTION - each agent uses only its own observation.
    """
    
    def __init__(self, obs_size, action_size, hidden_dim=64):
        """
        Args:
            obs_size (int): Dimension of local observation
            action_size (int): Dimension of action space
            hidden_dim (int): Hidden layer dimension
        """
        super(Actor, self).__init__()
        self.obs_size = obs_size
        self.action_size = action_size
        
        # Neural network layers
        self.fc1 = nn.Linear(obs_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_size)
        
    def forward(self, obs):
        """
        Forward pass through actor network.
        
        Args:
            obs (torch.Tensor): Local observation [batch_size, obs_size]
            
        Returns:
            torch.Tensor: Action logits [batch_size, action_size]
        """
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        action_logits = self.fc3(x)
        return action_logits


class Critic(nn.Module):
    """
    Critic Network: Centralized Q-network for value estimation.
    
    Input: Concatenated states and actions from ALL agents
    Output: Q-value estimate (scalar)
    
    This network is used for CENTRALIZED TRAINING - it has access to all agents' info during training.
    This enables agents to learn better value estimates and coordinate implicitly.
    """
    
    def __init__(self, total_obs_size, total_action_size, hidden_dim=64):
        """
        Args:
            total_obs_size (int): Sum of observation sizes of all agents
            total_action_size (int): Sum of action sizes of all agents
            hidden_dim (int): Hidden layer dimension
        """
        super(Critic, self).__init__()
        self.total_obs_size = total_obs_size
        self.total_action_size = total_action_size
        
        # Input: concatenated observations + actions from all agents
        input_size = total_obs_size + total_action_size
        
        # Neural network layers
        self.fc1 = nn.Linear(input_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
    def forward(self, obs_all, actions_all):
        """
        Forward pass through critic network.
        
        Args:
            obs_all (torch.Tensor): Observations from all agents [batch_size, total_obs_size]
            actions_all (torch.Tensor): Actions from all agents [batch_size, total_action_size]
            
        Returns:
            torch.Tensor: Q-value estimate [batch_size, 1]
        """
        # Concatenate observations and actions
        x = torch.cat([obs_all, actions_all], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        q_value = self.fc3(x)
        return q_value
