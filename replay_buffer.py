import torch
from torch import Tensor
from dataclasses import dataclass
from collections import deque
import random


@dataclass(frozen=True)
class Transition:
    obs: Tensor
    act: int
    reward: float
    next_obs: Tensor
    done: bool


@dataclass(frozen=True)
class Batch:
    states: Tensor
    actions: Tensor
    rewards: Tensor
    next_states: Tensor
    dones: Tensor
    
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def __len__(self):
        return len(self.buffer)
    
    def add(self, transition):
        self.buffer.append(transition)
    
    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        return Batch(
            states=torch.stack([t.obs for t in transitions]),
            actions=torch.tensor([t.act for t in transitions],dtype=torch.long).reshape(-1, 1),
            rewards=torch.tensor([t.reward for t in transitions],dtype=torch.float32).reshape(-1, 1),
            next_states=torch.stack([t.next_obs for t in transitions]),
            dones=torch.tensor([t.done for t in transitions],dtype=torch.bool).reshape(-1, 1)
        )