import torch
import random

from network import DQN
from dueling_network import DuelingDQN


class DQNAgent:

    def __init__(self, num_actions, learning_rate=1e-4, dueling=False, device=None):
        self.num_actions = num_actions
        if device is None:
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        self.device = device
        if dueling:
            self.online = DuelingDQN(num_actions).to(self.device)
            self.target = DuelingDQN(num_actions).to(self.device)
        else:
            self.online = DQN(num_actions).to(self.device)
            self.target = DQN(num_actions).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(),lr=learning_rate)

    def select_action(self, obs, epsilon):
        if random.random() < epsilon:
            return random.randrange(self.num_actions)
        with torch.no_grad():
            state = torch.as_tensor(obs, dtype=torch.uint8, device=self.device).unsqueeze(0)
            q_values = self.online(state)
            return q_values.argmax(dim=1).item()

    def update_target_network(self):
        self.target.load_state_dict(self.online.state_dict())
    
    def update_dqn(self, batch, gamma, double=False):
        states = batch.states.to(self.device)
        actions = batch.actions.to(self.device)
        rewards = batch.rewards.to(self.device)
        next_states = batch.next_states.to(self.device)
        dones = batch.dones.to(self.device)
    
        q_values = self.online(states).gather(1, actions)

        with torch.no_grad():
            if double:
                next_actions = self.online(next_states).argmax(dim=1, keepdim=True)
                next_q_values = self.target(next_states).gather(1, next_actions)
            else:
                next_q_values = self.target(next_states).max(dim=1, keepdim=True).values

            targets = (rewards + gamma * (~dones) * next_q_values)

        loss = torch.nn.functional.smooth_l1_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()
    
    def save_checkpoint(self, path, step):
        torch.save({
            "step": step,
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict()
        }, path)
        
    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.online.load_state_dict(checkpoint["online"])
        self.target.load_state_dict(checkpoint["target"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        return checkpoint["step"]