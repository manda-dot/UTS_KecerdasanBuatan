# dqn_train.py
import os
import random
import numpy as np
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from rocket_env import SimpleRocketEnv


# -------------------------
# Q-Network (PyTorch)
# -------------------------
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.model(x)


# -------------------------
# Replay Buffer
# -------------------------
class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.array(state, copy=False),
            int(action),
            float(reward),
            np.array(next_state, copy=False),
            float(done)
        ))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = map(np.array, zip(*batch))

        states_t = torch.FloatTensor(states)
        actions_t = torch.LongTensor(actions)
        rewards_t = torch.FloatTensor(rewards)
        next_states_t = torch.FloatTensor(next_states)
        dones_t = torch.FloatTensor(dones)

        return states_t, actions_t, rewards_t, next_states_t, dones_t

    def __len__(self):
        return len(self.buffer)


# -------------------------
# DQN Agent (manual)
# -------------------------
class DQNAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        gamma=0.99,
        lr=1e-3,
        batch_size=64,
        replay_capacity=50000,
        device=None
    ):
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.gamma = gamma
        self.batch_size = batch_size
        self.action_dim = action_dim

        self.policy_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(capacity=replay_capacity)

        self.epsilon_start = 1.0
        self.epsilon_end = 0.05
        self.epsilon_decay = 30000.0
        self.global_step = 0

    def select_action(self, state):
        epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                  np.exp(-1.0 * self.global_step / self.epsilon_decay)
        self.global_step += 1

        if random.random() < epsilon:
            return random.randint(0, self.action_dim - 1)
        else:
            with torch.no_grad():
                s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_vals = self.policy_net(s)
                return int(q_vals.argmax(dim=1).item())

    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        states, next_states = states.to(self.device), next_states.to(self.device)
        actions, rewards, dones = actions.to(self.device), rewards.to(self.device), dones.to(self.device)

        q_values = self.policy_net(states)
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_net(next_states)
            max_next_q, _ = next_q_values.max(dim=1)
            target_q = rewards + self.gamma * (1.0 - dones) * max_next_q

        loss = nn.MSELoss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        return loss.item()

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())


# -------------------------
# Fungsi bantu: Moving Average
# -------------------------
def moving_average(data, window=20):
    if len(data) < window:
        return np.array(data)
    return np.convolve(data, np.ones(window) / window, mode='valid')


# -------------------------
# Training loop
# -------------------------
def train(
    num_episodes=500,
    max_steps_per_episode=800,
    target_update_freq=1000,
    save_every=50,
    model_path="dqn_rocket.pth"
):
    env = SimpleRocketEnv(render_mode=None)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = DQNAgent(state_dim, action_dim, gamma=0.99, lr=1e-3, batch_size=64, replay_capacity=100000)

    total_steps = 0
    rewards_history = []

    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0.0
        done = False
        truncated = False
        step = 0

        while not (done or truncated) and step < max_steps_per_episode:
            action = agent.select_action(state)
            next_state, reward, done, truncated, _ = env.step(action)

            agent.replay_buffer.push(state, action, reward, next_state, float(done))
            agent.train_step()

            state = next_state
            episode_reward += reward
            step += 1
            total_steps += 1

            if total_steps % target_update_freq == 0:
                agent.update_target()

        rewards_history.append(episode_reward)
        avg_last_20 = np.mean(rewards_history[-20:]) if len(rewards_history) >= 1 else episode_reward
        print(f"Ep {episode:03d} | Reward: {episode_reward:7.2f} | Avg20: {avg_last_20:7.2f} | Steps: {step} | GlobalSteps: {total_steps}")

        if episode % save_every == 0:
            torch.save(agent.policy_net.state_dict(), f"{model_path}.ep{episode}")
            print(f"Saved model checkpoint: {model_path}.ep{episode}")

    # final save
    torch.save(agent.policy_net.state_dict(), model_path)
    np.save("rewards_history.npy", np.array(rewards_history))
    env.close()

    print("Training selesai. Model disimpan di:", model_path)

    # -------------------------
    # 🎨 Plot grafik reward
    # -------------------------
    plt.style.use('seaborn-v0_8')
    plt.figure(figsize=(10, 5))
    plt.plot(rewards_history, label="Reward per Episode", alpha=0.6)
    plt.plot(moving_average(rewards_history, 20), label="Moving Average (20)", color="orange", linewidth=2)
    plt.title("Learning Curve - DQN Rocket Simulation")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("learning_curve.png", dpi=300)
    plt.show()

    print("Grafik reward disimpan sebagai 'learning_curve.png' ✅")


# -------------------------
# Run program
# -------------------------
if __name__ == "__main__":
    train(num_episodes=500, target_update_freq=1000)
