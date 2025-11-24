import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import deque
from config import GeneralConfig, DRLConfig
from models import HierarchicalAgentSystem
from environment import TradingEnvironment

# --- REPLAY BUFFER ---
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, actions, reward, next_state, done):
        self.buffer.append((state, actions, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, actions, reward, next_state, done = zip(*batch)
        return (
            torch.tensor(np.array(state), dtype=torch.float32),
            torch.tensor(np.array(actions), dtype=torch.long),
            torch.tensor(np.array(reward), dtype=torch.float32),
            torch.tensor(np.array(next_state), dtype=torch.float32),
            torch.tensor(np.array(done), dtype=torch.float32)
        )
    
    def __len__(self):
        return len(self.buffer)

# --- MAIN TRAINING FUNCTION ---
def train():
    print(f"Initializing T4 Optimized Training on {GeneralConfig.DEVICE}")
    
    env = TradingEnvironment()
    agents = HierarchicalAgentSystem().to(GeneralConfig.DEVICE)
    buffer = ReplayBuffer(DRLConfig.BUFFER_SIZE)
    
    # Joint Optimizer
    params = list(agents.manager.parameters()) + \
             list(agents.hunter.parameters()) + \
             list(agents.steward.parameters())
             
    optimizer = optim.Adam(params, lr=DRLConfig.LEARNING_RATE)
    scaler = torch.cuda.amp.GradScaler()
    
    epsilon = DRLConfig.EPS_START
    total_rewards = []
    equity_curve = []
    
    print("Starting Training Loop...")
    
    for episode in range(GeneralConfig.TOTAL_EPISODES):
        state = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # 1. Select Actions
            if random.random() < epsilon:
                m_act = random.randint(0, 1)
                h_act = random.randint(0, 1)
                s_act = random.randint(0, 1)
            else:
                with torch.no_grad():
                    state_t = torch.FloatTensor(state).unsqueeze(0).to(GeneralConfig.DEVICE)
                    m_q = agents.manager(state_t)
                    m_act = m_q.argmax().item()
                    
                    h_act = 0
                    if m_act == 1: # Risk On
                        h_q = agents.hunter(state_t)
                        h_act = h_q.argmax().item()
                    
                    s_q = agents.steward(state_t)
                    s_act = s_q.argmax().item()

            # 2. Step Environment
            next_state, reward, done, info = env.step(m_act, h_act, s_act)
            buffer.push(state, [m_act, h_act, s_act], reward, next_state, done)
            state = next_state
            episode_reward += reward
            
            # 3. Training Step
            if len(buffer) > DRLConfig.BATCH_SIZE:
                states, actions, rewards, next_states, dones = buffer.sample(DRLConfig.BATCH_SIZE)
                
                states = states.to(GeneralConfig.DEVICE)
                act_m = actions[:, 0].to(GeneralConfig.DEVICE)
                act_h = actions[:, 1].to(GeneralConfig.DEVICE)
                act_s = actions[:, 2].to(GeneralConfig.DEVICE)
                rewards = rewards.to(GeneralConfig.DEVICE)
                next_states = next_states.to(GeneralConfig.DEVICE)
                dones = dones.to(GeneralConfig.DEVICE)
                
                with torch.cuda.amp.autocast():
                    # Manager Loss
                    curr_m_q = agents.manager(states).gather(1, act_m.unsqueeze(1)).squeeze(1)
                    next_m_q = agents.manager_target(next_states).max(1)[0]
                    target_m = rewards + (1 - dones) * DRLConfig.GAMMA * next_m_q
                    loss_m = F.smooth_l1_loss(curr_m_q, target_m.detach())
                    
                    # Hunter Loss
                    curr_h_q = agents.hunter(states).gather(1, act_h.unsqueeze(1)).squeeze(1)
                    next_h_q = agents.hunter_target(next_states).max(1)[0]
                    target_h = rewards + (1 - dones) * DRLConfig.GAMMA * next_h_q
                    loss_h = F.smooth_l1_loss(curr_h_q, target_h.detach())
                    
                    # Steward Loss
                    curr_s_q = agents.steward(states).gather(1, act_s.unsqueeze(1)).squeeze(1)
                    next_s_q = agents.steward_target(next_states).max(1)[0]
                    target_s = rewards + (1 - dones) * DRLConfig.GAMMA * next_s_q
                    loss_s = F.smooth_l1_loss(curr_s_q, target_s.detach())
                    
                    total_loss = (loss_m + loss_h + loss_s) / DRLConfig.ACCUMULATION_STEPS

                scaler.scale(total_loss).backward()
                
                if env.current_step % DRLConfig.ACCUMULATION_STEPS == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
        
        epsilon = max(DRLConfig.EPS_END, epsilon * DRLConfig.EPS_DECAY)
        
        if episode % (DRLConfig.TARGET_UPDATE_FREQ // 100) == 0:
            agents._sync_weights()
            
        total_rewards.append(episode_reward)
        equity_curve.append(env.balance)
        
        if episode % GeneralConfig.LOG_INTERVAL_EPISODES == 0:
            print(f"Ep {episode} | Reward: {episode_reward:.2f} | Eq: ${env.balance:.0f} | Eps: {epsilon:.3f}")

    print("Training Complete. Saving Model...")
    torch.save(agents.manager.state_dict(), "manager.pth")
    torch.save(agents.hunter.state_dict(), "hunter.pth")
    torch.save(agents.steward.state_dict(), "steward.pth")
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(total_rewards)
    plt.title("Cumulative Reward")
    plt.subplot(1, 2, 2)
    plt.plot(equity_curve)
    plt.title("Equity Curve")
    plt.savefig("training_results.png")
    print("Results saved to training_results.png")

if __name__ == "__main__":
    train()
