import torch
import torch.nn as nn
import torch.nn.functional as F
from layers import GatedResidualNetwork, MultiAspectAttention
from config import ModelConfig

class EMATBackbone(nn.Module):
    """
    Enhanced Multi-Aspect Attention Transformer.
    Shared feature extractor for all agents.
    """
    def __init__(self):
        super().__init__()
        self.d_model = ModelConfig.D_MODEL
        
        # Input Embedding
        self.embedding = nn.Linear(ModelConfig.FEATURE_DIM, self.d_model)
        self.pos_encoder = nn.Parameter(torch.zeros(1, ModelConfig.SEQUENCE_LENGTH, self.d_model))
        
        # Transformer Layers
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'attn': MultiAspectAttention(self.d_model, ModelConfig.N_HEADS, ModelConfig.DROPOUT_RATE),
                'grn': GatedResidualNetwork(self.d_model, ModelConfig.DROPOUT_RATE)
            }) for _ in range(ModelConfig.N_LAYERS)
        ])
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        # x shape: [Batch, Seq_Len, Features]
        B, S, F = x.shape
        
        x = self.embedding(x) + self.pos_encoder[:, :S, :]
        
        for layer in self.layers:
            x = layer['attn'](x)
            x = layer['grn'](x)
        
        # Output context vector: [Batch, D_Model]
        context = self.global_pool(x.transpose(1, 2)).squeeze(2)
        return context

class DuelingQNetwork(nn.Module):
    """
    Dueling DQN Head: Separates State Value (V) and Advantage (A).
    """
    def __init__(self, action_dim):
        super().__init__()
        self.backbone = EMATBackbone()
        
        # Value Stream
        self.value_stream = nn.Sequential(
            nn.Linear(ModelConfig.D_MODEL, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Advantage Stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(ModelConfig.D_MODEL, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        features = self.backbone(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Q = V + (A - mean(A))
        qvals = values + (advantages - advantages.mean(dim=1, keepdim=True))
        return qvals

class HierarchicalAgentSystem:
    """
    Container for the 3 Agents.
    """
    def __init__(self):
        # Manager: 2 Actions (Risk Off, Risk On)
        self.manager = DuelingQNetwork(action_dim=2)
        self.manager_target = DuelingQNetwork(action_dim=2)
        
        # Hunter: 2 Actions (Wait, Buy)
        self.hunter = DuelingQNetwork(action_dim=2) 
        self.hunter_target = DuelingQNetwork(action_dim=2)
        
        # Steward: 2 Actions (Hold, Close)
        self.steward = DuelingQNetwork(action_dim=2)
        self.steward_target = DuelingQNetwork(action_dim=2)
        
        self._sync_weights()

    def _sync_weights(self):
        self.manager_target.load_state_dict(self.manager.state_dict())
        self.hunter_target.load_state_dict(self.hunter.state_dict())
        self.steward_target.load_state_dict(self.steward.state_dict())
        
    def to(self, device):
        self.manager.to(device)
        self.manager_target.to(device)
        self.hunter.to(device)
        self.hunter_target.to(device)
        self.steward.to(device)
        self.steward_target.to(device)
        return self
