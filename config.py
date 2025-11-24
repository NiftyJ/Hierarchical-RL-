import torch
from datetime import datetime, timedelta

class GeneralConfig:
    # Device Selection (T4 Optimization)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Simulation Settings
    TOTAL_EPISODES = 200             # Per user request
    MAX_STEPS_PER_EPISODE = 2000     # Steps (minutes) per episode
    LOG_INTERVAL_EPISODES = 10       
    SYMBOL = 'BTC-USD'               # Real Crypto Data
    
    # Dynamic dates to ensure data availability within Yahoo Finance limits
    END_DATE = datetime.now().strftime('%Y-%m-%d')
    START_DATE = (datetime.now() - timedelta(days=300)).strftime('%Y-%m-%d')
    
    # Timeframe Alignment (Resampling logic placeholders)
    TIME_FREQUENCIES = {
        '1m': 1, '5m': 5, '15m': 15, '1H': 60, '4H': 240, '1D': 1440
    }
    
    INITIAL_EQUITY = 100_000.0
    RISK_PER_TRADE = 0.02            # 2% risk per trade
    
    # Trading Cost Simulation
    COMMISSION = 0.0005              # 0.05% per side
    SLIPPAGE = 0.0002                # Estimated slippage

class ModelConfig:
    # EMAT Architecture
    D_MODEL = 128                    
    N_HEADS = 4                      
    N_LAYERS = 2                     
    DROPOUT_RATE = 0.1               
    SEQUENCE_LENGTH = 60             # Lookback window size
    FEATURE_DIM = 6                  # OHLCV + RSI/Indicator

class DRLConfig:
    GAMMA = 0.99                     # Discount factor
    LEARNING_RATE = 1e-4             
    BATCH_SIZE = 64                  # T4 Friendly
    ACCUMULATION_STEPS = 4           # Effective Batch = 256
    TARGET_UPDATE_FREQ = 500        
    BUFFER_SIZE = 100_000
    MIN_BUFFER_SIZE = 1000
    
    # Epsilon Greedy
    EPS_START = 1.0
    EPS_END = 0.05
    EPS_DECAY = 0.995 # Decay per episode

class RewardConfig:
    # Adaptive Tiered Rewards
    REWARD_SCALING = 1e-4            # Scale PnL for stability
    PENALTY_STOP_LOSS = -100.0       # Normalized penalty
    REWARD_HOLD_BONUS = 0.1          # Reward for Steward holding structure
    MIN_R_THRESHOLD = 5.0            # Below this is penalized
    SUPER_LINEAR_EXPONENT = 2.0      # R^2 for massive wins
