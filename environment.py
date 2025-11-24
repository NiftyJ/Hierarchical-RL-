import numpy as np
import pandas as pd
import yfinance as yf
import gym
from gym import spaces
from config import GeneralConfig, RewardConfig

class TradingEnvironment(gym.Env):
    def __init__(self):
        super().__init__()
        self.data = self._fetch_and_process_data()
        self.current_step = 0
        self.balance = GeneralConfig.INITIAL_EQUITY
        self.position = None # None or {'entry': float, 'sl': float, 'size': float, 'max_r': float}
        self.history = []
        
        # Observation space: Lookback window x Features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(GeneralConfig.TIME_FREQUENCIES['1m'], 6), 
            dtype=np.float32
        )
        
    def _fetch_and_process_data(self):
        print(f"Fetching {GeneralConfig.SYMBOL} data from {GeneralConfig.START_DATE} to {GeneralConfig.END_DATE}...")
        try:
            # Auto_adjust=True fixes deprecated argument warning and data quality issues
            df = yf.download(
                GeneralConfig.SYMBOL, 
                start=GeneralConfig.START_DATE, 
                end=GeneralConfig.END_DATE, 
                interval="1h", 
                progress=False,
                auto_adjust=True
            )
            
            # Fix: Handle MultiIndex columns (Price, Symbol) if yfinance returns them
            if isinstance(df.columns, pd.MultiIndex):
                 df.columns = df.columns.get_level_values(0)
            
            if len(df) == 0:
                 raise ValueError("No data fetched.")

        except Exception as e:
            print(f"Error fetching data: {e}. Falling back to period='60d'...")
            df = yf.download(GeneralConfig.SYMBOL, period="60d", interval="1h", progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                 df.columns = df.columns.get_level_values(0)
        
        if len(df) == 0:
            raise ValueError("Data fetch failed completely.")

        # Features
        df['Returns'] = df['Close'].pct_change()
        df['LogVol'] = np.log(df['High'] / df['Low'])
        df['MA_Fast'] = df['Close'].rolling(10).mean()
        df['MA_Slow'] = df['Close'].rolling(50).mean()
        df['Trend'] = (df['MA_Fast'] - df['MA_Slow']) / df['MA_Slow']
        
        # Normalize
        df = (df - df.mean()) / (df.std() + 1e-8)
        df = df.dropna().reset_index(drop=True)
        
        # Ensure columns
        required = ['Open', 'High', 'Low', 'Close', 'Volume', 'Trend']
        return df[required].values.astype(np.float32)

    def reset(self):
        self.balance = GeneralConfig.INITIAL_EQUITY
        self.position = None
        self.current_step = 60 # Warmup
        self.history = []
        return self._get_observation()

    def _get_observation(self):
        # Return lookback window
        end = self.current_step
        start = end - 60
        return self.data[start:end]

    def step(self, manager_action, hunter_action, steward_action):
        current_price = self.data[self.current_step, 3] 
        
        # Logic for Tight Stop Loss (Range of Candle)
        high = self.data[self.current_step, 1]
        low = self.data[self.current_step, 2]
        candle_range = abs(high - low)
        
        reward = 0
        done = False
        info = {'action': 'WAIT'}
        
        # --- LOGIC FLOW ---
        if self.position is None:
            if manager_action == 1: # RISK_ON
                if hunter_action == 1: # FIRE_SNIPE
                    # Tight SL Logic
                    sl_dist = candle_range if candle_range > 0 else 0.001
                    entry_price = current_price
                    sl_price = entry_price - sl_dist
                    
                    risk_amt = self.balance * GeneralConfig.RISK_PER_TRADE
                    pos_size = risk_amt / (sl_dist + 1e-8)
                    
                    self.position = {
                        'entry': entry_price,
                        'sl': sl_price,
                        'size': pos_size,
                        'max_r': 0
                    }
                    info['action'] = 'OPEN_LONG'
        else:
            # In Position
            risk = self.position['entry'] - self.position['sl']
            current_r = (current_price - self.position['entry']) / (risk + 1e-8)
            self.position['max_r'] = max(self.position['max_r'], current_r)
            
            if steward_action == 1: # CLOSE
                reward = self._calculate_reward(current_r)
                self.balance += (current_price - self.position['entry']) * self.position['size']
                self.position = None
                info['action'] = 'CLOSE_SIGNAL'
            
            elif current_price <= self.position['sl']: # SL Hit
                reward = RewardConfig.PENALTY_STOP_LOSS
                self.balance -= (self.position['entry'] - self.position['sl']) * self.position['size']
                self.position = None
                info['action'] = 'STOP_LOSS'
            
            else:
                reward = RewardConfig.REWARD_HOLD_BONUS
                info['action'] = 'HOLD'

        self.current_step += 1
        if self.current_step >= len(self.data) - 1:
            done = True
            
        if self.balance < GeneralConfig.INITIAL_EQUITY * 0.5: # Blow up check
            done = True

        return self._get_observation(), reward, done, info

    def _calculate_reward(self, r_multiple):
        if r_multiple < RewardConfig.MIN_R_THRESHOLD:
            return -5.0 
        elif r_multiple > 20:
            return r_multiple ** RewardConfig.SUPER_LINEAR_EXPONENT
        else:
            return r_multiple
