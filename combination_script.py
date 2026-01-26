import yfinance as yf
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, entropy
from sklearn.preprocessing import MinMaxScaler
from scipy.integrate import odeint
import warnings
import requests

# --- FIX: PROXY SPOOFING ---
requests.utils.default_user_agent = lambda: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
# ---------------------------

warnings.filterwarnings("ignore")

# ==========================================
# PART 1: THE SENSORS
# ==========================================

class RegimeSensor:
    def __init__(self, lookback=252):
        self.lookback = lookback
        self.scaler = MinMaxScaler()
        self.archetypes = self._build_archetypes(lookback)

    def _build_archetypes(self, n):
        t = np.linspace(0, 10, n)
        forms = {}
        forms['Pendulum'] = np.exp(-0.1 * t) * np.cos(2 * np.pi * t)
        forms['Fluid'] = t + 0.1 * np.sin(t)
        forms['Avalanche'] = -1 / (t + 0.5)
        return forms

    def scan(self, prices):
        # Safety check: if history is shorter than lookback, adjust lookback
        if len(prices) < self.lookback:
            return "Uncertain", 0.0
            
        norm_market = self.scaler.fit_transform(prices.reshape(-1, 1)).flatten()
        best_score = -1
        best_regime = "Uncertain"
        
        for name, curve in self.archetypes.items():
            norm_arch = self.scaler.fit_transform(curve.reshape(-1, 1)).flatten()
            corr, _ = spearmanr(norm_market, norm_arch)
            if corr > best_score:
                best_score = corr
                best_regime = name
        return best_regime, best_score

class PhysicsSensor:
    def __init__(self):
        self.scaler = MinMaxScaler()

    def scan(self, prices, volumes):
        # 1. Inertia
        norm_p = self.scaler.fit_transform(prices.reshape(-1, 1)).flatten()
        inertia = 1 - np.std(np.diff(np.diff(norm_p)))
        
        # 2. Gravity
        rounded = np.round(prices, 1)
        _, counts = np.unique(rounded, return_counts=True)
        counts = sorted(counts, reverse=True)
        gravity = 0.5
        if len(counts) > 2:
            ranks = np.arange(1, len(counts) + 1)
            slope, _ = np.polyfit(np.log(ranks), np.log(counts), 1)
            gravity = 1 - min(1, abs(slope + 1))

        # 3. Quantum Fog
        if np.mean(volumes) > 0:
            p_vol = np.std(np.diff(prices)) * np.std(np.diff(volumes))
            fog = np.clip(p_vol / (np.mean(prices)*1e-6 + 1e-9), 0, 1)
        else:
            fog = 0.5 
            
        return inertia, gravity, fog

class OracleSensor:
    def __init__(self):
        self.scaler = MinMaxScaler()

    def decode(self, prices, volatility):
        norm_p = self.scaler.fit_transform(prices.reshape(-1, 1)).flatten()
        best_corr = -1
        best_seed = 0
        future_moves = []

        # Scans the active cluster
        for s in range(12000, 13000, 10): 
            np.random.seed(s)
            full_walk = np.cumsum(np.random.standard_normal(len(norm_p) + 5))
            walk_history = full_walk[:len(norm_p)]
            norm_walk = self.scaler.fit_transform(walk_history.reshape(-1, 1)).flatten()
            
            corr, _ = spearmanr(norm_p, norm_walk)
            if corr > best_corr:
                best_corr = corr
                best_seed = s
                
                future_raw = full_walk[len(norm_p):len(norm_p)+3]
                current_raw = full_walk[len(norm_p)-1]
                future_moves = []
                prev = current_raw
                for step in future_raw:
                    delta = (step - prev) / abs(prev) if prev != 0 else 0
                    future_moves.append(delta * volatility * 1.5)
                    prev = step
                    
        return best_corr, best_seed, future_moves

# ==========================================
# PART 2: THE BRAIN
# ==========================================

class MasterBrain:
    def __init__(self, portfolio):
        self.portfolio = portfolio
        self.regime_sensor = RegimeSensor()
        self.physics_sensor = PhysicsSensor()
        self.oracle_sensor = OracleSensor()

    def analyze_market(self):
        print("\n--- INITIALIZING UNIVERSAL MASTER ENGINE ---")
        
        trade_tickets = []

        for sym in self.portfolio:
            try:
                print(f"Scanning {sym}...", end="\r")
                df = yf.Ticker(sym).history(period="2y")
                
                if df.empty: 
                    print(f"Skipping {sym}: No Data (Check Ticker/Conn)")
                    continue
                if len(df) < 252: 
                    print(f"Skipping {sym}: History too short ({len(df)} days)")
                    continue
                
                prices = df['Close'].values
                if 'Volume' in df.columns:
                    volumes = df['Volume'].values
                else:
                    volumes = np.zeros(len(prices))
                
                # --- FIX: CORRECT VOLATILITY CALCULATION ---
                # We need the last 61 points to calculate 60 returns
                subset = prices[-61:]
                returns = np.diff(subset) / subset[:-1]
                volatility = np.std(returns)
                # -------------------------------------------

                # 2. RUN SENSORS
                # Pass recent slice for Regime (last year)
                regime, regime_score = self.regime_sensor.scan(prices[-252:])
                
                # Pass recent slice for Physics (last 6 months)
                inertia, gravity, fog = self.physics_sensor.scan(prices[-120:], volumes[-120:])
                
                # Pass recent slice for Oracle
                sync, seed_id, moves = self.oracle_sensor.decode(prices[-120:], volatility)
                
                if not moves: moves = [0, 0, 0]

                # 3. DECISION MATRIX
                pred_dir = "UP" if moves[0] > 0 else "DOWN"
                magnitude = abs(moves[0] * 100)
                
                # Reynolds Number
                # Calc for last 20 days
                vel_subset = prices[-21:]
                velocity = np.mean(np.diff(vel_subset))
                viscosity = np.std(np.diff(vel_subset))
                
                if viscosity == 0: viscosity = 0.0001 # Prevent Div/0
                
                reynolds = (abs(velocity) * np.mean(vel_subset)) / (viscosity**2)
                flow_state = "Laminar" if reynolds < 2000 else "Turbulent"

                # SCORING
                confidence = 0
                
                # Regime Alignment
                if regime == "Fluid" and pred_dir == "UP": confidence += 30 
                elif regime == "Pendulum" and pred_dir != "UP": confidence += 30
                elif regime == "Avalanche" and pred_dir == "DOWN": confidence += 40
                
                # Physics
                if inertia > 0.8: confidence += 20
                if gravity > 0.5: confidence += 10
                if fog < 0.6: confidence += 10
                
                # Oracle Sync
                if sync > 0.8: confidence += 20
                
                # Flow Danger
                if flow_state == "Turbulent": confidence -= 30
                
                confidence = min(max(confidence, 0), 100)
                
                # Ticket Generation
                action = "WAIT"
                if confidence > 75: action = f"STRONG {pred_dir}"
                elif confidence > 50: action = f"WEAK {pred_dir}"
                
                seed_path = "".join(["↗" if m > 0 else "↘" for m in moves])

                trade_tickets.append({
                    "Symbol": sym,
                    "Action": action,
                    "Conf": f"{int(confidence)}%",
                    "Regime": regime,
                    "Flow": flow_state,
                    "Seed": seed_id,
                    "Path": seed_path,
                    "Mag": f"{magnitude:.2f}%",
                    "Fog": round(fog, 2)
                })
                
            except Exception as e:
                print(f"\nError processing {sym}: {e}")
                continue

        print("\n" + "-" * 60)
        if not trade_tickets:
            return pd.DataFrame()

        return pd.DataFrame(trade_tickets).sort_values(by="Action", ascending=False)

# --- EXECUTION ---
portfolio = [
    "SPY", "QQQ", "IWM",       # Indices
    "GC=F", "CL=F",            # Commodities
    "BTC-USD", "ETH-USD",      # Crypto
    "NVDA", "AAPL", "TSLA",    # Big Tech
    "EURUSD=X", "TLT"          # Macro
]

engine = MasterBrain(portfolio)
results = engine.analyze_market()

if not results.empty:
    print("\n--- MASTER ENGINE TRADE TICKETS ---")
    print(results.to_string(index=False))

    print("\n--- STRATEGIC INTERPRETATION ---")
    # Find best trade
    best_trade = results.iloc[0]
    print(f"TOP PICK: {best_trade['Symbol']} -> {best_trade['Action']}")
    print(f"WHY: Market is in {best_trade['Regime']} mode with {best_trade['Flow']} flow.")
    print(f"ALGO: Seed {best_trade['Seed']} predicts path {best_trade['Path']}")
else:
    print("No valid trade tickets generated.")