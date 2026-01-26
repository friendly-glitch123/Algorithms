import yfinance as yf
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import MinMaxScaler
from scipy.integrate import odeint

class ArchetypeScanner:
    def __init__(self, symbol, lookback=252): # 252 trading days = 1 year
        self.symbol = symbol
        self.lookback = lookback
        self.scaler = MinMaxScaler()
        self.archetypes = self._build_archetypes(lookback)

    def _build_archetypes(self, n):
        """Generates the Perfect Mathematical Forms."""
        t = np.linspace(0, 10, n)
        forms = {}

        # 1. THE PENDULUM (Mean Reversion)
        # Law: Damped Harmonic Oscillation
        # Use when: Market is chopping/ranging.
        forms['Pendulum'] = np.exp(-0.1 * t) * np.cos(2 * np.pi * t)

        # 2. THE VIRUS (Exponential/Logistic Growth)
        # Law: Logistic Function (S-Curve)
        # Use when: New tech trends (NVDA) or bubbles.
        forms['Virus'] = 1 / (1 + np.exp(-1 * (t - 5)))

        # 3. THE AVALANCHE (Power Law Crash)
        # Law: Inverse Power Law (1/x)
        # Use when: Panic selling / Liquidity crisis.
        # We model the 'tail' of the crash
        forms['Avalanche'] = -1 / (t + 0.5)

        # 4. THE FLUID (Laminar Flow / Momentum)
        # Law: Linear Laminar Flow (Navier-Stokes simplified)
        # Use when: Steady, low-volatility grinding uptrend.
        forms['Fluid'] = t + 0.1 * np.sin(t)

        # 5. THE CHAOS (Lorenz Attractor Z-Axis)
        # Law: Deterministic Chaos
        # Use when: Volatility is exploding (Earnings/Fed).
        def lorenz(state, t_l):
            x, y, z = state
            sigma, rho, beta = 10, 28, 8/3
            return [sigma*(y-x), x*(rho-z)-y, x*y - beta*z]
        
        # Integrate Lorenz over time
        t_lorenz = np.linspace(0, 40, n)
        lorenz_sol = odeint(lorenz, [1.0, 1.0, 1.0], t_lorenz)
        forms['Chaos'] = lorenz_sol[:, 2] # The Z-axis (Convection)

        return forms

    def identify_regime(self):
        # Get Real Market Data
        print(f"--- SCANNING REGIME FOR {self.symbol} ---")
        try:
            df = yf.Ticker(self.symbol).history(period="2y")
            data = df['Close'].values[-self.lookback:]
            
            # Normalize Market Data (0 to 1)
            norm_market = self.scaler.fit_transform(data.reshape(-1, 1)).flatten()
            
            results = []
            
            for name, curve in self.archetypes.items():
                # Normalize the Archetype
                norm_arch = self.scaler.fit_transform(curve.reshape(-1, 1)).flatten()
                
                # Dynamic Correlation (How well do they dance together?)
                corr, _ = spearmanr(norm_market, norm_arch)
                
                # Trend Matching (Slope Check)
                market_trend = np.polyfit(np.arange(len(norm_market)), norm_market, 1)[0]
                arch_trend = np.polyfit(np.arange(len(norm_arch)), norm_arch, 1)[0]
                trend_match = 1 - abs(market_trend - arch_trend)
                
                # Combined Score
                score = (corr * 0.7) + (trend_match * 0.3)
                
                results.append({
                    "Archetype": name,
                    "Match_Score": score,
                    "Correlation": corr
                })

            # Sort by best fit
            df_res = pd.DataFrame(results).sort_values(by="Match_Score", ascending=False)
            
            # GET THE WINNER
            winner = df_res.iloc[0]
            print(f"\nCURRENT MARKET STATE: {winner['Archetype'].upper()}")
            print(f"CONFIDENCE: {int(winner['Match_Score']*100)}%")
            print("-" * 40)
            
            self.prescribe_strategy(winner['Archetype'])
            
            print("\nFULL DIAGNOSTIC:")
            print(df_res.to_string(index=False))
            
        except Exception as e:
            print(f"Error: {e}")

    def prescribe_strategy(self, regime):
        print("STRATEGY DIRECTIVE:")
        if regime == "Pendulum":
            print(">> MEAN REVERSION. The market is acting like a spring.")
            print(">> Buy at -2 StdDev, Sell at +2 StdDev. Do not trend follow.")
        elif regime == "Virus":
            print(">> TREND FOLLOW. The market is in viral growth mode.")
            print(">> Buy dips. Do not short. The S-Curve is expanding.")
        elif regime == "Avalanche":
            print(">> CASH / SHORT. Gravity is the only force.")
            print(">> Liquidity is evaporating. Catching falling knives will fail.")
        elif regime == "Fluid":
            print(">> MOMENTUM. Low volatility grind.")
            print(">> Use leverage. The flow is smooth (Laminar). Hold Long.")
        elif regime == "Chaos":
            print(">> OPTIONS / STRADDLES. Deterministic Chaos.")
            print(">> Price is unpredictable, but Volatility is guaranteed.")

# --- USE CASE ---
# Change this symbol to test different assets
scanner = ArchetypeScanner("SPY") 
scanner.identify_regime()