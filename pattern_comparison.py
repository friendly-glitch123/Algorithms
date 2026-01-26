import yfinance as yf
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, entropy
from sklearn.preprocessing import MinMaxScaler

# Data Generator

class UniversalDataGenerator:
    def __init__(self, symbols, lookback=180):
        self.symbols = symbols
        self.lookback = lookback
        self.scaler = MinMaxScaler()

    def get_fib_time_pulse(self, prices):
        pivots = np.where((prices[1:-1] > prices[:-2]) & (prices[1:-1] > prices[2:]))[0]
        if len(pivots) == 0: return 5
        last_pivot_idx = pivots[-1]
        days_since = len(prices) - last_pivot_idx
        fib_seq = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233]
        next_pulse = min([f for f in fib_seq if f > days_since], default=144)
        return int(next_pulse - days_since)

    def get_physics_metrics(self, prices, volumes):
        norm_p = self.scaler.fit_transform(prices.reshape(-1, 1)).flatten()
        hist, _ = np.histogram(norm_p, bins=10, density=True)
        order = 1 - (entropy(hist + 1e-9) / np.log(10))
        inertia = 1 - np.std(np.diff(np.diff(norm_p)))
        m_rev = 1 - (np.abs(prices[-1] - np.mean(prices)) / (np.std(prices) * 3 + 1e-9))
        fog = 0.5
        if np.mean(volumes) > 0:
            p_vol = np.std(np.diff(prices)) * np.std(np.diff(volumes))
            fog = np.clip(p_vol / (np.mean(prices)*1e-6 + 1e-9), 0, 1)
        rounded = np.round(prices, 1)
        _, counts = np.unique(rounded, return_counts=True)
        counts = sorted(counts, reverse=True)
        gravity = 0.5
        if len(counts) > 2:
            ranks = np.arange(1, len(counts) + 1)
            slope, _ = np.polyfit(np.log(ranks), np.log(counts), 1)
            gravity = 1 - min(1, abs(slope + 1))
        return float(order), float(inertia), float(m_rev), float(fog), float(gravity)

    def get_growth_score(self, prices):
        phi = (1 + 5**0.5) / 2
        growth = 1 - np.mean(np.abs(((np.diff(prices)/prices[:-1]) * 100) % phi) / phi)
        return float(np.clip(growth, 0, 1))

    def seed_hunt(self, prices, seed_range=(12000, 13000)):
        norm_p = self.scaler.fit_transform(prices.reshape(-1, 1)).flatten()
        best_corr = -1
        best_seed = 0
        for s in range(seed_range[0], seed_range[1]):
            np.random.seed(s)
            walk = np.cumsum(np.random.standard_normal(len(norm_p)))
            norm_walk = self.scaler.fit_transform(walk.reshape(-1, 1)).flatten()
            corr, _ = spearmanr(norm_p, norm_walk)
            if corr > best_corr:
                best_corr = corr
                best_seed = s
        return float(best_corr), int(best_seed)

    def generate(self):
        data_packet = []
        for sym in self.symbols:
            try:
                df = yf.Ticker(sym).history(period="2y")
                if len(df) < self.lookback: continue
                prices = df['Close'].values[-self.lookback:]
                volumes = df['Volume'].values[-self.lookback:] if 'Volume' in df.columns else np.zeros(len(prices))
                returns = np.diff(prices) / prices[:-1]
                volatility = float(np.std(returns))
                order, inertia, m_rev, fog, gravity = self.get_physics_metrics(prices, volumes)
                growth = self.get_growth_score(prices)
                pulse = self.get_fib_time_pulse(prices)
                sync, seed_id = self.seed_hunt(prices)
                entry = {
                    "Symbol": sym,
                    "Prices": prices,
                    "Volatility": volatility,
                    "Metrics": {
                        "Order": order,
                        "Inertia": inertia,
                        "M_Rev": m_rev,
                        "Fog": fog,
                        "Gravity": gravity,
                        "Growth": growth,
                        "Pulse_In": pulse,
                        "Sync": sync,
                        "Seed_ID": seed_id
                    }
                }
                data_packet.append(entry)
            except Exception as e:
                print(f"Error {sym}: {e}")
        return data_packet

# Simulator

class MarketOracleSimulator:
    def __init__(self, data, mag_conf_weight=1.2):
        self.data = data
        self.scaler = MinMaxScaler()
        self.mag_conf_weight = mag_conf_weight  # how much to skew towards magnitude

    def project_seed_feature(self, seed_id, raw_prices):
        target = self.scaler.fit_transform(np.array(raw_prices).reshape(-1,1)).flatten()
        np.random.seed(seed_id)
        full_walk = np.cumsum(np.random.standard_normal(len(target) + 10))
        best_corr = -1
        window_size = len(target)
        for i in range(len(full_walk) - window_size):
            segment = full_walk[i:i+window_size]
            norm_seg = self.scaler.fit_transform(segment.reshape(-1,1)).flatten()
            corr, _ = spearmanr(target, norm_seg)
            if corr > best_corr:
                best_corr = corr
        return best_corr

    def simulate_prediction(self, raw_prices, feature_corr):
        returns = np.diff(raw_prices) / raw_prices[:-1]
        if len(returns) < 2:
            return 0
        signal = feature_corr * returns[-1] * 100
        return signal

    def run_simulation(self, num_shuffles=10):
        report = []

        for entry in self.data:
            sym = entry['Symbol']
            metrics = entry['Metrics']
            raw_prices = entry['Prices']
            feature_corr = self.project_seed_feature(metrics['Seed_ID'], raw_prices)
            predicted_signal = self.simulate_prediction(raw_prices[:-1], feature_corr)
            actual_return = (raw_prices[-1] - raw_prices[-2]) / raw_prices[-2] * 100
            mag_accuracy = min(abs(predicted_signal) / abs(actual_return), 1.0) if actual_return != 0 else 0

            shuffled_correct = []
            for _ in range(num_shuffles):
                shuffled = np.random.permutation(raw_prices[:-1])
                shuffled_signal = self.simulate_prediction(shuffled, feature_corr)
                shuffled_correct.append(int(np.sign(shuffled_signal) == np.sign(actual_return)))
            shuffled_baseline = round(np.mean(shuffled_correct),3)

            report.append({
                "Symbol": sym,
                "Feature_Corr (%)": round(feature_corr*100,2),
                "Predicted_Signal (%)": round(predicted_signal,2),
                "Actual_Return (%)": round(actual_return,2),
                "Correct_Sign": int(np.sign(predicted_signal) == np.sign(actual_return)),
                "Mag_Accuracy": round(mag_accuracy,3),
                "Shuffled_Baseline": shuffled_baseline
            })

        df = pd.DataFrame(report)
        overall_accuracy = df['Correct_Sign'].mean()
        avg_mag_accuracy = df['Mag_Accuracy'].mean()

        print("\n--- NEXT STEP PREDICTIONS ---")
        for _, row in df.iterrows():
            direction = "UP 🟢" if row["Predicted_Signal (%)"] >= 0 else "DOWN 🔴"
            print(f"{row['Symbol']:10} {direction:6} {row['Predicted_Signal (%)']:.2f}% expected")

        # -------------------------
        # Portfolio calculations
        # -------------------------
        # 1. Long/short allocation based on magnitude × confidence
        df['Score'] = (abs(df['Predicted_Signal (%)']) ** self.mag_conf_weight) * df['Feature_Corr (%)']
        df['Allocation ($)'] = 100 * df['Score'] / df['Score'].sum()

        # 2. Calculate P&L per allocation
        pnl = np.sum(df['Allocation ($)'] * np.sign(df['Predicted_Signal (%)']) * df['Actual_Return (%)'] / 100)

        print(f"\nSimulation Accuracy: {overall_accuracy:.3f}")
        print(f"Average Magnitude Accuracy: {avg_mag_accuracy:.3f}")
        print(f"Shuffled Baseline: {df['Shuffled_Baseline'].mean():.3f}\n")
        print(f"Portfolio P&L if $100 long winners / short losers (skewed by magnitude × confidence): ${pnl:.2f}\n")

        # Show allocation per stock
        allocation_df = df[['Symbol','Predicted_Signal (%)','Feature_Corr (%)','Allocation ($)']]
        print("--- Allocation per stock ---")
        print(allocation_df.to_string(index=False))

        return df.sort_values(by="Score", ascending=False)

# Execution

portfolio = [
    "SPY", "QQQ", "IWM", "^VIX",
    "GC=F", "CL=F", "SI=F",
    "BTC-USD", "ETH-USD", "COIN",
    "AAPL", "NVDA", "TSLA", "MSFT", "AMZN", "GOOGL", "META", "AMD",
    "EURUSD=X", "TLT"
]

# Generate data in memory
gen = UniversalDataGenerator(portfolio)
market_data = gen.generate()

# Run simulation
simulator = MarketOracleSimulator(market_data, mag_conf_weight=1.2)
result_df = simulator.run_simulation()
