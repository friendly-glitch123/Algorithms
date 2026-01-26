import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import MinMaxScaler

class MarketOracleSimulator:
    def __init__(self, filename='market_snapshot.json'):
        self.filename = filename
        self.scaler = MinMaxScaler()

    def load_data(self):
        with open(self.filename, 'r') as f:
            self.data = json.load(f)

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
        signal = feature_corr * returns[-1] * 100  # % return prediction
        return signal

    def run_simulation(self, num_shuffles=10, mag_conf_weight=1.0):
        self.load_data()
        report = []

        for entry in self.data:
            sym = entry['Symbol']
            metrics = entry['Metrics']
            raw_prices = entry['Prices']
            
            feature_corr = self.project_seed_feature(metrics['Seed_ID'], raw_prices)
            predicted_signal = self.simulate_prediction(raw_prices[:-1], feature_corr)
            actual_return = (raw_prices[-1] - raw_prices[-2]) / raw_prices[-2] * 100  # %

            mag_accuracy = min(abs(predicted_signal) / abs(actual_return), 1.0) if actual_return != 0 else 0

            # Shuffled baseline
            shuffled_correct = []
            for _ in range(num_shuffles):
                shuffled = np.random.permutation(raw_prices[:-1])
                shuffled_signal = self.simulate_prediction(shuffled, feature_corr)
                shuffled_correct.append(int(np.sign(shuffled_signal) == np.sign(actual_return)))
            shuffled_baseline = round(np.mean(shuffled_correct), 3)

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

        # --- Portfolio calculations ---
        symbols_count = len(df)

        # 1. Equal split across all stocks
        equal_investment = 100 / symbols_count
        equal_pnl = np.sum(equal_investment * df['Actual_Return (%)'] / 100)

        # 2. Weighted by confidence across all stocks
        confidence_weights = df['Feature_Corr (%)'] / df['Feature_Corr (%)'].sum()
        weighted_pnl = np.sum(confidence_weights * 100 * df['Actual_Return (%)'] / 100)

        # --- Long/short skewed by magnitude x confidence ---
        df['Score'] = (abs(df['Predicted_Signal (%)']) ** mag_conf_weight) * df['Feature_Corr (%)']
        total_score = df['Score'].sum()

        df['Allocation ($)'] = 100 * df['Score'] / total_score
        df['Allocation ($)'] = df['Allocation ($)'] * np.sign(df['Predicted_Signal (%)'])  # long/short

        long_short_pnl = np.sum(df['Allocation ($)'] * df['Actual_Return (%)'] / 100)

        print(f"\nSimulation Accuracy: {overall_accuracy:.3f}")
        print(f"Average Magnitude Accuracy: {avg_mag_accuracy:.3f}")
        print(f"Shuffled Baseline: {df['Shuffled_Baseline'].mean():.3f}\n")

        print(f"Portfolio P&L if $100 long winners / short losers (skewed by magnitude x confidence): ${long_short_pnl:.2f}\n")

        print("--- Allocation per stock ($100 total, long/short) ---")
        for _, row in df.iterrows():
            print(f"{row['Symbol']:10} {row['Allocation ($)']:8.2f} -> Predicted {row['Predicted_Signal (%)']:.2f}%")

        return df.sort_values(by="Feature_Corr (%)", ascending=False)

# --- EXECUTION ---
simulator = MarketOracleSimulator()
result_df = simulator.run_simulation(mag_conf_weight=1.2)  # tweak weight >1 to favor magnitude
print(result_df.to_string(index=False))
