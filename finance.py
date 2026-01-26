import yfinance as yf
import pandas as pd
import pandas_ta as ta
import concurrent.futures

# --- CATEGORIZED TICKER LIST ---
# Expanded with more sectors and tickers
sectors = {
    "Indices": ['SPY', 'QQQ', 'IWM', 'DIA', 'TLT', 'XLK', 'XLF', 'XLV', 'VXX', 'VIXY'],
    "Mag 7 & Big Tech": ['NVDA', 'TSLA', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NFLX', 'AMD', 'CRM'],
    "Semiconductors": ['AMD', 'AVGO', 'MU', 'QCOM', 'INTC', 'TSM', 'ARM', 'SMCI', 'TXN', 'AMAT', 'LRCX', 'ADI', 'KLAC', 'ASML', 'TER'],
    "Defense": ['LMT', 'RTX', 'NOC', 'GD', 'LHX', 'BA', 'PLTR', 'HII', 'KTOS', 'AXON', 'CW'],
    "Software & Cloud": ['ADBE', 'CRM', 'NOW', 'INTU', 'ORCL', 'IBM', 'SNOW', 'PANW', 'CRWD', 'FTNT', 'WDAY', 'TEAM', 'ZM', 'SHOP', 'DDOG'],
    "Financials": ['JPM', 'BAC', 'WFC', 'C', 'GS', 'MS', 'BLK', 'V', 'MA', 'AXP', 'PYPL', 'HOOD', 'SOFI', 'SCHW', 'USB'],
    "Crypto Proxies": ['COIN', 'MSTR', 'MARA', 'RIOT', 'CLSK', 'PYPL'],
    "Retail & Consumer": ['WMT', 'TGT', 'COST', 'HD', 'LOW', 'SBUX', 'MCD', 'CMG', 'NKE', 'LULU', 'DIS', 'ABNB', 'UBER', 'BKNG', 'TJX', 'ROST'],
    "Healthcare": ['LLY', 'UNH', 'JNJ', 'PFE', 'MRK', 'ABBV', 'AMGN', 'TMO', 'DHR', 'ISRG', 'CVS', 'BMY', 'GILD', 'REGN'],
    "Industrial & Energy": ['CAT', 'DE', 'GE', 'HON', 'UPS', 'UNP', 'XOM', 'CVX', 'COP', 'SLB', 'EOG', 'OXY', 'MMM', 'FDX'],
    "Biotech": ['BIIB', 'VRTX', 'INCY', 'EXAS', 'ILMN', 'CRSP', 'EDIT', 'NTLA'],
    "Real Estate": ['AMT', 'PLD', 'CCI', 'EQIX', 'SPG', 'PSA', 'O', 'WELL', 'AVB', 'EQR'],
    "Utilities": ['DUK', 'SO', 'NEE', 'D', 'EXC', 'AEP', 'SRE', 'PEG', 'ED', 'XEL'],
    "Materials": ['LIN', 'APD', 'ECL', 'SHW', 'PPG', 'FCX', 'NEM', 'DOW', 'LYB', 'VMC']
}

# Anomaly Detection Parameters
RSI_LENGTH = 14
VOLUME_MULTIPLIER = 2.0  # Volume spike threshold
PRICE_CHANGE_THRESHOLD = 0.05  # 5% price change
ATR_LENGTH = 14
ATR_THRESHOLD = 2.0  # ATR multiplier for volatility

# Download all data at once
all_tickers = [ticker for category, ticker_list in sectors.items() for ticker in ticker_list]
print(f"Downloading data for {len(all_tickers)} tickers...")
df_dict = yf.download(all_tickers, period="1y", progress=False, auto_adjust=True, group_by='ticker')
print("Download complete. Processing...")

def process_ticker(ticker, category, df_dict):
    try:
        if ticker not in df_dict or df_dict[ticker].empty:
            return None
        
        df = df_dict[ticker]
        
        if len(df) < 200:
            return None

        # Calculate Indicators
        df['RSI_14'] = ta.rsi(df['Close'], length=RSI_LENGTH)
        df['ATR'] = ta.atr(df['High'], df['Low'], df['Close'], length=ATR_LENGTH)
        avg_volume = df['Volume'].mean()
        current_volume = df['Volume'].iloc[-1]
        current_price = df['Close'].iloc[-1]
        prev_price = df['Close'].iloc[-2] if len(df) > 1 else current_price
        price_change_pct = (current_price - prev_price) / prev_price
        current_rsi = df['RSI_14'].iloc[-1]
        current_atr = df['ATR'].iloc[-1]
        avg_atr = df['ATR'].mean()
        
        # Anomaly Conditions
        rsi_anomaly = current_rsi < 30 or current_rsi > 70
        volume_anomaly = current_volume > VOLUME_MULTIPLIER * avg_volume
        price_anomaly = abs(price_change_pct) > PRICE_CHANGE_THRESHOLD
        volatility_anomaly = current_atr > ATR_THRESHOLD * avg_atr
        
        if rsi_anomaly or volume_anomaly or price_anomaly or volatility_anomaly:
            # Determine Signal
            if current_rsi < 30 or price_change_pct < -0.05:
                signal = 'BUY'
            elif current_rsi > 70 or price_change_pct > 0.05:
                signal = 'SELL'
            else:
                signal = 'WATCH'
            
            # Get additional info
            stock_info = yf.Ticker(ticker).info
            market_cap = stock_info.get('marketCap', 'N/A')
            sector = stock_info.get('sector', 'N/A')
            industry = stock_info.get('industry', 'N/A')
            fifty_two_week_high = stock_info.get('fiftyTwoWeekHigh', 'N/A')
            fifty_two_week_low = stock_info.get('fiftyTwoWeekLow', 'N/A')
            
            anomaly_reasons = []
            if rsi_anomaly:
                anomaly_reasons.append(f"RSI: {round(current_rsi, 2)}")
            if volume_anomaly:
                anomaly_reasons.append(f"Vol: {round(current_volume / avg_volume, 1)}x avg")
            if price_anomaly:
                anomaly_reasons.append(f"Price: {round(price_change_pct * 100, 2)}%")
            if volatility_anomaly:
                anomaly_reasons.append(f"ATR: {round(current_atr / avg_atr, 1)}x avg")
            
            return {
                'Category': category,
                'Ticker': ticker,
                'Signal': signal,
                'Price': round(current_price, 2),
                'Volume': int(current_volume),
                'Market Cap': market_cap,
                'Sector': sector,
                'Industry': industry,
                '52W High': fifty_two_week_high,
                '52W Low': fifty_two_week_low,
                'Anomalies': ', '.join(anomaly_reasons)
            }
    except Exception as e:
        pass
    return None

# Calculate total tickers for the print statement
total_tickers = sum(len(v) for v in sectors.values())

print(f"Scanning {total_tickers} tickers for Market Anomalies...")
print("Criteria: Extreme RSI (<30 or >70), Volume Spike (>2x avg), Price Jump (>5%), or High Volatility")
print("-" * 80)

flagged_stocks = []

# Process tickers in parallel
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(process_ticker, ticker, category, df_dict) for category, ticker_list in sectors.items() for ticker in ticker_list]
    for future in concurrent.futures.as_completed(futures):
        result = future.result()
        if result:
            flagged_stocks.append(result)

# --- REPORT ---
print("-" * 80)

if flagged_stocks:
    print(f"SCAN COMPLETE: Found {len(flagged_stocks)} Anomalous Stocks\n")
    
    # Create DataFrame
    results = pd.DataFrame(flagged_stocks)
    
    # Get unique categories found in the results
    found_categories = results['Category'].unique()
    
    for cat in found_categories:
        print(f"*** {cat.upper()} ***")
        # Filter by category and sort by ticker
        subset = results[results['Category'] == cat].sort_values(by='Ticker')
        
        # Select columns for display
        display_cols = ['Ticker', 'Signal', 'Price', 'Volume', 'Market Cap', 'Sector', 'Anomalies']
        print(subset[display_cols].to_string(index=False))
        print("") # Empty line for spacing
else:
    print("SCAN COMPLETE: No anomalous stocks detected.")