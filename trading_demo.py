import yfinance as yf
import pandas as pd
import pandas_ta as ta
import concurrent.futures
import time
import requests
import os
import json

# Set custom user agent to avoid 401 errors
requests.utils.default_user_agent = lambda: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'

# --- CATEGORIZED TICKER LIST ---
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
VOLUME_MULTIPLIER = 2.0
PRICE_CHANGE_THRESHOLD = 0.05
ATR_LENGTH = 14
ATR_THRESHOLD = 2.0

# Data caching to speed up scans
data_cache = {'df_dict': None, 'timestamp': 0}
CACHE_DURATION = 300  # 5 minutes

def scan_for_anomalies():
    if data_cache['df_dict'] is None or time.time() - data_cache['timestamp'] > CACHE_DURATION:
        print("Downloading fresh data...")
        all_tickers = [ticker for category, ticker_list in sectors.items() for ticker in ticker_list]
        df_dict = yf.download(all_tickers, period="3mo", progress=False, auto_adjust=True, group_by='ticker')
        data_cache['df_dict'] = df_dict
        data_cache['timestamp'] = time.time()
    else:
        print("Using cached data...")
        df_dict = data_cache['df_dict']
    
    flagged_stocks = []
    
    def process_ticker(ticker, category, df_dict):
        try:
            if ticker not in df_dict or df_dict[ticker].empty:
                return None
            
            df = df_dict[ticker]
            
            if len(df) < 20:
                return None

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
            
            rsi_anomaly = current_rsi < 30 or current_rsi > 70
            volume_anomaly = current_volume > VOLUME_MULTIPLIER * avg_volume
            price_anomaly = abs(price_change_pct) > PRICE_CHANGE_THRESHOLD
            volatility_anomaly = current_atr > ATR_THRESHOLD * avg_atr
            
            if rsi_anomaly or volume_anomaly or price_anomaly or volatility_anomaly:
                if current_rsi < 30 or price_change_pct < -0.05:
                    signal = 'BUY'
                elif current_rsi > 70 or price_change_pct > 0.05:
                    signal = 'SELL'
                else:
                    signal = 'WATCH'
                
                return {
                    'Ticker': ticker,
                    'Signal': signal,
                    'Price': current_price,
                    'Category': category
                }
        except Exception as e:
            pass
        return None
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(process_ticker, ticker, category, df_dict) for category, ticker_list in sectors.items() for ticker in ticker_list]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            if result:
                flagged_stocks.append(result)
    
    return flagged_stocks

# Demo Trading Setup
INITIAL_CASH = 100000.0
SHARES_PER_TRADE = 10  # Small demo trades
COMMISSION = 0.0  # No commission for demo

portfolio = {
    'cash': INITIAL_CASH,
    'holdings': {},  # {ticker: {'shares': int, 'avg_price': float}}
    'trades': []  # List of trade records
}

def execute_trade(ticker, signal, price):
    cost = price * SHARES_PER_TRADE + COMMISSION
    
    if signal == 'BUY':
        if ticker not in portfolio['holdings'] and portfolio['cash'] >= cost:
            portfolio['cash'] -= cost
            portfolio['holdings'][ticker] = {'shares': SHARES_PER_TRADE, 'avg_price': price}
            
            portfolio['trades'].append({
                'timestamp': time.time(),
                'ticker': ticker,
                'action': 'BUY',
                'shares': SHARES_PER_TRADE,
                'price': price,
                'total': cost
            })
            print(f"BUY: {SHARES_PER_TRADE} shares of {ticker} at ${price:.2f}")
        elif ticker in portfolio['holdings']:
            print(f"ALREADY OWN: Skipping buy for {ticker}")
        else:
            print(f"INSUFFICIENT CASH: Cannot buy {ticker}")
    
    elif signal == 'SELL':
        if ticker in portfolio['holdings'] and portfolio['holdings'][ticker]['shares'] > 0:
            shares_to_sell = min(SHARES_PER_TRADE, portfolio['holdings'][ticker]['shares'])
            proceeds = price * shares_to_sell - COMMISSION
            
            portfolio['cash'] += proceeds
            portfolio['holdings'][ticker]['shares'] -= shares_to_sell
            
            if portfolio['holdings'][ticker]['shares'] == 0:
                del portfolio['holdings'][ticker]
            
            portfolio['trades'].append({
                'timestamp': time.time(),
                'ticker': ticker,
                'action': 'SELL',
                'shares': shares_to_sell,
                'price': price,
                'total': proceeds
            })
            print(f"SELL: {shares_to_sell} shares of {ticker} at ${price:.2f}")
        else:
            print(f"NO HOLDINGS: Cannot sell {ticker}")

def get_portfolio_value():
    total_value = portfolio['cash']
    for ticker, data in portfolio['holdings'].items():
        try:
            current_price = yf.Ticker(ticker).history(period='1d')['Close'].iloc[-1]
            total_value += current_price * data['shares']
        except:
            # Use last known price if can't fetch
            total_value += data['avg_price'] * data['shares']
    return total_value

def print_portfolio_status():
    print(f"\n--- Portfolio Status ---")
    print(f"Cash: ${portfolio['cash']:.2f}")
    print(f"Holdings:")
    for ticker, data in portfolio['holdings'].items():
        print(f"  {ticker}: {data['shares']} shares @ avg ${data['avg_price']:.2f}")
    print(f"Total Portfolio Value: ${get_portfolio_value():.2f}")
    print(f"Total Trades: {len(portfolio['trades'])}")
    print("-" * 30)
    
    # Update total value for logging
    portfolio['total_value'] = get_portfolio_value()
    
    # Log to JSON file
    with open('portfolio_log.json', 'w') as f:
        json.dump(portfolio, f, indent=4)

# Main demo loop
if __name__ == "__main__":
    print("Starting Demo Trading Bot...")
    print(f"Initial Capital: ${INITIAL_CASH:.2f}")
    print("Scanning every 5 seconds...\n")
    
    while True:
        try:
            print(f"\n[{time.strftime('%H:%M:%S')}] Scanning for anomalies...")
            anomalies = scan_for_anomalies()
            
            buy_signals = [stock for stock in anomalies if stock['Signal'] == 'BUY']
            sell_signals = [stock for stock in anomalies if stock['Signal'] == 'SELL']
            
            print(f"Found {len(anomalies)} anomalies ({len(buy_signals)} BUY, {len(sell_signals)} SELL)")
            
            # Execute trades
            for stock in buy_signals[:5]:  # Limit to top 5 buys per scan
                execute_trade(stock['Ticker'], 'BUY', stock['Price'])
            
            for stock in sell_signals[:5]:  # Limit to top 5 sells per scan
                execute_trade(stock['Ticker'], 'SELL', stock['Price'])
            
            print_portfolio_status()
            
            print("Waiting 5 seconds...")
            time.sleep(5)
            
        except KeyboardInterrupt:
            print("\nStopping demo trading...")
            print_portfolio_status()
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(5)