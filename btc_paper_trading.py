#!/usr/bin/env python3
"""
Bitcoin Paper Trading Web App - ENHANCED VERSION
Features: Data Persistence, Thread Safety, Advanced Analytics, Fee Simulation
Optimized for Termux/Android
"""

from flask import Flask, render_template_string, request, jsonify
from flask_socketio import SocketIO, emit
import websocket
import json
import threading
import time
from datetime import datetime
import pandas as pd
import numpy as np
import requests
from collections import deque
import uuid
import sys
import pickle
import os
from functools import wraps

# ============= Configuration =============
SAVE_FILE = 'trading_data.pkl'
AUTO_SAVE_INTERVAL = 300  # 5 minutes
TRADING_FEE = 0.0004  # 0.04% (Binance futures fee)
RISK_FREE_RATE = 0.02  # 2% annual risk-free rate

# ============= Flask App Configuration =============
app = Flask(__name__)
app.config['SECRET_KEY'] = 'btc-paper-trading-enhanced-2025'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading', 
                   logger=False, engineio_logger=False, ping_timeout=60, ping_interval=25)

# ============= Thread-Safe Data Storage =============
class TradingData:
    def __init__(self):
        self.lock = threading.RLock()  # Reentrant lock for nested acquisitions
        
        # Market Data
        self.current_price = 0
        self.daily_high = 0
        self.daily_low = 0
        self.daily_open = 0
        self.daily_close = 0
        self.price_change_24h = 0
        self.volume_24h = 0
        self.funding_rate = 0
        self.next_funding_time = 0
        
        # Order Book
        self.order_book = {'bids': [], 'asks': [], 'last_update': 0}
        
        # Historical Data
        self.liquidations = deque(maxlen=100)
        self.price_history = deque(maxlen=1000)
        self.equity_curve = []  # For Sharpe ratio calculation
        
        # Trading Data
        self.orders = {}
        self.trade_history = []
        self.balance = 10000.0
        self.initial_balance = 10000.0
        self.peak_balance = 10000.0
        self.total_fees_paid = 0
        
        # Moving Averages
        self.ma_7 = 0
        self.ma_25 = 0
        self.ma_99 = 0
        self.ma_200 = 0
        
        # WebSocket Status
        self.ws_connected = False
        self.ws_reconnect_count = 0
        self.last_save_time = time.time()

data = TradingData()

# ============= Thread Safety Decorator =============
def thread_safe(func):
    """Decorator to ensure thread-safe access to shared data"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        with data.lock:
            return func(*args, **kwargs)
    return wrapper

# ============= Data Persistence =============
@thread_safe
def save_data():
    """Save trading data to disk"""
    try:
        save_dict = {
            'orders': data.orders,
            'trade_history': data.trade_history,
            'balance': data.balance,
            'initial_balance': data.initial_balance,
            'peak_balance': data.peak_balance,
            'total_fees_paid': data.total_fees_paid,
            'equity_curve': data.equity_curve,
            'price_history': list(data.price_history),
            'save_timestamp': datetime.now().isoformat()
        }
        
        # Atomic write: save to temp file then rename
        temp_file = f"{SAVE_FILE}.tmp"
        with open(temp_file, 'wb') as f:
            pickle.dump(save_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temp_file, SAVE_FILE)
        
        data.last_save_time = time.time()
        print(f"✓ Data saved successfully at {datetime.now().strftime('%H:%M:%S')}")
        return True
    except Exception as e:
        print(f"✗ Error saving data: {e}")
        return False

@thread_safe
def load_data():
    """Load trading data from disk"""
    if not os.path.exists(SAVE_FILE):
        print("No saved data found, starting fresh")
        return False
    
    try:
        with open(SAVE_FILE, 'rb') as f:
            save_dict = pickle.load(f)
        
        data.orders = save_dict.get('orders', {})
        data.trade_history = save_dict.get('trade_history', [])
        data.balance = save_dict.get('balance', 10000.0)
        data.initial_balance = save_dict.get('initial_balance', 10000.0)
        data.peak_balance = save_dict.get('peak_balance', 10000.0)
        data.total_fees_paid = save_dict.get('total_fees_paid', 0)
        data.equity_curve = save_dict.get('equity_curve', [])
        
        price_hist = save_dict.get('price_history', [])
        data.price_history = deque(price_hist, maxlen=1000)
        
        saved_time = save_dict.get('save_timestamp', 'Unknown')
        print(f"✓ Data loaded successfully (saved: {saved_time})")
        print(f"  Balance: ${data.balance:,.2f} | Trades: {len(data.trade_history)}")
        return True
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return False

def auto_save_worker():
    """Background thread for periodic auto-save"""
    while True:
        time.sleep(AUTO_SAVE_INTERVAL)
        save_data()

# ============= Enhanced Error Handling =============
def retry_on_failure(max_retries=3, delay=1, backoff=2):
    """Decorator for API calls with exponential backoff"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            retries = 0
            current_delay = delay
            
            while retries < max_retries:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    retries += 1
                    if retries >= max_retries:
                        print(f"✗ {func.__name__} failed after {max_retries} attempts: {e}")
                        raise
                    
                    print(f"⚠ {func.__name__} failed (attempt {retries}/{max_retries}), retrying in {current_delay}s...")
                    time.sleep(current_delay)
                    current_delay *= backoff
            
            return None
        return wrapper
    return decorator

# ============= Advanced Analytics =============
@thread_safe
def calculate_sharpe_ratio(returns, risk_free_rate=RISK_FREE_RATE):
    """Calculate annualized Sharpe Ratio"""
    if len(returns) < 2:
        return 0.0
    
    returns_array = np.array(returns)
    excess_returns = returns_array - (risk_free_rate / 252)  # Daily risk-free rate
    
    if np.std(excess_returns) == 0:
        return 0.0
    
    sharpe = np.mean(excess_returns) / np.std(excess_returns)
    annualized_sharpe = sharpe * np.sqrt(252)  # 252 trading days
    return annualized_sharpe

@thread_safe
def calculate_max_drawdown():
    """Calculate maximum drawdown from peak"""
    if not data.equity_curve:
        return 0.0
    
    equity = np.array([e['balance'] for e in data.equity_curve])
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak
    max_dd = np.min(drawdown) * 100  # Convert to percentage
    return max_dd

@thread_safe
def calculate_profit_factor():
    """Calculate profit factor (gross profit / gross loss)"""
    if not data.trade_history:
        return 0.0
    
    gross_profit = sum(t['pnl'] for t in data.trade_history if t['pnl'] > 0)
    gross_loss = abs(sum(t['pnl'] for t in data.trade_history if t['pnl'] < 0))
    
    if gross_loss == 0:
        return float('inf') if gross_profit > 0 else 0.0
    
    return gross_profit / gross_loss

@thread_safe
def calculate_volatility():
    """Calculate annualized volatility"""
    if len(data.price_history) < 2:
        return 0.0
    
    prices = np.array(list(data.price_history))
    returns = np.diff(prices) / prices[:-1]
    volatility = np.std(returns) * np.sqrt(252 * 24 * 60)  # Annualized (minute data)
    return volatility * 100

@thread_safe
def calculate_moving_averages():
    """Calculate moving averages"""
    if len(data.price_history) < 200:
        return
    
    prices = np.array(list(data.price_history))
    
    if len(prices) >= 7:
        data.ma_7 = np.mean(prices[-7:])
    if len(prices) >= 25:
        data.ma_25 = np.mean(prices[-25:])
    if len(prices) >= 99:
        data.ma_99 = np.mean(prices[-99:])
    if len(prices) >= 200:
        data.ma_200 = np.mean(prices[-200:])

# ============= RSI Calculation =============
def calculate_rsi(prices, period=14):
    """Calculate RSI using Wilder's smoothed method"""
    if len(prices) < period + 1:
        return 50.0
    
    try:
        df = pd.DataFrame(list(prices), columns=['close'])
        delta = df['close'].diff()
        
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.rolling(window=period, min_periods=period).mean()
        avg_loss = loss.rolling(window=period, min_periods=period).mean()
        
        for i in range(period, len(df)):
            avg_gain.iloc[i] = (avg_gain.iloc[i-1] * (period - 1) + gain.iloc[i]) / period
            avg_loss.iloc[i] = (avg_loss.iloc[i-1] * (period - 1) + loss.iloc[i]) / period
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50.0
    except Exception as e:
        print(f"RSI calculation error: {e}")
        return 50.0

# ============= Binance API Functions =============
@retry_on_failure(max_retries=3, delay=1)
def get_ohlcv_data(interval='1d', limit=500):
    """Fetch OHLCV from Binance Futures API"""
    url = f"https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval={interval}&limit={limit}"
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    klines = response.json()
    
    if not klines or not isinstance(klines, list):
        return None, []
    
    ohlcv = {
        'open': float(klines[-1][1]),
        'high': float(klines[-1][2]),
        'low': float(klines[-1][3]),
        'close': float(klines[-1][4]),
        'volume': float(klines[-1][5])
    }
    
    closes = [float(k[4]) for k in klines]
    return ohlcv, closes

@retry_on_failure(max_retries=3, delay=1)
def get_funding_rate():
    """Fetch current funding rate"""
    url = "https://fapi.binance.com/fapi/v1/premiumIndex?symbol=BTCUSDT"
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    data_json = response.json()
    
    return {
        'rate': float(data_json['lastFundingRate']) * 100,
        'next_time': int(data_json['nextFundingTime'])
    }

@retry_on_failure(max_retries=3, delay=1)
def get_order_book(limit=5):
    """Fetch order book depth"""
    url = f"https://fapi.binance.com/fapi/v1/depth?symbol=BTCUSDT&limit={limit}"
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    order_book = response.json()
    
    with data.lock:
        data.order_book = {
            'bids': [[float(b[0]), float(b[1])] for b in order_book['bids'][:5]],
            'asks': [[float(a[0]), float(a[1])] for a in order_book['asks'][:5]],
            'last_update': order_book['lastUpdateId']
        }
    
    return data.order_book

@retry_on_failure(max_retries=3, delay=1)
def get_24h_ticker():
    """Fetch 24h ticker statistics"""
    url = "https://fapi.binance.com/fapi/v1/ticker/24hr?symbol=BTCUSDT"
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    ticker = response.json()
    
    with data.lock:
        data.price_change_24h = float(ticker['priceChangePercent'])
        data.volume_24h = float(ticker['volume'])
    
    return ticker

# ============= WebSocket Handlers =============
def on_ticker_message(ws, message):
    """Handle 24hr ticker stream"""
    try:
        msg = json.loads(message)
        if 'c' in msg:
            with data.lock:
                data.current_price = float(msg['c'])
                data.daily_high = float(msg['h'])
                data.daily_low = float(msg['l'])
                data.daily_open = float(msg['o'])
                data.daily_close = float(msg['c'])
                data.price_change_24h = float(msg['P'])
                data.volume_24h = float(msg['v'])
                
                data.price_history.append(data.current_price)
                
                # Update moving averages
                calculate_moving_averages()
            
            # Check stop loss and take profit (thread-safe)
            check_order_triggers()
            
            socketio.emit('price_update', {
                'price': round(data.current_price, 2),
                'high': round(data.daily_high, 2),
                'low': round(data.daily_low, 2),
                'open': round(data.daily_open, 2),
                'change_24h': round(data.price_change_24h, 2),
                'timestamp': datetime.now().strftime('%H:%M:%S')
            })
    except Exception as e:
        print(f"Ticker message error: {e}")

def on_liquidation_message(ws, message):
    """Handle liquidation stream"""
    try:
        msg = json.loads(message)
        if 'o' in msg:
            liq_data = {
                'symbol': msg['o']['s'],
                'side': msg['o']['S'],
                'price': float(msg['o']['p']),
                'quantity': float(msg['o']['q']),
                'time': datetime.fromtimestamp(msg['E']/1000).strftime('%H:%M:%S')
            }
            
            with data.lock:
                data.liquidations.append(liq_data)
            
            socketio.emit('liquidation', liq_data)
    except Exception as e:
        print(f"Liquidation message error: {e}")

def on_ws_error(ws, error):
    print(f"WebSocket error: {error}")
    with data.lock:
        data.ws_connected = False

def on_ws_close(ws, close_status_code, close_msg):
    with data.lock:
        data.ws_connected = False
        data.ws_reconnect_count += 1
    
    # Progressive backoff: 5s, 10s, 20s, max 60s
    delay = min(5 * (2 ** min(data.ws_reconnect_count - 1, 3)), 60)
    print(f"WebSocket closed, reconnecting in {delay}s (attempt #{data.ws_reconnect_count})...")
    time.sleep(delay)

def on_ws_open(ws):
    print("✓ WebSocket connected successfully")
    with data.lock:
        data.ws_connected = True
        data.ws_reconnect_count = 0

def start_websocket_ticker():
    """Start ticker WebSocket with auto-reconnect"""
    while True:
        try:
            ws_url = "wss://fstream.binance.com/ws/btcusdt@ticker"
            ws = websocket.WebSocketApp(
                ws_url,
                on_message=on_ticker_message,
                on_error=on_ws_error,
                on_close=on_ws_close,
                on_open=on_ws_open
            )
            ws.run_forever(ping_interval=30, ping_timeout=10)
        except Exception as e:
            print(f"Ticker WebSocket exception: {e}")
            time.sleep(5)

def start_websocket_liquidation():
    """Start liquidation WebSocket with auto-reconnect"""
    while True:
        try:
            ws_url = "wss://fstream.binance.com/ws/btcusdt@forceOrder"
            ws = websocket.WebSocketApp(
                ws_url,
                on_message=on_liquidation_message,
                on_error=on_ws_error,
                on_close=on_ws_close
            )
            ws.run_forever(ping_interval=30, ping_timeout=10)
        except Exception as e:
            print(f"Liquidation WebSocket exception: {e}")
            time.sleep(5)

def start_websockets():
    """Initialize all WebSocket connections"""
    threading.Thread(target=start_websocket_ticker, daemon=True).start()
    threading.Thread(target=start_websocket_liquidation, daemon=True).start()
    print("✓ WebSocket streams initialized")

# ============= Order Management with Fees =============
@thread_safe
def validate_order(order_data):
    """Validate order parameters"""
    errors = []
    
    try:
        quantity = float(order_data.get('quantity', 0))
        if quantity <= 0:
            errors.append("Quantity must be positive")
    except ValueError:
        errors.append("Invalid quantity")
    
    if order_data['type'] == 'LIMIT':
        try:
            price = float(order_data.get('price', 0))
            if price <= 0:
                errors.append("Limit price must be positive")
        except ValueError:
            errors.append("Invalid limit price")
    
    # Validate stop loss and take profit
    side = order_data.get('side')
    stop_loss = order_data.get('stop_loss')
    take_profit = order_data.get('take_profit')
    
    if stop_loss:
        try:
            sl = float(stop_loss)
            if sl <= 0:
                errors.append("Stop loss must be positive")
            elif side == 'BUY' and sl >= data.current_price:
                errors.append("Stop loss for LONG must be below current price")
            elif side == 'SELL' and sl <= data.current_price:
                errors.append("Stop loss for SHORT must be above current price")
        except ValueError:
            errors.append("Invalid stop loss")
    
    if take_profit:
        try:
            tp = float(take_profit)
            if tp <= 0:
                errors.append("Take profit must be positive")
            elif side == 'BUY' and tp <= data.current_price:
                errors.append("Take profit for LONG must be above current price")
            elif side == 'SELL' and tp >= data.current_price:
                errors.append("Take profit for SHORT must be below current price")
        except ValueError:
            errors.append("Invalid take profit")
    
    return errors

@thread_safe
def check_order_triggers():
    """Check if any orders hit stop loss or take profit"""
    for order_id, order in list(data.orders.items()):
        if order['status'] != 'active':
            continue
        
        current_price = data.current_price
        
        # Check LONG positions
        if order['side'] == 'BUY':
            if order['stop_loss'] and current_price <= order['stop_loss']:
                close_position(order_id, current_price, 'Stop Loss')
            elif order['take_profit'] and current_price >= order['take_profit']:
                close_position(order_id, current_price, 'Take Profit')
        
        # Check SHORT positions
        elif order['side'] == 'SELL':
            if order['stop_loss'] and current_price >= order['stop_loss']:
                close_position(order_id, current_price, 'Stop Loss')
            elif order['take_profit'] and current_price <= order['take_profit']:
                close_position(order_id, current_price, 'Take Profit')

@thread_safe
def close_position(order_id, exit_price, reason):
    """Close a position and record trade with fees"""
    try:
        order = data.orders[order_id]
        
        # Calculate PnL
        if order['side'] == 'BUY':
            pnl = (exit_price - order['entry_price']) * order['quantity']
        else:  # SELL
            pnl = (order['entry_price'] - exit_price) * order['quantity']
        
        # Calculate exit fee
        exit_fee = exit_price * order['quantity'] * TRADING_FEE
        net_pnl = pnl - exit_fee - order['entry_fee']
        
        # Update balance
        cost = order['entry_price'] * order['quantity']
        data.balance += (cost + net_pnl)
        data.total_fees_paid += exit_fee
        
        # Update peak balance for drawdown calculation
        if data.balance > data.peak_balance:
            data.peak_balance = data.balance
        
        # Record trade
        trade = {
            'id': order_id,
            'entry_time': order['timestamp'],
            'exit_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'side': order['side'],
            'entry_price': order['entry_price'],
            'exit_price': exit_price,
            'quantity': order['quantity'],
            'pnl': pnl,
            'fees': order['entry_fee'] + exit_fee,
            'net_pnl': net_pnl,
            'pnl_percent': (net_pnl / cost) * 100,
            'reason': reason
        }
        
        data.trade_history.append(trade)
        data.equity_curve.append({
            'timestamp': datetime.now().isoformat(),
            'balance': data.balance
        })
        
        order['status'] = 'closed'
        order['exit_price'] = exit_price
        order['pnl'] = net_pnl
        
        socketio.emit('position_closed', trade)
        print(f"✓ Position closed: {reason} | Net PnL: ${net_pnl:.2f} (Fees: ${order['entry_fee'] + exit_fee:.2f})")
        
        # Auto-save after trade
        save_data()
    except Exception as e:
        print(f"✗ Error closing position: {e}")

# ============= Flask Routes =============
@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/dashboard_data')
def dashboard_data():
    """Get comprehensive dashboard data"""
    try:
        # Fetch fresh data
        ohlcv, daily_closes = get_ohlcv_data('1d', 500)
        funding = get_funding_rate()
        get_order_book(5)
        get_24h_ticker()
        
        # Calculate RSI for multiple timeframes
        rsi_data = {}
        timeframes = {
            '5m': get_ohlcv_data('5m', 100),
            '15m': get_ohlcv_data('15m', 100),
            '1h': get_ohlcv_data('1h', 240),
            '4h': get_ohlcv_data('4h', 360),
            '1d': (ohlcv, daily_closes)
        }
        
        for tf, (ohlcv_data, closes) in timeframes.items():
            if closes and len(closes) > 14:
                rsi_value = calculate_rsi(closes, 14)
                status = 'oversold' if rsi_value < 30 else 'overbought' if rsi_value > 70 else 'neutral'
                rsi_data[tf] = {'value': round(rsi_value, 2), 'status': status}
            else:
                rsi_data[tf] = {'value': 50.0, 'status': 'neutral'}
        
        with data.lock:
            # Update funding rate
            data.funding_rate = funding['rate']
            data.next_funding_time = funding['next_time']
            
            response_data = {
                'current_price': round(data.current_price, 2),
                'price_change_24h': round(data.price_change_24h, 2),
                'volume_24h': round(data.volume_24h, 2),
                'ohlcv': ohlcv if ohlcv else {'open': 0, 'high': 0, 'low': 0, 'close': 0, 'volume': 0},
                'funding_rate': round(data.funding_rate, 4),
                'next_funding_time': data.next_funding_time,
                'liquidations': list(data.liquidations)[-10:],
                'order_book': data.order_book,
                'rsi': rsi_data,
                'balance': round(data.balance, 2),
                'moving_averages': {
                    'ma_7': round(data.ma_7, 2),
                    'ma_25': round(data.ma_25, 2),
                    'ma_99': round(data.ma_99, 2),
                    'ma_200': round(data.ma_200, 2)
                },
                'volatility': round(calculate_volatility(), 2),
                'ws_status': 'Connected' if data.ws_connected else 'Disconnected',
                'total_fees_paid': round(data.total_fees_paid, 2)
            }
        
        return jsonify(response_data)
    except Exception as e:
        print(f"Dashboard data error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/place_order', methods=['POST'])
@thread_safe
def place_order():
    """Place a paper trading order with fee simulation"""
    try:
        order_data = request.json
        
        # Validate order
        errors = validate_order(order_data)
        if errors:
            return jsonify({'error': ', '.join(errors)}), 400
        
        order_id = str(uuid.uuid4())[:8]
        
        # Determine execution price
        if order_data['type'] == 'MARKET':
            entry_price = data.current_price
        else:  # LIMIT
            entry_price = float(order_data['price'])
        
        quantity = float(order_data['quantity'])
        cost = entry_price * quantity
        
        # Calculate entry fee
        entry_fee = cost * TRADING_FEE
        total_cost = cost + entry_fee
        
        # Validate balance
        if total_cost > data.balance:
            return jsonify({
                'error': 'Insufficient balance',
                'required': round(total_cost, 2),
                'available': round(data.balance, 2),
                'fee': round(entry_fee, 2)
            }), 400
        
        # Deduct balance
        data.balance -= total_cost
        data.total_fees_paid += entry_fee
        
        # Create order
        order = {
            'id': order_id,
            'type': order_data['type'],
            'side': order_data['side'],
            'quantity': quantity,
            'entry_price': entry_price,
            'entry_fee': entry_fee,
            'stop_loss': float(order_data.get('stop_loss', 0)) if order_data.get('stop_loss') else None,
            'take_profit': float(order_data.get('take_profit', 0)) if order_data.get('take_profit') else None,
            'status': 'active',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'exit_price': None,
            'pnl': None
        }
        
        data.orders[order_id] = order
        print(f"✓ Order placed: {order['side']} {quantity} BTC @ ${entry_price:.2f} (Fee: ${entry_fee:.2f})")
        
        # Auto-save after order
        save_data()
        
        return jsonify({'success': True, 'order_id': order_id, 'order': order})
    except Exception as e:
        print(f"Place order error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/update_order', methods=['POST'])
@thread_safe
def update_order():
    """Update stop loss or take profit"""
    try:
        update_data = request.json
        order_id = update_data['order_id']
        
        if order_id not in data.orders:
            return jsonify({'error': 'Order not found'}), 404
        
        order = data.orders[order_id]
        
        if 'stop_loss' in update_data and update_data['stop_loss']:
            sl = float(update_data['stop_loss'])
            # Validate stop loss
            if order['side'] == 'BUY' and sl >= data.current_price:
                return jsonify({'error': 'Stop loss for LONG must be below current price'}), 400
            elif order['side'] == 'SELL' and sl <= data.current_price:
                return jsonify({'error': 'Stop loss for SHORT must be above current price'}), 400
            order['stop_loss'] = sl
        
        if 'take_profit' in update_data and update_data['take_profit']:
            tp = float(update_data['take_profit'])
            # Validate take profit
            if order['side'] == 'BUY' and tp <= data.current_price:
                return jsonify({'error': 'Take profit for LONG must be above current price'}), 400
            elif order['side'] == 'SELL' and tp >= data.current_price:
                return jsonify({'error': 'Take profit for SHORT must be below current price'}), 400
            order['take_profit'] = tp
        
        print(f"✓ Order updated: {order_id}")
        save_data()
        
        return jsonify({'success': True, 'order': order})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/close_order', methods=['POST'])
@thread_safe
def close_order_manually():
    """Manually close an order"""
    try:
        order_id = request.json['order_id']
        if order_id in data.orders and data.orders[order_id]['status'] == 'active':
            close_position(order_id, data.current_price, 'Manual Close')
            return jsonify({'success': True})
        return jsonify({'error': 'Order not found or already closed'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/trade_history')
@thread_safe
def trade_history():
    """Get trade history with advanced analytics"""
    try:
        winning_trades = [t for t in data.trade_history if t['net_pnl'] > 0]
        losing_trades = [t for t in data.trade_history if t['net_pnl'] <= 0]
        
        total_trades = len(data.trade_history)
        
        # Calculate returns for Sharpe ratio
        returns = []
        if len(data.equity_curve) > 1:
            balances = [e['balance'] for e in data.equity_curve]
            returns = [(balances[i] - balances[i-1]) / balances[i-1] 
                      for i in range(1, len(balances))]
        
        analytics = {
            'total_trades': total_trades,
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': round((len(winning_trades) / total_trades * 100), 2) if total_trades else 0,
            'avg_win': round(sum(t['net_pnl'] for t in winning_trades) / len(winning_trades), 2) if winning_trades else 0,
            'avg_loss': round(sum(t['net_pnl'] for t in losing_trades) / len(losing_trades), 2) if losing_trades else 0,
            'total_pnl': round(sum(t['net_pnl'] for t in data.trade_history), 2),
            'current_balance': round(data.balance, 2),
            'roi': round(((data.balance - data.initial_balance) / data.initial_balance * 100), 2),
            'largest_win': round(max([t['net_pnl'] for t in winning_trades]), 2) if winning_trades else 0,
            'largest_loss': round(min([t['net_pnl'] for t in losing_trades]), 2) if losing_trades else 0,
            'total_fees': round(data.total_fees_paid, 2),
            
            # Advanced metrics
            'sharpe_ratio': round(calculate_sharpe_ratio(returns), 2) if returns else 0,
            'max_drawdown': round(calculate_max_drawdown(), 2),
            'profit_factor': round(calculate_profit_factor(), 2),
            'avg_trade_duration': 'N/A'  # Can be calculated if needed
        }
        
        return jsonify({
            'trades': list(reversed(data.trade_history)),
            'analytics': analytics
        })
    except Exception as e:
        print(f"Trade history error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/active_orders')
@thread_safe
def active_orders():
    """Get all active orders"""
    active = [o for o in data.orders.values() if o['status'] == 'active']
    return jsonify({'orders': active})

@app.route('/api/save_data', methods=['POST'])
def manual_save():
    """Manually trigger data save"""
    success = save_data()
    return jsonify({'success': success})

# ============= HTML Template (Abbreviated - same as before with additions) =============
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Bitcoin Paper Trading - Enhanced</title>
    <script src="https://cdn.socket.io/4.5.4/socket.io.min.js"></script>
    <script src="https://code.jquery.com/jquery-3.6.0.min.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
            background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 100%);
            color: #e0e0e0; 
            padding: 15px; 
            min-height: 100vh;
        }
        h1 { 
            text-align: center; 
            margin-bottom: 20px; 
            color: #00ff88; 
            font-size: 28px;
            text-shadow: 0 0 10px rgba(0, 255, 136, 0.3);
        }
        .status-bar {
            background: #1a1f3a;
            padding: 10px;
            border-radius: 8px;
            margin-bottom: 20px;
            text-align: center;
            border: 1px solid #2d3561;
            display: flex;
            justify-content: space-around;
            flex-wrap: wrap;
        }
        .status-item { margin: 5px 15px; }
        .dashboard { 
            display: grid; 
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); 
            gap: 15px; 
        }
        .card { 
            background: rgba(26, 31, 58, 0.95);
            padding: 20px; 
            border-radius: 12px; 
            border: 1px solid #2d3561;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        }
        .card h2 { 
            color: #8892b0; 
            font-size: 16px; 
            margin-bottom: 15px;
            border-bottom: 2px solid #2d3561;
            padding-bottom: 8px;
        }
        .price { 
            font-size: 42px; 
            font-weight: bold; 
            color: #00ff88;
            text-shadow: 0 0 10px rgba(0, 255, 136, 0.5);
        }
        .metric { 
            margin: 12px 0; 
            display: flex;
            justify-content: space-between;
        }
        .metric-label { color: #8892b0; font-size: 13px; }
        .metric-value { font-size: 20px; font-weight: bold; }
        .oversold { color: #00ff88 !important; }
        .overbought { color: #ff4444 !important; }
        .neutral { color: #ffaa00 !important; }
        .positive { color: #00ff88 !important; }
        .negative { color: #ff4444 !important; }
        
        input, select { 
            width: 100%; 
            padding: 12px; 
            margin: 8px 0; 
            background: #0a0e27; 
            border: 1px solid #2d3561; 
            color: #e0e0e0; 
            border-radius: 6px;
        }
        button { 
            width: 100%; 
            padding: 14px; 
            margin: 8px 0; 
            border: none; 
            border-radius: 6px; 
            cursor: pointer; 
            font-weight: bold;
            text-transform: uppercase;
        }
        .btn-buy { background: #00ff88; color: #0a0e27; }
        .btn-sell { background: #ff4444; color: #fff; }
        .btn-close { background: #ffaa00; color: #0a0e27; padding: 6px 12px; width: auto; margin: 0; font-size: 12px; }
        .btn-save { background: #00aaff; color: #fff; }
        
        table { width: 100%; border-collapse: collapse; }
        th, td { padding: 12px 8px; text-align: left; border-bottom: 1px solid #2d3561; font-size: 13px; }
        th { background: #2d3561; color: #00ff88; }
        
        .order-book { font-size: 12px; }
        .order-book-row { display: flex; justify-content: space-between; margin: 5px 0; padding: 5px; background: #2d3561; border-radius: 4px; }
        .bid { border-left: 3px solid #00ff88; }
        .ask { border-left: 3px solid #ff4444; }
        
        .analytics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 15px;
            margin-bottom: 20px;
        }
        .analytics-card {
            background: #2d3561;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
        }
        
        @media (max-width: 768px) {
            .dashboard { grid-template-columns: 1fr; }
            .price { font-size: 32px; }
        }
    </style>
</head>
<body>
    <h1>⚡ Bitcoin Paper Trading - Enhanced Edition</h1>
    
    <div class="status-bar">
        <div class="status-item">WS: <strong id="ws-status">Connecting...</strong></div>
        <div class="status-item">Last Update: <strong id="last-update">-</strong></div>
        <div class="status-item">Total Fees: <strong id="total-fees">$0</strong></div>
        <div class="status-item">
            <button class="btn-save" onclick="saveData()" style="padding: 5px 15px; margin: 0;">💾 Save Data</button>
        </div>
    </div>
    
    <div class="dashboard">
        <!-- Price Card -->
        <div class="card">
            <h2>📊 BTC/USDT</h2>
            <div class="price" id="current-price">Loading...</div>
            <div class="metric">
                <span class="metric-label">24h Change</span>
                <span class="metric-value" id="price-change">-</span>
            </div>
            <div class="metric">
                <span class="metric-label">24h High</span>
                <span class="metric-value" id="daily-high">-</span>
            </div>
            <div class="metric">
                <span class="metric-label">24h Low</span>
                <span class="metric-value" id="daily-low">-</span>
            </div>
            <div class="metric">
                <span class="metric-label">Volume</span>
                <span class="metric-value" id="volume">-</span>
            </div>
        </div>

        <!-- Funding Rate -->
        <div class="card">
            <h2>💰 Funding Rate</h2>
            <div class="metric-value" id="funding-rate" style="font-size: 32px; color: #ffaa00;">-</div>
            <div class="metric" style="margin-top: 15px;">
                <span class="metric-label">Next Funding</span>
                <span class="metric-value" id="next-funding" style="font-size: 14px;">-</span>
            </div>
        </div>

        <!-- RSI Multi-Timeframe -->
        <div class="card">
            <h2>📈 RSI (14) Multi-Timeframe</h2>
            <div id="rsi-container"></div>
        </div>

        <!-- Moving Averages -->
        <div class="card">
            <h2>📉 Moving Averages</h2>
            <div class="metric">
                <span class="metric-label">MA 7</span>
                <span class="metric-value" id="ma-7">-</span>
            </div>
            <div class="metric">
                <span class="metric-label">MA 25</span>
                <span class="metric-value" id="ma-25">-</span>
            </div>
            <div class="metric">
                <span class="metric-label">MA 99</span>
                <span class="metric-value" id="ma-99">-</span>
            </div>
            <div class="metric">
                <span class="metric-label">MA 200</span>
                <span class="metric-value" id="ma-200">-</span>
            </div>
            <div class="metric">
                <span class="metric-label">Volatility</span>
                <span class="metric-value" id="volatility">-</span>
            </div>
        </div>

        <!-- Balance -->
        <div class="card">
            <h2>💵 Account Balance</h2>
            <div class="metric-value" style="font-size: 36px; color: #00ff88;" id="balance">$10,000</div>
            <div class="metric" style="margin-top: 15px;">
                <span class="metric-label">Total PnL</span>
                <span class="metric-value" id="total-pnl">$0</span>
            </div>
            <div class="metric">
                <span class="metric-label">ROI</span>
                <span class="metric-value" id="roi">0%</span>
            </div>
        </div>

        <!-- Order Placement -->
        <div class="card">
            <h2>🎯 Place Order</h2>
            <select id="order-type">
                <option value="MARKET">Market Order</option>
                <option value="LIMIT">Limit Order</option>
            </select>
            <select id="order-side">
                <option value="BUY">🟢 Long (Buy)</option>
                <option value="SELL">🔴 Short (Sell)</option>
            </select>
            <input type="number" id="quantity" placeholder="Quantity (BTC)" step="0.001" value="0.01">
            <input type="number" id="limit-price" placeholder="Limit Price (Optional)" step="0.01" style="display:none;">
            <input type="number" id="stop-loss" placeholder="Stop Loss Price" step="0.01">
            <input type="number" id="take-profit" placeholder="Take Profit Price" step="0.01">
            <button class="btn-buy" onclick="placeOrder()">📋 Place Order (0.04% Fee)</button>
        </div>

        <!-- Order Book -->
        <div class="card">
            <h2>📖 Order Book (Top 5)</h2>
            <div id="order-book-asks" class="order-book"></div>
            <div style="text-align: center; margin: 10px 0; color: #ffaa00; font-weight: bold;">---SPREAD---</div>
            <div id="order-book-bids" class="order-book"></div>
        </div>

        <!-- Active Positions -->
        <div class="card">
            <h2>📍 Active Positions</h2>
            <div id="active-positions" style="max-height: 300px; overflow-y: auto;"></div>
        </div>

        <!-- Liquidations -->
        <div class="card">
            <h2>💥 Recent Liquidations</h2>
            <div id="liquidations" style="max-height: 300px; overflow-y: auto;"></div>
        </div>
    </div>

    <!-- Trade History & Advanced Analytics -->
    <div class="card" style="margin-top: 20px;">
        <h2>📊 Trade History & Advanced Analytics</h2>
        <div id="analytics" class="analytics-grid"></div>
        <div style="max-height: 400px; overflow-y: auto;">
            <table id="trade-history">
                <thead>
                    <tr>
                        <th>Exit Time</th>
                        <th>Side</th>
                        <th>Entry</th>
                        <th>Exit</th>
                        <th>Qty</th>
                        <th>Fees</th>
                        <th>Net PnL</th>
                        <th>%</th>
                        <th>Reason</th>
                    </tr>
                </thead>
                <tbody></tbody>
            </table>
        </div>
    </div>

    <script>
        const socket = io();
        
        $('#order-type').on('change', function() {
            $('#limit-price').toggle($(this).val() === 'LIMIT');
        });
        
        socket.on('price_update', function(data) {
            $('#current-price').text('$' + data.price.toLocaleString());
            $('#daily-high').text('$' + data.high.toLocaleString());
            $('#daily-low').text('$' + data.low.toLocaleString());
            
            const changeClass = data.change_24h >= 0 ? 'positive' : 'negative';
            $('#price-change').text(data.change_24h.toFixed(2) + '%').attr('class', 'metric-value ' + changeClass);
            
            $('#last-update').text(data.timestamp);
        });

        socket.on('liquidation', function(data) {
            const liqClass = data.side === 'BUY' ? 'bid' : 'ask';
            const liqHtml = `<div class="order-book-row ${liqClass}">
                <strong>${data.time}</strong> ${data.side} ${data.quantity.toFixed(4)} @ $${data.price.toLocaleString()}
            </div>`;
            $('#liquidations').prepend(liqHtml);
            $('#liquidations .order-book-row').slice(20).remove();
        });

        socket.on('position_closed', function(data) {
            const pnlClass = data.net_pnl >= 0 ? 'positive' : 'negative';
            alert(`Position Closed!\
${data.reason}\
Net PnL: $${data.net_pnl.toFixed(2)} (${data.pnl_percent.toFixed(2)}%)\
Fees: $${data.fees.toFixed(2)}`);
            loadDashboard();
            loadActiveOrders();
            loadTradeHistory();
        });

        function loadDashboard() {
            $.get('/api/dashboard_data', function(data) {
                $('#ws-status').text(data.ws_status).css('color', data.ws_status === 'Connected' ? '#00ff88' : '#ff4444');
                
                // Volume
                $('#volume').text((data.volume_24h / 1000).toFixed(2) + 'K BTC');
                
                // Balance
                $('#balance').text('$' + data.balance.toLocaleString());
                $('#total-fees').text('$' + data.total_fees_paid.toFixed(2));
                
                // Funding rate
                const fundingColor = data.funding_rate >= 0 ? '#00ff88' : '#ff4444';
                $('#funding-rate').text(data.funding_rate.toFixed(4) + '%').css('color', fundingColor);
                
                const nextFundingDate = new Date(data.next_funding_time);
                $('#next-funding').text(nextFundingDate.toLocaleTimeString());
                
                // RSI
                let rsiHtml = '';
                for (const [tf, rsi] of Object.entries(data.rsi)) {
                    rsiHtml += `<div class="metric">
                        <span class="metric-label">${tf.toUpperCase()}</span>
                        <span class="metric-value ${rsi.status}">${rsi.value}</span>
                    </div>`;
                }
                $('#rsi-container').html(rsiHtml);
                
                // Moving Averages
                $('#ma-7').text('$' + data.moving_averages.ma_7.toLocaleString());
                $('#ma-25').text('$' + data.moving_averages.ma_25.toLocaleString());
                $('#ma-99').text('$' + data.moving_averages.ma_99.toLocaleString());
                $('#ma-200').text('$' + data.moving_averages.ma_200.toLocaleString());
                $('#volatility').text(data.volatility.toFixed(2) + '%');
                
                // Order Book
                let asksHtml = '';
                data.order_book.asks.slice().reverse().forEach(ask => {
                    asksHtml += `<div class="order-book-row ask">
                        <span style="color: #ff4444;">$${ask[0].toLocaleString()}</span>
                        <span>${ask[1].toFixed(3)}</span>
                    </div>`;
                });
                $('#order-book-asks').html(asksHtml);
                
                let bidsHtml = '';
                data.order_book.bids.forEach(bid => {
                    bidsHtml += `<div class="order-book-row bid">
                        <span style="color: #00ff88;">$${bid[0].toLocaleString()}</span>
                        <span>${bid[1].toFixed(3)}</span>
                    </div>`;
                });
                $('#order-book-bids').html(bidsHtml);
            });
        }

        function placeOrder() {
            const order = {
                type: $('#order-type').val(),
                side: $('#order-side').val(),
                quantity: $('#quantity').val(),
                price: $('#limit-price').val(),
                stop_loss: $('#stop-loss').val(),
                take_profit: $('#take-profit').val()
            };

            if (!order.quantity || parseFloat(order.quantity) <= 0) {
                alert('Please enter valid quantity');
                return;
            }

            $.ajax({
                url: '/api/place_order',
                type: 'POST',
                contentType: 'application/json',
                data: JSON.stringify(order),
                success: function(response) {
                    const fee = response.order.entry_fee;
                    alert(`✅ Order placed successfully!\
Order ID: ${response.order_id}\
Entry Fee: $${fee.toFixed(2)}`);
                    $('#stop-loss').val('');
                    $('#take-profit').val('');
                    loadDashboard();
                    loadActiveOrders();
                },
                error: function(xhr) {
                    alert('❌ Error: ' + (xhr.responseJSON?.error || 'Unknown error'));
                }
            });
        }

        function loadActiveOrders() {
            $.get('/api/active_orders', function(data) {
                const container = $('#active-positions');
                container.empty();
                
                if (data.orders.length === 0) {
                    container.html('<p style="color: #8892b0; text-align: center;">No active positions</p>');
                    return;
                }
                
                data.orders.forEach(order => {
                    const orderClass = order.side === 'SELL' ? 'ask' : 'bid';
                    const html = `<div class="order-book-row ${orderClass}" style="display: block; padding: 12px;">
                        <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                            <strong>${order.side} ${order.quantity} BTC @ $${order.entry_price.toFixed(2)}</strong>
                            <button class="btn-close" onclick="closeOrder('${order.id}')">Close</button>
                        </div>
                        <div style="font-size: 11px; color: #8892b0;">
                            Entry Fee: $${order.entry_fee.toFixed(2)} | 
                            ${order.stop_loss ? 'SL: $' + order.stop_loss.toFixed(2) : 'No SL'} | 
                            ${order.take_profit ? 'TP: $' + order.take_profit.toFixed(2) : 'No TP'}
                        </div>
                    </div>`;
                    container.append(html);
                });
            });
        }

        function closeOrder(orderId) {
            if (!confirm('Close this position?')) return;
            
            $.ajax({
                url: '/api/close_order',
                type: 'POST',
                contentType: 'application/json',
                data: JSON.stringify({order_id: orderId}),
                success: function() {
                    loadDashboard();
                    loadActiveOrders();
                    loadTradeHistory();
                },
                error: function(xhr) {
                    alert('Error: ' + (xhr.responseJSON?.error || 'Unknown error'));
                }
            });
        }

        function loadTradeHistory() {
            $.get('/api/trade_history', function(data) {
                const a = data.analytics;
                
                const totalPnlClass = a.total_pnl >= 0 ? 'positive' : 'negative';
                const roiClass = a.roi >= 0 ? 'positive' : 'negative';
                $('#total-pnl').text('$' + a.total_pnl.toLocaleString()).attr('class', 'metric-value ' + totalPnlClass);
                $('#roi').text(a.roi + '%').attr('class', 'metric-value ' + roiClass);
                
                $('#analytics').html(`
                    <div class="analytics-card">
                        <div class="metric-label">Total Trades</div>
                        <div class="metric-value">${a.total_trades}</div>
                    </div>
                    <div class="analytics-card">
                        <div class="metric-label">Win Rate</div>
                        <div class="metric-value">${a.win_rate}%</div>
                    </div>
                    <div class="analytics-card">
                        <div class="metric-label">Sharpe Ratio</div>
                        <div class="metric-value ${a.sharpe_ratio >= 1 ? 'positive' : 'negative'}">${a.sharpe_ratio}</div>
                    </div>
                    <div class="analytics-card">
                        <div class="metric-label">Max Drawdown</div>
                        <div class="metric-value negative">${a.max_drawdown}%</div>
                    </div>
                    <div class="analytics-card">
                        <div class="metric-label">Profit Factor</div>
                        <div class="metric-value ${a.profit_factor >= 1 ? 'positive' : 'negative'}">${a.profit_factor}</div>
                    </div>
                    <div class="analytics-card">
                        <div class="metric-label">Avg Win</div>
                        <div class="metric-value positive">$${a.avg_win.toLocaleString()}</div>
                    </div>
                    <div class="analytics-card">
                        <div class="metric-label">Avg Loss</div>
                        <div class="metric-value negative">$${a.avg_loss.toLocaleString()}</div>
                    </div>
                    <div class="analytics-card">
                        <div class="metric-label">Total Fees</div>
                        <div class="metric-value">${a.total_fees}</div>
                    </div>
                `);

                const tbody = $('#trade-history tbody');
                tbody.empty();
                
                if (data.trades.length === 0) {
                    tbody.append('<tr><td colspan="9" style="text-align: center; color: #8892b0;">No trades yet</td></tr>');
                    return;
                }
                
                data.trades.forEach(trade => {
                    const pnlClass = trade.net_pnl >= 0 ? 'positive' : 'negative';
                    tbody.append(`
                        <tr>
                            <td>${trade.exit_time}</td>
                            <td><strong>${trade.side}</strong></td>
                            <td>$${trade.entry_price.toFixed(2)}</td>
                            <td>$${trade.exit_price.toFixed(2)}</td>
                            <td>${trade.quantity}</td>
                            <td>$${trade.fees.toFixed(2)}</td>
                            <td class="${pnlClass}">$${trade.net_pnl.toFixed(2)}</td>
                            <td class="${pnlClass}">${trade.pnl_percent.toFixed(2)}%</td>
                            <td>${trade.reason}</td>
                        </tr>
                    `);
                });
            });
        }

        function saveData() {
            $.post('/api/save_data', function(response) {
                if (response.success) {
                    alert('✅ Data saved successfully!');
                } else {
                    alert('❌ Failed to save data');
                }
            });
        }

        $(document).ready(function() {
            loadDashboard();
            loadActiveOrders();
            loadTradeHistory();
            
            setInterval(loadDashboard, 10000);
            setInterval(loadActiveOrders, 5000);
            setInterval(loadTradeHistory, 30000);
        });
    </script>
</body>
</html>
"""

# ============= Application Entry Point =============
if __name__ == '__main__':
    print("=" * 70)
    print(" Bitcoin Paper Trading Dashboard - ENHANCED EDITION ")
    print("=" * 70)
    print("🔧 Features:")
    print("  ✓ Data Persistence (auto-save every 5 minutes)")
    print("  ✓ Thread Safety (RLock)")
    print("  ✓ Trading Fees (0.04% per trade)")
    print("  ✓ Advanced Analytics (Sharpe, Drawdown, Profit Factor)")
    print("  ✓ Moving Averages (7, 25, 99, 200)")
    print("  ✓ Order Book Depth")
    print("  ✓ Enhanced Error Handling with Retry Logic")
    print("=" * 70)
    
    try:
        # Load existing data
        print("📂 Loading saved data...")
        load_data()
        
        # Initialize market data
        print("📊 Initializing market data...")
        ohlcv, closes = get_ohlcv_data('1d', 500)
        if ohlcv:
            with data.lock:
                data.daily_open = ohlcv['open']
                data.daily_high = ohlcv['high']
                data.daily_low = ohlcv['low']
                data.daily_close = ohlcv['close']
                data.current_price = ohlcv['close']
                data.price_history.extend(closes[-100:])  # Load last 100 prices
            print(f"✓ Current BTC Price: ${data.current_price:,.2f}")
        
        # Get funding rate
        funding = get_funding_rate()
        with data.lock:
            data.funding_rate = funding['rate']
        print(f"✓ Funding Rate: {data.funding_rate:.4f}%")
        
        # Get order book
        get_order_book(5)
        print("✓ Order book loaded")
        
        # Start WebSocket streams
        print("🔌 Starting WebSocket connections...")
        start_websockets()
        
        # Start auto-save worker
        print("💾 Starting auto-save worker (every 5 minutes)...")
        threading.Thread(target=auto_save_worker, daemon=True).start()
        
        # Give WebSockets time to connect
        time.sleep(2)
        
        print("" + "=" * 70)
        print("🚀 Server starting on http://0.0.0.0:5000")
        print("=" * 70)
        print("📱 Access from:")
        print("  • This device: http://localhost:5000")
        print("  • Other devices: http://<your-ip>:5000")
        print("⚠️  Press Ctrl+C to stop (data will be auto-saved)")
        
        # Run Flask app
        socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
        
    except KeyboardInterrupt:
        print("💾 Saving data before exit...")
        save_data()
        print("✓ Shutdown complete. See you next time!")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Error starting application: {e}")
        save_data()  # Try to save before crashing
        sys.exit(1)
