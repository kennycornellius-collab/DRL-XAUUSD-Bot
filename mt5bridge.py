import os
import sys
import time
import requests
import datetime
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

from stable_baselines3 import SAC

from features import compute_m15_features, MARKET_FEATURE_COLUMNS

SYMBOL = "XAUUSDm"
TIMEFRAME = mt5.TIMEFRAME_M15 
MAGIC_NUMBER = 777777
FIXED_LOTS = 0.01  
DEVIATION = 20    


MODEL_PATH = "./model1/sac_xauusd_week_2026-W09.zip" # Change to your best week's zip file!

DISCORD_WEBHOOK_URL = ""
DISCORD_USER_ID = ""


PEAK_BALANCE = 0.0

# MT5 bar/tick times are broker SERVER time (often UTC+2/+3 with EU daylight saving), not
# UTC. Training data is true UTC (data/xauusd_m5_histdata.csv), so live timestamps must be
# converted or session features and H1 bar boundaries drift by the broker offset. None =
# auto-detect from a fresh tick (re-checked every call, so DST switches are picked up);
# set e.g. 2 or 3 to force a fixed offset in hours.
SERVER_UTC_OFFSET_HOURS = None
_detected_offset_s = None


def server_utc_offset_seconds(server_now_s=None, utc_now_s=None):
    """Broker server-time offset from UTC in seconds, rounded to the nearest 30 min.
    Uses the latest tick's server timestamp vs the local UTC clock; only trusts it when the
    tick is fresh (within 2 min of a whole offset), otherwise keeps the last good value
    (e.g. over the weekend when the last tick is stale). Returns None if never detected."""
    global _detected_offset_s
    if SERVER_UTC_OFFSET_HOURS is not None:
        return int(SERVER_UTC_OFFSET_HOURS * 3600)
    if server_now_s is None:
        tick = mt5.symbol_info_tick(SYMBOL)
        server_now_s = tick.time if tick is not None else None
    if utc_now_s is None:
        utc_now_s = time.time()
    if server_now_s is not None:
        diff = server_now_s - utc_now_s
        off = round(diff / 1800) * 1800
        if abs(diff - off) < 120 and abs(off) <= 14 * 3600:
            _detected_offset_s = int(off)
    return _detected_offset_s

def connect_mt5():
    if not mt5.initialize():
        print("MT5 Initialization Failed")
        sys.exit()
    
    if not mt5.symbol_select(SYMBOL, True):
        print(f"Failed to select {SYMBOL}. Check your broker symbol name.")
        sys.exit()
        
    print(f"MT5 Connected. Tracking {SYMBOL} on M15.")

def send_discord_alert(message, is_alert=False):
    if not DISCORD_WEBHOOK_URL: return
    content = f"<@{DISCORD_USER_ID}> {message}" if (is_alert and DISCORD_USER_ID) else message
    try: 
        requests.post(DISCORD_WEBHOOK_URL, json={"content": content, "username": "DRL Bot"})
    except: 
        pass

def get_drl_observation():
    global PEAK_BALANCE

    # Pulled at M5 and resampled here (via compute_m15_features) rather than
    # fetched directly at M15, so the live features match training's M5-then-merge
    # pipeline instead of a different M15-native calculation. 1500 (not 1000) to leave
    # comfortable headroom past the trailing-200 window after the adx_h1 feature's own
    # ~14-hour H1 warmup (on top of the M5 indicators' own warmup) is dropped.
    # Start at position 1: position 0 is the still-forming M5 bar. Training only ever sees
    # completed bars, so live must too.
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M5, 1, 1500)
    if rates is None:
        print("Failed to get MT5 rates.")
        return None

    offset_s = server_utc_offset_seconds()
    if offset_s is None:
        print("Broker UTC offset not detected yet (no fresh tick). Set SERVER_UTC_OFFSET_HOURS to override. Waiting")
        return None

    df_m5 = pd.DataFrame(rates)
    df_m5.rename(columns={'tick_volume': 'volume'}, inplace=True)
    df_m5['timestamp'] = pd.to_datetime(df_m5['time'] - offset_s, unit='s', utc=True)

    df_m15 = compute_m15_features(df_m5)
    # Keep only fully closed M15 bars: the M15 bar starting at T needs the M5 bar starting
    # at T+10min to be in the data.
    last_m5_start = df_m5['timestamp'].max()
    df_m15 = df_m15[df_m15['timestamp'] + pd.Timedelta(minutes=10) <= last_m5_start]

    hist_df = df_m15[MARKET_FEATURE_COLUMNS].tail(200)
    if len(hist_df) < 200:
        print("Not enough clean data. Waiting")
        return None

    hist = hist_df.values.astype(np.float32)

    mins = hist.min(axis=0)
    maxs = hist.max(axis=0)
    ranges = maxs - mins
    ranges[ranges == 0] = 1e-8

    current_features = hist[-1]
    scaled = (current_features - mins) / ranges
    scaled = (scaled * 2.0) - 1.0
    scaled = np.clip(scaled, -1.0, 1.0)

    # session_sin/session_cos already lie in [-1, 1] by construction (see features.py) -
    # read directly from the latest M15 row, no rolling-window normalization.
    latest_row = df_m15.iloc[-1]
    session_sin = float(latest_row['session_sin'])
    session_cos = float(latest_row['session_cos'])

    account_info = mt5.account_info()
    if account_info is None:
        return None
        
    balance = account_info.balance
    equity = account_info.equity
    
    if balance > PEAK_BALANCE:
        PEAK_BALANCE = balance
        
    current_dd = (PEAK_BALANCE - equity) / PEAK_BALANCE if PEAK_BALANCE > 0 else 0.0

    positions = mt5.positions_get(symbol=SYMBOL, magic=MAGIC_NUMBER)
    pos_val = 0.0
    ur_pnl = 0.0
    
    if positions:
        pos = positions[0] 
        if pos.type == mt5.POSITION_TYPE_BUY:
            pos_val = 1.0
        elif pos.type == mt5.POSITION_TYPE_SELL:
            pos_val = -1.0
            
        raw_pnl = pos.profit
        ur_pnl = raw_pnl / 100.0 

    ur_pnl = np.clip(ur_pnl, -1.0, 1.0)
    dd = np.clip(current_dd, -1.0, 1.0)

    obs = np.concatenate([scaled, [pos_val, ur_pnl, dd, session_sin, session_cos]]).astype(np.float32)
    return obs, int(pos_val)

def close_all_positions():
    positions = mt5.positions_get(symbol=SYMBOL, magic=MAGIC_NUMBER)
    if not positions:
        return True
        
    for pos in positions:
        tick = mt5.symbol_info_tick(SYMBOL)
        order_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY
        price = tick.bid if pos.type == mt5.POSITION_TYPE_BUY else tick.ask
        
        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": pos.ticket,
            "symbol": SYMBOL,
            "volume": pos.volume,
            "type": order_type,
            "price": price,
            "deviation": DEVIATION,
            "magic": MAGIC_NUMBER,
            "comment": "DRL Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        res = mt5.order_send(req)
        if res.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"Failed to close position {pos.ticket}: {res.comment}")
            return False
            
    send_discord_alert("Closed existing positions to flip/flatten.")
    return True

def execute_market_order(direction):
    tick = mt5.symbol_info_tick(SYMBOL)
    if direction == 1:
        order_type = mt5.ORDER_TYPE_BUY
        price = tick.ask
        word = "LONG"
    else:
        order_type = mt5.ORDER_TYPE_SELL
        price = tick.bid
        word = "SHORT"
        
    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": FIXED_LOTS,
        "type": order_type,
        "price": price,
        "deviation": DEVIATION,
        "magic": MAGIC_NUMBER,
        "comment": "DRL Open",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    
    res = mt5.order_send(req)
    if res.retcode == mt5.TRADE_RETCODE_DONE:
        msg = f"Executed **{word}** order. Price: {price} | Lot: {FIXED_LOTS}"
        print(msg)
        send_discord_alert(msg, is_alert=True)
    else:
        print(f"Failed to open {word}: {res.comment}")

def main():
    connect_mt5()
    
    if not os.path.exists(MODEL_PATH):
        print(f"Model file not found at {MODEL_PATH}")
        sys.exit()
        
    print(f"Loading SAC Agent")
    model = SAC.load(MODEL_PATH)
    send_discord_alert("**DRL Bot Online & Monitoring M15 Candles**")

    last_candle_time = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, 1)[0]['time']
    print("Waiting for the close of the current 15m candle to start execution")

    while True:
        try:
            current_rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, 1)
            if current_rates is None: continue
            current_candle_time = current_rates[0]['time']
            
            if current_candle_time == last_candle_time:
                time.sleep(1)
                continue
                
            last_candle_time = current_candle_time
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"\n[{now_str}] New M15 Candle Formed. Calculating DRL State")

            state_data = get_drl_observation()
            if state_data is None: continue
            
            obs, current_pos = state_data
            
            action, _ = model.predict(obs, deterministic=True)
            act_val = action[0]
            
            if act_val < -0.3:
                target_pos = -1
                action_str = "SHORT"
            elif act_val > 0.3:
                target_pos = 1
                action_str = "LONG"
            else:
                target_pos = 0
                action_str = "HOLD/FLAT"
            
            print(f"NN Action Value: {act_val:+.3f} -> Target: {action_str} | Current: {current_pos}")

            if target_pos != current_pos:
                if current_pos != 0:
                    closed_ok = close_all_positions()
                    if not closed_ok:
                        continue 
                if target_pos != 0:
                    execute_market_order(target_pos)
            else:
                print("No change required. Holding state.")

        except KeyboardInterrupt:
            print("\nShutting down DRL Bot")
            send_discord_alert("**DRL Bot Manually Shut Down**")
            mt5.shutdown()
            sys.exit()
        except Exception as e:
            print(f"Runtime Error: {e}")
            time.sleep(5)

if __name__ == "__main__":
    main()