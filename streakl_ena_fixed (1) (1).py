#!/usr/bin/env python3
"""
Two-MA Band Breakout + TP1/TP2 + Runner (MA50 after TP2) for Binance USDM Perp Futures
FIXED VERSION - All bugs corrected + Enhanced Logging

Timeframe: 5m (signals evaluated on CLOSED candles)
MAs:
  - MA_fast = SMA(220h) on 5m closes  => 220*12 = 2640 bars
  - MA_slow = SMA(540h) on 5m closes  => 540*12 = 6480 bars
  - MA_50h  = SMA(50h)  on 5m closes  =>  50*12 =  600 bars

Entry (buffer only on opening):
  - Long  if close > max(MA_fast, MA_slow) * (1 + buffer) and can_open_long
  - Short if close < min(MA_fast, MA_slow) * (1 - buffer) and can_open_short

MA-touch reset (permission reset):
  - If candle wick OR close touches either MA_fast or MA_slow => can_open_long = can_open_short = True

Exits:
  - If close between the two MAs => close position (market)
  - If close on opposite side of BOTH MAs => close and immediately flip to opposite (market close then market open)
  - TP1: 20% at +15% (reduce-only limit)
  - TP2: 30% at +25% (reduce-only limit)
  - After TP2 FILLED => activate MA50 runner exit:
      * long exits if close < MA_50h
      * short exits if close > MA_50h
  - Protection: hard SL 1.5% + trailing-stop 3% w/ breakeven lock, combined into a single STOP_MARKET
      * long stop = max(hard_sl, min(entry, peak*0.97))
      * short stop = min(hard_sl, max(entry, trough*1.03))
"""

import os
import time
import json
import logging
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
from binance.client import Client
from binance.exceptions import BinanceAPIException

# ----
# Logging
# ----
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("two_ma_runner_bot")


# ----
# Config / State
# ----
def get_state_file(symbol: str) -> str:
    """Generate symbol-specific state file name"""
    return f"two_ma_runner_state_{symbol}.json"


@dataclass
class BotConfig:
    symbol: str = "SPXUSDT"          # <-- set correct Binance Futures symbol
    timeframe: str = "5m"
    leverage: int = 3
    margin_type: str = "ISOLATED"    # or "CROSSED"

    # sizing
    notional_usdt: float = 250.0     # position notional per entry

    # strategy params
    buffer_pct: float = 0.013        # 1.3%
    hard_sl_pct: float = 0.015       # 1.5%
    trail_pct: float = 0.03          # 3% trailing with breakeven lock

    # take profits
    tp1_pct: float = 0.15
    tp1_split: float = 0.20
    tp2_pct: float = 0.25
    tp2_split: float = 0.30

    # MA settings (hours)
    ma_fast_hours: int = 220
    ma_slow_hours: int = 540
    ma50_hours: int = 50

    poll_seconds: int = 2

    # Enhanced logging
    detailed_logging: bool = True
    log_interval_candles: int = 12  # Log detailed status every N candles (12 = 1 hour on 5m)

    # safer switch: if True, no orders are sent; actions are logged only
    dry_run: bool = False


@dataclass
class PositionState:
    side: str                    # "LONG" or "SHORT"
    entry_price: float
    qty0: float                  # initial base-asset quantity (approx)
    peak: float                  # highest price since entry (long)
    trough: float                # lowest price since entry (short)
    tp1_order_id: Optional[int] = None
    tp2_order_id: Optional[int] = None
    stop_order_id: Optional[int] = None
    ma50_active: bool = False    # activates after TP2 filled
    tp1_filled: bool = False     # track TP1 status
    tp2_filled: bool = False     # track TP2 status
    current_sl_price: float = 0.0  # current stop loss price

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ----
# Bot
# ----
class TwoMARunnerBot:
    def __init__(self, cfg: BotConfig):
        self.cfg = cfg
        self.state_file = get_state_file(cfg.symbol)
        api_key = os.getenv("BINANCE_API_KEY", "")
        api_secret = os.getenv("BINANCE_API_SECRET", "")
        if not api_key or not api_secret:
            raise ValueError("Set BINANCE_API_KEY and BINANCE_API_SECRET env vars.")

        self.client = Client(api_key, api_secret)
        self.symbol_info = None
        self.tick_size = None
        self.step_size = None
        self.qty_precision = None

        # permissions (MA-touch resets these)
        self.can_open_long = True
        self.can_open_short = True

        # runtime state
        self.pos: Optional[PositionState] = None
        self.last_closed_kline_time_ms: Optional[int] = None

        # price history dataframe (5m)
        self.df: Optional[pd.DataFrame] = None

        # dry run order counter for unique IDs
        self._dry_run_order_counter = 0

        # Enhanced logging tracking
        self.candle_count = 0
        self.last_detailed_log_candle = 0

        self._init_exchange()
        self._load_state()
        self._bootstrap_history()

    # ---- Exchange helpers ----
    def _init_exchange(self):
        self.client.futures_ping()
        info = self.client.futures_exchange_info()
        for s in info["symbols"]:
            if s["symbol"] == self.cfg.symbol:
                self.symbol_info = s
                break
        if not self.symbol_info:
            raise ValueError(f"Symbol not found on Binance Futures: {self.cfg.symbol}")

        for f in self.symbol_info["filters"]:
            if f["filterType"] == "PRICE_FILTER":
                self.tick_size = float(f["tickSize"])
            if f["filterType"] == "LOT_SIZE":
                self.step_size = float(f["stepSize"])

        if self.step_size:
            # simple logic: count decimals in step_size string
            # e.g. "0.001" -> 3 decimals. "1" -> 0.
            # Convert to formatted string to avoid scientific notation
            s = f"{self.step_size:.8f}".rstrip("0")
            if "." in s:
                self.qty_precision = len(s.split(".")[1])
            else:
                self.qty_precision = 0
        else:
            self.qty_precision = 3 # default fallback

        # margin type
        try:
            self.client.futures_change_margin_type(symbol=self.cfg.symbol, marginType=self.cfg.margin_type)
        except BinanceAPIException as e:
            # -4046 = no need to change
            if getattr(e, "code", None) != -4046:
                log.warning(f"Margin type set failed: {e}")

        # leverage (only if no position)
        try:
            pos_amt = self._get_position_amt()
            if abs(pos_amt) < 1e-12:
                self.client.futures_change_leverage(symbol=self.cfg.symbol, leverage=self.cfg.leverage)
        except BinanceAPIException as e:
            log.warning(f"Leverage set failed: {e}")

        log.info(f"Loaded symbol={self.cfg.symbol} tick={self.tick_size} step={self.step_size}")

    def _round_price(self, p: float) -> float:
        if not self.tick_size:
            return float(p)
        return round(p / self.tick_size) * self.tick_size

    def _round_qty(self, q: float) -> float:
        if not self.step_size:
            return float(q)
        return round(q / self.step_size) * self.step_size

    def _format_qty(self, q: float) -> str:
        q = self._round_qty(q)
        if self.qty_precision is None:
            return str(q)
        return f"{q:.{self.qty_precision}f}"

    # ---- Binance position / orders ----
    def _get_position_amt(self) -> float:
        positions = self.client.futures_position_information(symbol=self.cfg.symbol)
        for p in positions:
            if p["symbol"] == self.cfg.symbol:
                return float(p["positionAmt"])
        return 0.0

    def _cancel_order(self, order_id: int):
        """Cancel a specific regular order"""
        if self.cfg.dry_run:
            log.info(f"[DRY] cancel_order {order_id}")
            return
        if order_id is None or order_id < 0:
            return
        try:
            self.client.futures_cancel_order(symbol=self.cfg.symbol, orderId=order_id)
        except BinanceAPIException as e:
            log.warning(f"Cancel order {order_id} failed: {e}")

    def _cancel_algo_order(self, algo_id: int):
        """Cancel a specific algo order"""
        if self.cfg.dry_run:
            log.info(f"[DRY] cancel_algo_order {algo_id}")
            return
        if algo_id is None or algo_id < 0:
            return
        try:
            self.client.futures_cancel_algo_order(symbol=self.cfg.symbol, algoId=algo_id)
        except BinanceAPIException as e:
            log.warning(f"Cancel algo order {algo_id} failed: {e}")

    def _cancel_all_orders(self):
        if self.cfg.dry_run:
            log.info("[DRY] cancel_all_open_orders")
            return
        try:
            self.client.futures_cancel_all_open_orders(symbol=self.cfg.symbol)
            self.client.futures_cancel_all_algo_open_orders(symbol=self.cfg.symbol)
        except BinanceAPIException as e:
            log.warning(f"Cancel all orders failed: {e}")

    def _market_order(self, side: str, qty: float, reduce_only: bool):
        # We need to round qty but also format it to string to avoid float precision issues
        qty_str = self._format_qty(qty)
        qty_val = float(qty_str) # for check
        if qty_val <= 0:
            return None
        if self.cfg.dry_run:
            log.info(f"[DRY] MARKET {side} qty={qty_str} reduceOnly={reduce_only}")
            return {"orderId": -1}

        return self.client.futures_create_order(
            symbol=self.cfg.symbol,
            side=side,
            type="MARKET",
            quantity=qty_str,
            reduceOnly=reduce_only
        )

    def _limit_reduce_only(self, side: str, qty: float, price: float) -> Optional[int]:
        qty_str = self._format_qty(qty)
        qty_val = float(qty_str)
        price = self._round_price(price)
        if qty_val <= 0:
            return None

        if self.cfg.dry_run:
            self._dry_run_order_counter -= 1
            log.info(f"[DRY] LIMIT {side} qty={qty_str} price={price} reduceOnly=True -> ID={self._dry_run_order_counter}")
            return self._dry_run_order_counter

        o = self.client.futures_create_order(
            symbol=self.cfg.symbol,
            side=side,
            type="LIMIT",
            timeInForce="GTC",
            quantity=qty_str,
            price=f"{price:.{self.symbol_info['pricePrecision']}f}",
            reduceOnly=True
        )
        return int(o["orderId"])

    def _stop_market_close_position(self, side: str, stop_price: float) -> Optional[int]:
        stop_price = self._round_price(stop_price)
        if self.cfg.dry_run:
            self._dry_run_order_counter -= 1
            log.info(f"[DRY] STOP_MARKET {side} stopPrice={stop_price} closePosition=True -> ID={self._dry_run_order_counter}")
            return self._dry_run_order_counter

        # Must use Algo Order endpoint for STOP_MARKET
        o = self.client.futures_create_algo_order(
            symbol=self.cfg.symbol,
            side=side,
            type="STOP_MARKET",
            algoType="CONDITIONAL",
            triggerPrice=f"{stop_price:.{self.symbol_info['pricePrecision']}f}",
            closePosition=True,
            workingType="MARK_PRICE"
        )
        # Algo orders return 'algoId', not 'orderId' immediately if it's pending?
        # Response example: {"algoId": ..., "clientAlgoId": ...}
        # We need to return an ID. standard logic uses int(o["orderId"]).
        # Check response structure.
        return int(o.get("algoId") or o.get("orderId") or 0)

    def _order_status(self, order_id: int) -> Optional[str]:
        if order_id is None or order_id < 0:
            return None
        if self.cfg.dry_run:
            # In dry run, simulate orders never fill
            return "NEW"
        try:
            o = self.client.futures_get_order(symbol=self.cfg.symbol, orderId=order_id)
            return o.get("status")
        except BinanceAPIException:
            return None

    # ---- Data helpers ----
    @staticmethod
    def _klines_to_df(klines: List[List[Any]]) -> pd.DataFrame:
        df = pd.DataFrame(klines, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbbv", "tbqv", "ignore"
        ])
        df["open_time"] = df["open_time"].astype(np.int64)
        df["close_time"] = df["close_time"].astype(np.int64)
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = df[c].astype(float)
        return df[["open_time", "close_time", "open", "high", "low", "close", "volume"]]

    def _fetch_last_n_klines(self, interval: str, n: int) -> pd.DataFrame:
        # Binance limit per call is 1500; paginate backwards using endTime
        out: List[List[Any]] = []
        end_time = None
        while len(out) < n:
            need = min(1500, n - len(out))
            batch = self.client.futures_klines(
                symbol=self.cfg.symbol,
                interval=interval,
                limit=need,
                endTime=end_time
            )
            if not batch:
                break
            out = batch + out
            end_time = batch[0][0] - 1  # before earliest open_time in batch
            time.sleep(0.05)
        df = self._klines_to_df(out)
        return df

    def _compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        bars_per_hour = 60 // 5
        fast = self.cfg.ma_fast_hours * bars_per_hour
        slow = self.cfg.ma_slow_hours * bars_per_hour
        ma50 = self.cfg.ma50_hours * bars_per_hour

        df = df.copy()
        df["ma_fast"] = df["close"].rolling(fast, min_periods=fast).mean()
        df["ma_slow"] = df["close"].rolling(slow, min_periods=slow).mean()
        df["ma50"] = df["close"].rolling(ma50, min_periods=ma50).mean()
        return df

    def _bootstrap_history(self):
        bars_per_hour = 60 // 5
        need = self.cfg.ma_slow_hours * bars_per_hour + 200  # headroom
        log.info(f"Bootstrapping {need}x 5m candles for MAs ...")
        df = self._fetch_last_n_klines(self.cfg.timeframe, need)

        # Use only CLOSED candles: last candle may be in-progress; safest is to drop last row
        if len(df) >= 2:
            df = df.iloc[:-1].copy()

        df = self._compute_indicators(df)
        self.df = df

        if self.last_closed_kline_time_ms is None and len(df) > 0:
            self.last_closed_kline_time_ms = int(df["close_time"].iloc[-1])

    def _get_latest_closed_5m(self) -> Optional[pd.Series]:
        # fetch last 2; use the second last as last closed candle
        kl = self.client.futures_klines(symbol=self.cfg.symbol, interval=self.cfg.timeframe, limit=2)
        df2 = self._klines_to_df(kl)
        if len(df2) < 2:
            return None
        closed = df2.iloc[-2]
        
        # Verify it's actually closed
        now_ms = int(time.time() * 1000)
        if int(closed["close_time"]) >= now_ms:
            return None
        
        return closed

    # ---- Strategy logic ----
    def _ma_touch_reset(self, candle: pd.Series, ma_fast: float, ma_slow: float):
        h = float(candle["high"]); l = float(candle["low"]); c = float(candle["close"])
        if not np.isfinite(ma_fast) or not np.isfinite(ma_slow):
            return

        def close_touches(x, ma):
            eps = max(1e-10, abs(ma) * 1e-6)
            return abs(x - ma) <= eps

        wick_touch = (l <= ma_fast <= h) or (l <= ma_slow <= h)
        close_touch = close_touches(c, ma_fast) or close_touches(c, ma_slow)

        if wick_touch or close_touch:
            old_long = self.can_open_long
            old_short = self.can_open_short
            self.can_open_long = True
            self.can_open_short = True
            if not old_long or not old_short:
                log.info(f"[MA TOUCH RESET] Permissions reset: can_open_long={self.can_open_long}, can_open_short={self.can_open_short}")

    def _band_values(self, ma_fast: float, ma_slow: float) -> Tuple[float, float]:
        lo = float(min(ma_fast, ma_slow))
        hi = float(max(ma_fast, ma_slow))
        return lo, hi

    def _combined_stop_price(self, side: str, entry: float, peak: float, trough: float) -> float:
        # hard stop
        if side == "LONG":
            hard = entry * (1 - self.cfg.hard_sl_pct)
            raw = peak * (1 - self.cfg.trail_pct)
            tsl = min(entry, raw)  # breakeven lock
            stop = max(hard, tsl)  # tighter for longs is higher stop
        else:
            hard = entry * (1 + self.cfg.hard_sl_pct)
            raw = trough * (1 + self.cfg.trail_pct)
            tsl = max(entry, raw)  # breakeven lock
            stop = min(hard, tsl)  # tighter for shorts is lower stop
        return float(stop)

    def _sync_internal_position_from_exchange(self):
        amt = self._get_position_amt()
        if abs(amt) < 1e-12:
            if self.pos is not None:
                log.info("Position closed on exchange; clearing local state")
            self.pos = None
            return

        if self.pos is None:
            # reconstruct minimal state
            positions = self.client.futures_position_information(symbol=self.cfg.symbol)
            entry_price = None
            for p in positions:
                if p["symbol"] == self.cfg.symbol:
                    entry_price = float(p["entryPrice"])
                    break
            side = "LONG" if amt > 0 else "SHORT"
            entry = float(entry_price) if entry_price and entry_price > 0 else float("nan")
            qty0 = abs(amt)
            # Calculate initial stop price
            initial_stop = self._combined_stop_price(side, entry, entry, entry)
            self.pos = PositionState(
                side=side,
                entry_price=entry,
                qty0=qty0,
                peak=entry,
                trough=entry,
                tp1_order_id=None,
                tp2_order_id=None,
                stop_order_id=None,
                ma50_active=False,
                tp1_filled=False,
                tp2_filled=False,
                current_sl_price=initial_stop,
            )
            log.warning("Detected an open position on exchange but no local state; reconstructed basic state.")

    def _place_entry_orders(self, side: str, entry_price: float):
        # size
        qty = self.cfg.notional_usdt / entry_price
        qty = self._round_qty(qty)
        if qty <= 0:
            raise ValueError("Computed qty <= 0; check symbol step size / notional.")

        # Validate minimum notional
        if self.cfg.notional_usdt < 10:
            log.warning("Notional size may be below Binance minimum (~$10)")

        # open market
        order_side = "BUY" if side == "LONG" else "SELL"
        self._market_order(order_side, qty, reduce_only=False)

        # Calculate initial stop price
        initial_stop = self._combined_stop_price(side, entry_price, entry_price, entry_price)
        
        # create local pos
        self.pos = PositionState(
            side=side,
            entry_price=entry_price,
            qty0=qty,
            peak=entry_price,
            trough=entry_price,
            ma50_active=False,
            tp1_filled=False,
            tp2_filled=False,
            current_sl_price=initial_stop,
        )

        # set permissions
        if side == "LONG":
            self.can_open_long = False
        else:
            self.can_open_short = False

        # place TP orders
        tp1_qty = qty * self.cfg.tp1_split
        tp2_qty = qty * self.cfg.tp2_split
        if side == "LONG":
            tp1_price = entry_price * (1 + self.cfg.tp1_pct)
            tp2_price = entry_price * (1 + self.cfg.tp2_pct)
            tp_side = "SELL"
        else:
            tp1_price = entry_price * (1 - self.cfg.tp1_pct)
            tp2_price = entry_price * (1 - self.cfg.tp2_pct)
            tp_side = "BUY"

        self.pos.tp1_order_id = self._limit_reduce_only(tp_side, tp1_qty, tp1_price)
        self.pos.tp2_order_id = self._limit_reduce_only(tp_side, tp2_qty, tp2_price)

        # place initial combined stop
        stop_side = "SELL" if side == "LONG" else "BUY"
        self.pos.stop_order_id = self._stop_market_close_position(stop_side, initial_stop)

        log.info(f"OPEN {side} entry={entry_price:.6f} qty={qty} | TP1@{tp1_price:.6f} TP2@{tp2_price:.6f} STOP@{initial_stop:.6f}")

    def _close_position_market(self, reason: str):
        amt = self._get_position_amt()
        if abs(amt) < 1e-12:
            self.pos = None
            return

        # cancel working orders first (TP/STOP)
        self._cancel_all_orders()

        # close
        side = "SELL" if amt > 0 else "BUY"
        self._market_order(side, abs(amt), reduce_only=True)

        log.info(f"CLOSE position reason={reason}")
        self.pos = None

    def _flip_position(self, candle_close: float):
        # close current then open opposite immediately
        if not self.pos:
            return
        cur_side = self.pos.side
        new_side = "SHORT" if cur_side == "LONG" else "LONG"

        self._close_position_market(reason="flip_close")
        
        # Check permissions before flip to prevent immediate flip-backs
        if new_side == "LONG" and not self.can_open_long:
            log.info(f"[FLIP BLOCKED] Cannot open LONG - permission denied")
            return
        if new_side == "SHORT" and not self.can_open_short:
            log.info(f"[FLIP BLOCKED] Cannot open SHORT - permission denied")
            return
        
        # Open opposite position
        self._place_entry_orders(new_side, candle_close)

    def _log_detailed_status(self, c: float, ma_fast: float, ma_slow: float, ma50: float, 
                    lo: float, hi: float, long_level: float, short_level: float):
        """Log detailed market status for monitoring"""
        
        log.info("=" * 100)
        log.info(f"📊 MARKET STATUS - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        log.info("=" * 100)
        
        # Current price and MAs
        log.info(f"💰 Current Price: {c:.6f}")
        log.info(f"📈 MA Fast (220h): {ma_fast:.6f}")
        log.info(f"📉 MA Slow (540h): {ma_slow:.6f}")
        log.info(f"🎯 MA50 (50h):     {ma50:.6f}" if np.isfinite(ma50) else "🎯 MA50 (50h):     N/A")
        
        # Band information
        log.info(f"")
        log.info(f"📊 MA BANDS:")
        log.info(f"   Lower Band: {lo:.6f}")
        log.info(f"   Upper Band: {hi:.6f}")
        log.info(f"   Band Width: {((hi - lo) / lo * 100):.3f}%")
        
        # Price position relative to bands
        if c > hi:
            position = "ABOVE UPPER BAND"
            dist_pct = ((c - hi) / hi * 100)
            log.info(f"   Price Position: {position} (+{dist_pct:.3f}%)")
        elif c < lo:
            position = "BELOW LOWER BAND"
            dist_pct = ((lo - c) / lo * 100)
            log.info(f"   Price Position: {position} (-{dist_pct:.3f}%)")
        else:
            position = "BETWEEN BANDS"
            log.info(f"   Price Position: {position}")
        
        # Entry levels
        log.info(f"")
        log.info(f"🎯 ENTRY LEVELS (with {self.cfg.buffer_pct*100:.1f}% buffer):")
        long_dist = ((long_level - c) / c * 100)
        short_dist = ((c - short_level) / c * 100)
        
        if long_dist > 0:
            log.info(f"   🟢 LONG Entry:  {long_level:.6f} (need +{long_dist:.3f}% move)")
        else:
            log.info(f"   🟢 LONG Entry:  {long_level:.6f} (TRIGGERED! {long_dist:.3f}%)")
            
        if short_dist > 0:
            log.info(f"   🔴 SHORT Entry: {short_level:.6f} (need -{short_dist:.3f}% move)")
        else:
            log.info(f"   🔴 SHORT Entry: {short_level:.6f} (TRIGGERED! {short_dist:.3f}%)")
        
        # Permissions
        log.info(f"")
        log.info(f"🔐 PERMISSIONS:")
        log.info(f"   Can Open Long:  {'✅ YES' if self.can_open_long else '❌ NO'}")
        log.info(f"   Can Open Short: {'✅ YES' if self.can_open_short else '❌ NO'}")
        
        # Position status
        log.info(f"")
        if self.pos:
            log.info(f"📍 POSITION: {self.pos.side}")
            log.info(f"   Entry Price: {self.pos.entry_price:.6f}")
            
            if self.pos.side == "LONG":
                pnl_pct = ((c - self.pos.entry_price) / self.pos.entry_price * 100)
                log.info(f"   Current P&L: {pnl_pct:+.2f}%")
                log.info(f"   Peak Price:  {self.pos.peak:.6f}")
            else:
                pnl_pct = ((self.pos.entry_price - c) / self.pos.entry_price * 100)
                log.info(f"   Current P&L: {pnl_pct:+.2f}%")
                log.info(f"   Trough Price: {self.pos.trough:.6f}")
            
            log.info(f"   Stop Loss:   {self.pos.current_sl_price:.6f}")
            log.info(f"   TP1 Filled:  {'✅' if self.pos.tp1_filled else '⏳'}")
            log.info(f"   TP2 Filled:  {'✅' if self.pos.tp2_filled else '⏳'}")
            log.info(f"   MA50 Active: {'✅' if self.pos.ma50_active else '❌'}")
        else:
            log.info(f"📍 POSITION: FLAT (No position)")
        
        log.info("=" * 100)

    def on_new_closed_candle(self, candle: pd.Series):
        # Increment candle counter
        self.candle_count += 1
        
        # append candle into history and compute indicators
        assert self.df is not None
        new_row = pd.DataFrame([candle.to_dict()])
        self.df = pd.concat([self.df, new_row], ignore_index=True)

        # keep last N rows
        keep_n = self.cfg.ma_slow_hours * (60 // 5) + 300
        if len(self.df) > keep_n:
            self.df = self.df.iloc[-keep_n:].reset_index(drop=True)

        self.df = self._compute_indicators(self.df)

        last = self.df.iloc[-1]
        c = float(last["close"])
        h = float(last["high"])
        l = float(last["low"])
        ma_fast = float(last["ma_fast"]) if np.isfinite(last["ma_fast"]) else np.nan
        ma_slow = float(last["ma_slow"]) if np.isfinite(last["ma_slow"]) else np.nan
        ma50 = float(last["ma50"]) if np.isfinite(last["ma50"]) else np.nan

        # need both band MAs
        if not (np.isfinite(ma_fast) and np.isfinite(ma_slow)):
            return

        # touch reset (always evaluated)
        self._ma_touch_reset(last, ma_fast, ma_slow)

        lo, hi = self._band_values(ma_fast, ma_slow)
        between = (lo < c < hi)

        # Calculate entry levels
        long_level = hi * (1 + self.cfg.buffer_pct)
        short_level = lo * (1 - self.cfg.buffer_pct)

        # Enhanced logging at intervals or when position exists
        should_log_detailed = (
            self.cfg.detailed_logging and 
            (self.candle_count - self.last_detailed_log_candle >= self.cfg.log_interval_candles or self.pos is not None)
        )
        
        if should_log_detailed:
            self._log_detailed_status(c, ma_fast, ma_slow, ma50, lo, hi, long_level, short_level)
            self.last_detailed_log_candle = self.candle_count

        # sync pos from exchange (in case TP/STOP filled)
        self._sync_internal_position_from_exchange()

        # if we have a position, manage it
        if self.pos is not None:
            # update peak/trough for stop calc
            if self.pos.side == "LONG":
                self.pos.peak = max(self.pos.peak, h)
            else:
                self.pos.trough = min(self.pos.trough, l)

            # detect TP fills
            tp1_status = self._order_status(self.pos.tp1_order_id) if self.pos.tp1_order_id else None
            tp2_status = self._order_status(self.pos.tp2_order_id) if self.pos.tp2_order_id else None
            
            if tp1_status in ["FILLED", "PARTIALLY_FILLED"] and not self.pos.tp1_filled:
                self.pos.tp1_filled = True
                log.info(f"✅ [TP1 FILLED] {self.pos.side} TP1 executed at ~{c:.6f}")
            
            if tp2_status in ["FILLED", "PARTIALLY_FILLED"] and not self.pos.tp2_filled:
                self.pos.tp2_filled = True
                self.pos.ma50_active = True
                log.info(f"✅ [TP2 FILLED] {self.pos.side} TP2 executed at ~{c:.6f} - MA50 runner exit now active")

            # band exits first
            if between:
                log.info(f"⚠️ [BETWEEN BANDS EXIT] Price {c:.6f} is between bands [{lo:.6f}, {hi:.6f}]")
                self._close_position_market("between_close")
                self._save_state()
                return

            opposite = (self.pos.side == "LONG" and c < lo) or (self.pos.side == "SHORT" and c > hi)
            if opposite:
                log.info(f"🔄 [FLIP SIGNAL] Price crossed to opposite side of bands")
                self._flip_position(candle_close=c)
                self._save_state()
                return

            # MA50 runner exit only after TP2
            if self.pos.ma50_active and np.isfinite(ma50):
                if self.pos.side == "LONG" and c < ma50:
                    log.info(f"🎯 [MA50 EXIT] LONG position: price {c:.6f} < MA50 {ma50:.6f}")
                    self._close_position_market("runner_ma50_close")
                    self._save_state()
                    return
                if self.pos.side == "SHORT" and c > ma50:
                    log.info(f"🎯 [MA50 EXIT] SHORT position: price {c:.6f} > MA50 {ma50:.6f}")
                    self._close_position_market("runner_ma50_close")
                    self._save_state()
                    return

            # update combined stop (tighten only)
            new_stop = self._combined_stop_price(
                side=self.pos.side,
                entry=self.pos.entry_price,
                peak=self.pos.peak,
                trough=self.pos.trough,
            )

            # Only update stop if it has tightened
            should_update = False
            if self.pos.side == "LONG":
                # For longs, tighter means higher stop
                if new_stop > self.pos.current_sl_price:
                    should_update = True
            else:
                # For shorts, tighter means lower stop
                if new_stop < self.pos.current_sl_price:
                    should_update = True

            if should_update:
                try:
                    # Cancel only the old stop order
                    self._cancel_algo_order(self.pos.stop_order_id)
                    
                    # Place new stop
                    stop_side = "SELL" if self.pos.side == "LONG" else "BUY"
                    self.pos.stop_order_id = self._stop_market_close_position(stop_side, new_stop)
                    
                    old_stop = self.pos.current_sl_price
                    self.pos.current_sl_price = new_stop
                    log.info(f"🔒 [STOP UPDATED] {self.pos.side} stop tightened: {old_stop:.6f} -> {new_stop:.6f}")
                except Exception as e:
                    log.warning(f"Stop update failed: {e}")

            # Compact position status log (only when not doing detailed log)
            if not should_log_detailed:
                if self.pos.side == "LONG":
                    pnl_pct = ((c - self.pos.entry_price) / self.pos.entry_price * 100)
                else:
                    pnl_pct = ((self.pos.entry_price - c) / self.pos.entry_price * 100)
                
                log.info(
                    f"📊 {self.pos.side} | Price: {c:.6f} | P&L: {pnl_pct:+.2f}% | "
                    f"Stop: {self.pos.current_sl_price:.6f} | MA50: {'✅' if self.pos.ma50_active else '❌'}"
                )

            self._save_state()
            return

        # flat: check entry
        if c > long_level and self.can_open_long:
            log.info(f"🚀 [LONG ENTRY SIGNAL] Price {c:.6f} > Long Level {long_level:.6f}")
            self._place_entry_orders("LONG", entry_price=c)
            self._save_state()
            return

        if c < short_level and self.can_open_short:
            log.info(f"🚀 [SHORT ENTRY SIGNAL] Price {c:.6f} < Short Level {short_level:.6f}")
            self._place_entry_orders("SHORT", entry_price=c)
            self._save_state()
            return

        # otherwise do nothing - compact status log
        if not should_log_detailed:
            log.info(f"⏳ Monitoring | Price: {c:.6f} | To LONG: {((long_level - c) / c * 100):+.3f}% | To SHORT: {((c - short_level) / c * 100):+.3f}%")
        
        self._save_state()

    # ---- Persistence ----
    def _load_state(self):
        try:
            with open(self.state_file, "r") as f:
                s = json.load(f)
            self.can_open_long = bool(s.get("can_open_long", True))
            self.can_open_short = bool(s.get("can_open_short", True))
            self.last_closed_kline_time_ms = s.get("last_closed_kline_time_ms", None)
            pos = s.get("pos", None)
            if pos:
                self.pos = PositionState(**pos)
            log.info(f"Loaded state from {self.state_file}")
        except FileNotFoundError:
            log.info("No prior state file; starting fresh.")
        except Exception as e:
            log.warning(f"Failed to load state: {e}")

    def _save_state(self):
        try:
            s = {
                "can_open_long": self.can_open_long,
                "can_open_short": self.can_open_short,
                "last_closed_kline_time_ms": self.last_closed_kline_time_ms,
                "pos": self.pos.to_dict() if self.pos else None,
            }
            with open(self.state_file, "w") as f:
                json.dump(s, f, indent=2)
        except Exception as e:
            log.warning(f"Failed to save state: {e}")

    # ---- Main loop ----
    def run(self):
        log.info("=" * 100)
        log.info(f"🤖 TWO-MA RUNNER BOT STARTED")
        log.info("=" * 100)
        log.info(f"Symbol: {self.cfg.symbol}")
        log.info(f"State File: {self.state_file}")
        log.info(f"Timeframe: {self.cfg.timeframe}")
        log.info(f"Dry Run: {self.cfg.dry_run}")
        log.info(f"Detailed Logging: {self.cfg.detailed_logging} (every {self.cfg.log_interval_candles} candles)")
        log.info("=" * 100)
        
        while True:
            try:
                closed = self._get_latest_closed_5m()
                if closed is None:
                    time.sleep(self.cfg.poll_seconds)
                    continue

                close_time_ms = int(closed["close_time"])
                if self.last_closed_kline_time_ms is None or close_time_ms > self.last_closed_kline_time_ms:
                    self.last_closed_kline_time_ms = close_time_ms
                    self.on_new_closed_candle(closed)

                time.sleep(self.cfg.poll_seconds)

            except KeyboardInterrupt:
                log.info("\n" + "=" * 100)
                log.info("🛑 Bot stopped by user")
                log.info("=" * 100)
                break
            except Exception as e:
                log.exception(f"❌ Loop error: {e}")
                time.sleep(5)


if __name__ == "__main__":
    cfg = BotConfig(
        symbol="SPXUSDT",        # <-- CHANGE if needed (e.g., "1000SPXUSDT")
        leverage=3,
        notional_usdt=250.0,
        buffer_pct=0.013,
        hard_sl_pct=0.015,
        trail_pct=0.03,
        tp1_pct=0.15, tp1_split=0.20,
        tp2_pct=0.25, tp2_split=0.30,
        detailed_logging=True,   # <-- Enable detailed logging
        log_interval_candles=12, # <-- Log every 12 candles (1 hour on 5m)
        dry_run=False,            # <-- set False to enable live orders
    )
    TwoMARunnerBot(cfg).run()