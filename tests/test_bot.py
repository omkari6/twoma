
import unittest
from unittest.mock import MagicMock, patch
import os
import sys
import pandas as pd
import numpy as np
import json

# Add parent directory to path to import the bot
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib.util
spec = importlib.util.spec_from_file_location("bot_module", "streakl_ena_fixed (1) (1).py")
bot_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bot_module)
TwoMARunnerBot = bot_module.TwoMARunnerBot
BotConfig = bot_module.BotConfig
PositionState = bot_module.PositionState

class TestBotLogic(unittest.TestCase):
    def setUp(self):
        os.environ["BINANCE_API_KEY"] = "test"
        os.environ["BINANCE_API_SECRET"] = "test"

        self.cfg = BotConfig(symbol="BTCUSDT", dry_run=False)
        self.mock_client = MagicMock()
        self.mock_client.futures_exchange_info.return_value = {
            "symbols": [{
                "symbol": "BTCUSDT",
                "filters": [
                    {"filterType": "PRICE_FILTER", "tickSize": "0.1"},
                    {"filterType": "LOT_SIZE", "stepSize": "0.001"}
                ],
                "pricePrecision": 2
            }]
        }

        # Helper to subclass for testing to avoid full init
        class TestBot(TwoMARunnerBot):
            def __init__(self, cfg, mock_client):
                self.cfg = cfg
                self.state_file = "test_state.json"
                self.client = mock_client
                self.symbol_info = None
                self.tick_size = None
                self.step_size = None
                self.can_open_long = True
                self.can_open_short = True
                self.pos = None
                self.last_closed_kline_time_ms = None
                self.df = None
                self._dry_run_order_counter = 0
                self.candle_count = 0
                self.last_detailed_log_candle = 0

                self._init_exchange()

        self.BotClass = TestBot
        self.bot = self.BotClass(self.cfg, self.mock_client)

        # Clean up state file
        if os.path.exists("test_state.json"):
            os.remove("test_state.json")

    def tearDown(self):
        if os.path.exists("test_state.json"):
            os.remove("test_state.json")

    def test_round_price(self):
        self.assertAlmostEqual(self.bot._round_price(100.123), 100.1)
        self.assertAlmostEqual(self.bot._round_price(100.18), 100.2)

    def test_round_qty(self):
        # Python 3 rounds .5 to nearest even number
        self.assertAlmostEqual(self.bot._round_qty(1.2345), 1.234)
        self.assertAlmostEqual(self.bot._round_qty(1.2341), 1.234)
        self.assertAlmostEqual(self.bot._round_qty(1.2355), 1.236)

    def test_market_order(self):
        self.bot._market_order("BUY", 0.5002, False) # 0.5002 -> 0.500
        self.mock_client.futures_create_order.assert_called_with(
            symbol="BTCUSDT", side="BUY", type="MARKET", quantity="0.500", reduceOnly=False
        )

    def test_limit_reduce_only(self):
        self.bot._limit_reduce_only("SELL", 0.5006, 50000.123)
        self.mock_client.futures_create_order.assert_called_with(
            symbol="BTCUSDT", side="SELL", type="LIMIT", timeInForce="GTC",
            quantity="0.501", price="50000.10", reduceOnly=True
        )

    def test_stop_market_close_position(self):
        self.bot._stop_market_close_position("SELL", 49000.0)
        self.mock_client.futures_create_algo_order.assert_called_with(
            symbol="BTCUSDT", side="SELL", type="STOP_MARKET", algoType="CONDITIONAL",
            triggerPrice="49000.00", closePosition=True, workingType="MARK_PRICE"
        )

    def test_load_save_state(self):
        self.bot.pos = PositionState(
            side="LONG", entry_price=100.0, qty0=1.0, peak=105.0, trough=100.0
        )
        self.bot._save_state()

        # New bot instance to load state
        bot2 = self.BotClass(self.cfg, self.mock_client)
        bot2._load_state()

        self.assertIsNotNone(bot2.pos)
        self.assertEqual(bot2.pos.side, "LONG")
        self.assertEqual(bot2.pos.entry_price, 100.0)

    def test_ma_touch_reset(self):
        ma_fast = 100.0
        ma_slow = 102.0

        candle = pd.Series({
            "high": 101.0,
            "low": 99.0,
            "close": 100.5
        })

        self.bot.can_open_long = False
        self.bot.can_open_short = False

        self.bot._ma_touch_reset(candle, ma_fast, ma_slow)

        self.assertTrue(self.bot.can_open_long)
        self.assertTrue(self.bot.can_open_short)

    def test_no_touch_reset(self):
        ma_fast = 100.0
        ma_slow = 102.0

        candle = pd.Series({
            "high": 105.0,
            "low": 103.0,
            "close": 104.0
        })

        self.bot.can_open_long = False
        self.bot.can_open_short = False

        self.bot._ma_touch_reset(candle, ma_fast, ma_slow)

        self.assertFalse(self.bot.can_open_long)
        self.assertFalse(self.bot.can_open_short)

if __name__ == "__main__":
    unittest.main()
