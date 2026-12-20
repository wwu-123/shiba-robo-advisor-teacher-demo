# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import robo_core as core
from chart_fonts import configure_chinese_font
import matplotlib


class RoboAdvisorCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.returns, cls.prices, cls.raw = core.load_teJ_long(
            PROJECT / "data" / "ETF_merged_daily_clean_2015-2026.csv"
        )
        cls.rf_monthly = core.load_risk_free(
            PROJECT / "data" / "央行無風險利率_理財機器人匯入版.csv"
        )
        cls.rf = core.align_risk_free(cls.returns.index, cls.rf_monthly, 0.015)

    def test_common_sample_has_five_assets(self):
        self.assertEqual(self.returns.shape[1], 5)
        self.assertEqual(set(self.returns.columns), {"006208", "00646", "00713", "00697B", "00754B"})
        self.assertEqual(self.returns.index.min().strftime("%Y-%m-%d"), "2018-10-22")
        self.assertEqual(self.returns.index.max().strftime("%Y-%m-%d"), "2026-12-18")
        self.assertFalse(self.returns.isna().any().any())

    def test_weights_sum_to_one(self):
        mu = self.returns.mean().to_numpy() * core.TRADING_DAYS
        cov = self.returns.cov().to_numpy() * core.TRADING_DAYS + np.eye(5) * 1e-8
        w = core.optimize_weights(mu, cov, float(self.rf.iloc[-1]), "utility", 2.5, 0.60)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=6)
        self.assertTrue(np.all(w >= -1e-8))
        self.assertTrue(np.all(w <= 0.600001))

    def test_questionnaire_changes_stock_bond_mix(self):
        mu = self.returns.mean().to_numpy() * core.TRADING_DAYS
        cov = self.returns.cov().to_numpy() * core.TRADING_DAYS + np.eye(5) * 1e-8
        equity_mask = np.asarray([t in {"006208", "00646", "00713"} for t in self.returns.columns])
        profile_bands = [(0.20, 0.35), (0.30, 0.45), (0.45, 0.60), (0.60, 0.75), (0.70, 0.85)]
        achieved = []
        for band in profile_bands:
            w = core.optimize_weights(mu, cov, float(self.rf.iloc[-1]), "utility", 2.5, 0.40,
                                      equity_mask=equity_mask, equity_bounds=band)
            equity_share = float(w[equity_mask].sum())
            self.assertGreaterEqual(equity_share + 1e-6, band[0])
            self.assertLessEqual(equity_share - 1e-6, band[1])
            self.assertAlmostEqual(float(w.sum()), 1.0, places=6)
            self.assertTrue(np.all(w <= 0.400001))
            achieved.append(equity_share)
        self.assertGreater(max(achieved) - min(achieved), 0.30)

    def test_ml_views_are_finite(self):
        features = core.feature_and_target_data(self.returns, horizon=20)
        pred, q, omega = core.train_ai_views(
            self.returns, features, len(self.returns)-1, 504, 20, 42
        )
        self.assertEqual(len(pred), 5)
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue(np.isfinite(omega).all())
        self.assertIn("驗證RMSE_持有期", pred.columns)
        self.assertIn("驗證MAE_持有期", pred.columns)
        self.assertIn("驗證R2", pred.columns)


    def test_initial_cash_deployment_is_logged_and_charged(self):
        dates = pd.date_range("2024-01-02", periods=2, freq="B")
        returns = pd.DataFrame([[0.01, -0.01], [0.02, 0.00]], index=dates, columns=["A", "B"])
        prices = pd.DataFrame([[10.0, 20.0], [10.1, 19.8]], index=dates, columns=["A", "B"])
        rf = pd.Series(0.015, index=dates)
        targets = {dates[0]: np.array([0.5, 0.5])}
        net, wealth, metrics, trades = core.simulate_strategy(
            returns, prices, targets, 15.0, "test", rf, initial_capital=100000.0
        )
        self.assertEqual(len(trades), 2)
        self.assertTrue((trades["交易類型"] == "期初建倉").all())
        self.assertTrue((trades["動作"] == "買入").all())
        self.assertAlmostEqual(float(trades["交易成本估計"].sum()), 150.0, places=6)
        self.assertAlmostEqual(float(net.iloc[0]), -0.0015, places=8)

    def test_matplotlib_chinese_font_configuration(self):
        # On Windows this should resolve Microsoft JhengHei or another CJK font.
        # On minimal Linux test runners it may return None, but minus signs must
        # still be configured safely and the helper must not raise an exception.
        family = configure_chinese_font()
        self.assertTrue(family is None or isinstance(family, str))
        self.assertFalse(matplotlib.rcParams["axes.unicode_minus"])

    def test_volatility_regime_is_defined(self):
        result = core.volatility_regime(self.returns, len(self.returns)-1, 504)
        self.assertIn(result[0], ["低波動", "中波動", "高波動"])
        self.assertIn(result[-1], [0.75, 1.0, 2.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
