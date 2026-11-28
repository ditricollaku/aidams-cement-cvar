"""
Basic unit tests for the model's building blocks. Run from the repo root with:
    pixi run test
(or: python -m unittest discover -s tests -v)
They use no data files, so they run in a second.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config as cfg  # noqa: E402
from src.cvar_model import abated_share, get_free_allocation_share, pass_through_for  # noqa: E402
from src.emissions_model import _known_path_share_pct  # noqa: E402
from src.uncertainty import fit_predict  # noqa: E402


class TestFreeAllocation(unittest.TestCase):
    def test_eu_cbam_factor_only(self):
        self.assertAlmostEqual(get_free_allocation_share("DEU", 2026, "Net Zero 2050", benchmark=False), 0.975)
        self.assertAlmostEqual(get_free_allocation_share("DEU", 2030, "Net Zero 2050", benchmark=False), 0.515)
        self.assertEqual(get_free_allocation_share("DEU", 2034, "Net Zero 2050", benchmark=False), 0.0)
        self.assertEqual(get_free_allocation_share("DEU", 2040, "Net Zero 2050", benchmark=False), 0.0)

    def test_uk_is_one_year_behind_eu(self):
        self.assertEqual(get_free_allocation_share("GBR", 2026, "Current Policies", benchmark=False), 1.0)
        for y in range(2027, 2036):
            self.assertAlmostEqual(
                get_free_allocation_share("GBR", y, "Current Policies", benchmark=False),
                get_free_allocation_share("FRA", y - 1, "Current Policies", benchmark=False),
            )
        self.assertEqual(get_free_allocation_share("GBR", 2035, "Current Policies", benchmark=False), 0.0)

    def test_benchmark_gap_lowers_free_share(self):
        with_bm = get_free_allocation_share("DEU", 2026, "Current Policies", benchmark=True)
        expected = 0.975 * cfg.CLINKER_BENCHMARK_EU / cfg.EU_CLINKER_INTENSITY
        self.assertAlmostEqual(with_bm, expected)
        self.assertLess(with_bm, 0.975)

    def test_shares_stay_in_unit_interval(self):
        for iso in ["DEU", "GBR", "CHE", "CHN", "IND", "MEX", "IDN"]:
            for scen in ["Current Policies", "Net Zero 2050"]:
                for y in range(2026, 2041):
                    v = get_free_allocation_share(iso, y, scen)
                    self.assertGreaterEqual(v, 0.0)
                    self.assertLessEqual(v, 1.0)


class TestAbatementAndPassThrough(unittest.TestCase):
    def test_no_abatement_before_start_or_below_ccs_cost(self):
        self.assertEqual(abated_share(cfg.CCS_START_YEAR - 1, 500.0), 0.0)
        self.assertEqual(abated_share(2035, cfg.CCS_COST_USD), 0.0)
        self.assertEqual(abated_share(2035, 500.0, enabled=False), 0.0)

    def test_ramp_reaches_max_share(self):
        self.assertAlmostEqual(abated_share(cfg.PROJECTION_END, 500.0), cfg.CCS_MAX_SHARE)
        self.assertLess(abated_share(2035, 500.0), cfg.CCS_MAX_SHARE)

    def test_regional_pass_through(self):
        self.assertEqual(pass_through_for("EU_UK_CH"), cfg.PASS_THROUGH_BY_BLOC["EU_UK_CH"])
        self.assertEqual(pass_through_for("CHN"), cfg.PASS_THROUGH_DEFAULT)


class TestOwnership(unittest.TestCase):
    def test_subsidiary_stakes(self):
        self.assertAlmostEqual(cfg.subsidiary_stake("CNBM", "Anji Nanfang Cement Co Ltd"), 0.8452 * 0.9993)
        self.assertAlmostEqual(cfg.subsidiary_stake("CNBM", "Ningxia Saima Cement Co Ltd"), 0.8452 * 0.51)
        self.assertEqual(cfg.subsidiary_stake("CNBM", "China National Building Materials Co Ltd"), 1.0)
        self.assertEqual(cfg.subsidiary_stake("Holcim", "anything"), 1.0)

    def test_qilianshan_not_in_cnbm(self):
        import re
        self.assertIsNone(re.search(cfg.COMPANY_UNIVERSE["CNBM"]["ct_regex"], "Qinghai Qilianshan Cement Co Ltd", re.I))

    def test_known_path_share(self):
        path = "Holcim AG [50.0%] -> Lafarge Maroc [64.68%] -> CimenCam -> Plant [100.0%]"
        self.assertAlmostEqual(_known_path_share_pct(path), 50.0 * 0.6468, places=3)


class TestBacktest(unittest.TestCase):
    def test_projection_rule_recovers_exact_decline(self):
        d = cfg.ANNUAL_DECARB_RATE_BASE
        train = pd.DataFrame({"year": [2021, 2022, 2023], "value": [100.0, 100 * (1 - d), 100 * (1 - d) ** 2]})
        pred = fit_predict(train, horizon=2, model="projection_rule")
        np.testing.assert_allclose(pred["mean"], 100 * (1 - d) ** np.array([3, 4]))
        np.testing.assert_allclose(pred["lo"], pred["mean"])  # zero deviation -> zero-width band


if __name__ == "__main__":
    unittest.main()
