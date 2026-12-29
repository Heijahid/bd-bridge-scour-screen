"""Tests for scour.py. Run: python3 -m unittest test_scour -v"""

import math
import unittest

from scour import (
    MonteCarloConfig,
    PierInputs,
    froude,
    interventions,
    k1_factor,
    k2_factor,
    k3_factor,
    load_synthetic_portfolio,
    monte_carlo,
    pier_scour,
    rank_portfolio,
    risk_category,
    sensitivity,
    total_scour,
    worked_example,
)


class TestFactors(unittest.TestCase):
    def test_k1_shapes_aligned(self):
        self.assertEqual(k1_factor("sharp", 0), 0.9)
        self.assertEqual(k1_factor("round", 0), 1.0)
        self.assertEqual(k1_factor("circular", 0), 1.0)
        self.assertEqual(k1_factor("square", 0), 1.1)

    def test_k1_override_above_5_degrees(self):
        for shape in ("sharp", "round", "circular", "square"):
            self.assertEqual(k1_factor(shape, 5.1), 1.0)
        # Exactly 5 degrees keeps the shape value.
        self.assertEqual(k1_factor("square", 5.0), 1.1)

    def test_k2_zero_angle_is_one(self):
        self.assertAlmostEqual(k2_factor(1.8, 9.0, "round", 0), 1.0)

    def test_k2_grows_with_angle_and_length(self):
        self.assertGreater(k2_factor(1.8, 9.0, "round", 10),
                           k2_factor(1.8, 9.0, "round", 5))
        self.assertGreater(k2_factor(1.8, 18.0, "round", 10),
                           k2_factor(1.8, 9.0, "round", 10))

    def test_k2_length_ratio_capped_at_12(self):
        capped = k2_factor(1.0, 12.0, "round", 10)
        beyond = k2_factor(1.0, 30.0, "round", 10)
        self.assertAlmostEqual(capped, beyond)

    def test_k2_circular_pier_near_one(self):
        # Circular pier: L = a, so K2 = (cos t + sin t)^0.65, modest.
        self.assertLess(k2_factor(1.5, 9.0, "circular", 10), 1.11)

    def test_k3_values(self):
        self.assertEqual(k3_factor("clear_water"), 1.1)
        self.assertEqual(k3_factor("plane_bed"), 1.1)
        self.assertEqual(k3_factor("small_dunes"), 1.1)
        self.assertEqual(k3_factor("medium_dunes"), 1.2)
        self.assertEqual(k3_factor("large_dunes"), 1.3)

    def test_froude(self):
        self.assertAlmostEqual(froude(math.sqrt(9.81 * 4.0), 4.0), 1.0)


class TestPierScour(unittest.TestCase):
    def test_hand_checkable_csu_case(self):
        # Hand calculation: a=2, y1=4, V1 chosen so Fr1 = 0.5 exactly
        # (V1 = 0.5*sqrt(9.81*4) = 3.1321 m/s), round nose aligned
        # (K1=1, K2=1), small dunes (K3=1.1):
        # ys = 2.0*1*1*1.1*4*(2/4)^0.65*0.5^0.43 = 4.1627 m.
        # Cap = 2.4*a = 4.8 m, so no capping.
        p = PierInputs(pier_width_a=2.0, pier_length_L=8.0,
                       nose_shape="round", angle_deg=0.0,
                       flow_depth_y1=4.0,
                       velocity_V1=0.5 * math.sqrt(9.81 * 4.0),
                       bed_condition="small_dunes")
        r = pier_scour(p)
        self.assertAlmostEqual(r["froude"], 0.5, places=9)
        self.assertAlmostEqual(r["ys_m"], 4.1627, places=3)
        self.assertFalse(r["capped"])

    def test_cap_applies_aligned_round_low_froude(self):
        # Wide pier, deep fast-ish flow, aligned round nose: uncapped
        # ys exceeds 2.4*a (Fr <= 0.8), so ys is capped and flagged.
        p = PierInputs(pier_width_a=1.0, pier_length_L=6.0,
                       nose_shape="round", angle_deg=0.0,
                       flow_depth_y1=10.0, velocity_V1=4.0,
                       bed_condition="large_dunes")
        r = pier_scour(p)
        self.assertLessEqual(r["froude"], 0.8)
        self.assertGreater(r["ys_uncapped_m"], 2.4)
        self.assertTrue(r["capped"])
        self.assertAlmostEqual(r["ys_m"], 2.4)

    def test_cap_high_froude_uses_3a(self):
        p = PierInputs(pier_width_a=1.0, pier_length_L=6.0,
                       nose_shape="circular", angle_deg=0.0,
                       flow_depth_y1=2.0, velocity_V1=5.0,
                       bed_condition="large_dunes")
        r = pier_scour(p)
        self.assertGreater(r["froude"], 0.8)
        self.assertAlmostEqual(r["cap_m"], 3.0)
        self.assertLessEqual(r["ys_m"], 3.0)

    def test_no_cap_when_skewed(self):
        # Same pier as the cap test but skewed 10 degrees: the
        # rule-of-thumb cap must not be applied.
        p = PierInputs(pier_width_a=1.0, pier_length_L=6.0,
                       nose_shape="round", angle_deg=10.0,
                       flow_depth_y1=10.0, velocity_V1=4.0,
                       bed_condition="large_dunes")
        r = pier_scour(p)
        self.assertIsNone(r["cap_m"])
        self.assertFalse(r["capped"])
        self.assertAlmostEqual(r["ys_m"], r["ys_uncapped_m"])

    def test_no_cap_for_square_nose(self):
        p = PierInputs(pier_width_a=1.0, pier_length_L=6.0,
                       nose_shape="square", angle_deg=0.0,
                       flow_depth_y1=10.0, velocity_V1=4.0,
                       bed_condition="large_dunes")
        r = pier_scour(p)
        self.assertIsNone(r["cap_m"])
        self.assertFalse(r["capped"])

    def test_scour_increases_with_velocity(self):
        base = worked_example()
        faster = PierInputs(**{**base.__dict__, "velocity_V1": 3.5})
        self.assertGreater(pier_scour(faster)["ys_m"],
                           pier_scour(base)["ys_m"])

    def test_dict_input_accepted(self):
        r = pier_scour({"pier_width_a": 1.8, "pier_length_L": 9.0,
                        "nose_shape": "round", "angle_deg": 10.0,
                        "flow_depth_y1": 6.0, "velocity_V1": 2.8,
                        "bed_condition": "medium_dunes"})
        self.assertAlmostEqual(r["ys_m"], pier_scour(worked_example())["ys_m"])


class TestTotalScourAndRisk(unittest.TestCase):
    def test_worked_example_numbers(self):
        r = total_scour(worked_example())
        self.assertAlmostEqual(r["ys_m"], 6.37, places=2)
        self.assertAlmostEqual(r["total_scour_m"], 7.67, places=2)
        self.assertAlmostEqual(r["margin_m"], -0.17, places=2)
        self.assertEqual(r["risk"], "Critical")

    def test_margin_sign(self):
        deep = PierInputs(**{**worked_example().__dict__,
                             "foundation_depth_m": 15.0})
        self.assertGreater(total_scour(deep)["margin_m"], 0)
        self.assertEqual(total_scour(deep)["risk"], "Low")
        shallow = PierInputs(**{**worked_example().__dict__,
                                "foundation_depth_m": 4.0})
        self.assertLess(total_scour(shallow)["margin_m"], 0)

    def test_total_is_sum_of_components(self):
        p = worked_example()
        r = total_scour(p)
        self.assertAlmostEqual(
            r["total_scour_m"],
            p.degradation_m + p.contraction_m + r["ys_m"])

    def test_risk_bands(self):
        self.assertEqual(risk_category(3.0), "Low")
        self.assertEqual(risk_category(1.0), "Moderate")
        self.assertEqual(risk_category(0.2), "High")
        self.assertEqual(risk_category(-0.1), "Critical")

    def test_risk_raised_by_mc_probability(self):
        self.assertEqual(risk_category(3.0, p_exceed=0.6), "High")
        self.assertEqual(risk_category(3.0, p_exceed=0.3), "Moderate")
        # MC never lowers a Critical deterministic band.
        self.assertEqual(risk_category(-1.0, p_exceed=0.0), "Critical")


class TestMonteCarlo(unittest.TestCase):
    def test_seeded_reproducibility(self):
        a = monte_carlo(worked_example(), MonteCarloConfig(n=500, seed=7))
        b = monte_carlo(worked_example(), MonteCarloConfig(n=500, seed=7))
        self.assertEqual(a["p_exceed"], b["p_exceed"])
        self.assertEqual(a["margins"], b["margins"])

    def test_probability_in_unit_interval(self):
        mc = monte_carlo(worked_example())
        self.assertGreaterEqual(mc["p_exceed"], 0.0)
        self.assertLessEqual(mc["p_exceed"], 1.0)
        self.assertEqual(len(mc["margins"]), mc["n"])

    def test_deep_foundation_low_exceedance(self):
        deep = PierInputs(**{**worked_example().__dict__,
                             "foundation_depth_m": 20.0})
        mc = monte_carlo(deep, MonteCarloConfig(n=1000, seed=1))
        self.assertEqual(mc["p_exceed"], 0.0)

    def test_percentiles_ordered(self):
        mc = monte_carlo(worked_example())
        self.assertLessEqual(mc["margin_p10_m"], mc["margin_p50_m"])
        self.assertLessEqual(mc["margin_p50_m"], mc["margin_p90_m"])


class TestSensitivityAndInterventions(unittest.TestCase):
    def test_sensitivity_sorted_by_swing(self):
        rows = sensitivity(worked_example())
        swings = [r["swing_m"] for r in rows]
        self.assertEqual(swings, sorted(swings, reverse=True))
        for r in rows:
            self.assertLessEqual(r["margin_low_m"], r["margin_high_m"])

    def test_interventions_ranked_by_gain_per_lakh(self):
        rows = interventions(worked_example())
        eff = [r["gain_per_lakh_m"] for r in rows]
        self.assertEqual(eff, sorted(eff, reverse=True))
        self.assertEqual(len(rows), 4)

    def test_intervention_gains_positive_for_worked_example(self):
        for r in interventions(worked_example()):
            self.assertGreater(r["margin_gain_m"], 0)
            self.assertGreater(r["new_margin_m"],
                               total_scour(worked_example())["margin_m"])

    def test_clearing_no_gain_when_already_clear_water(self):
        p = PierInputs(**{**worked_example().__dict__,
                          "bed_condition": "clear_water"})
        clearing = [r for r in interventions(p)
                    if r["intervention"].startswith("Debris")][0]
        self.assertAlmostEqual(clearing["margin_gain_m"], 0.0)


class TestPortfolioAndValidation(unittest.TestCase):
    def test_synthetic_portfolio_ranking(self):
        rows = rank_portfolio(load_synthetic_portfolio())
        self.assertEqual(len(rows), 10)
        margins = [r["margin_m"] for r in rows]
        self.assertEqual(margins, sorted(margins))
        self.assertTrue(all("SYNTHETIC" in r["name"] for r in rows))

    def test_validation_errors(self):
        bad = [
            {"pier_width_a": 0},
            {"pier_length_L": -1},
            {"nose_shape": "triangular"},
            {"angle_deg": 120},
            {"flow_depth_y1": 0},
            {"velocity_V1": -0.5},
            {"bed_condition": "rocky"},
            {"degradation_m": -0.1},
            {"contraction_m": -0.1},
            {"foundation_depth_m": 0},
            {"pier_width_a": 3.0, "pier_length_L": 2.0},
        ]
        for changes in bad:
            with self.assertRaises(ValueError, msg=str(changes)):
                total_scour(PierInputs(**{**worked_example().__dict__,
                                          **changes}))

    def test_mc_rejects_nonpositive_n(self):
        with self.assertRaises(ValueError):
            monte_carlo(worked_example(), MonteCarloConfig(n=0))


if __name__ == "__main__":
    unittest.main()
