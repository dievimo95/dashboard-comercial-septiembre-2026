import math
import unittest
from promotion_simulator import Scenario


class PromotionScenarioTests(unittest.TestCase):
    def test_more_revenue_less_contribution(self):
        base = Scenario(2, 1000, 1, 0)
        promo = Scenario(2, 1300, 1, 0.30, 50, 0.05)
        self.assertGreater(promo.revenue, base.revenue)
        self.assertAlmostEqual(promo.contribution, 795)
        self.assertLess(promo.contribution, base.contribution)
        self.assertEqual(promo.required_units(base.contribution), 1616)

    def test_no_break_even_at_zero_contribution(self):
        self.assertIsNone(Scenario(2, 1500, 1, 1).required_units(1000))

    def test_full_discount_has_no_margin_denominator(self):
        self.assertIsNone(Scenario(2, 1500, 1, 2).margin)

    def test_max_funding_at_target(self):
        sc = Scenario(2, 1000, 1, 0.25)
        max_support = sc.max_support(0.25)
        at_limit = Scenario(2, 1000, 1, max_support)
        self.assertAlmostEqual(at_limit.margin, 0.25)

    def test_fixed_cost_included_at_target(self):
        sc = Scenario(2, 1000, 1, 0.25, 100, 0.1)
        max_support = sc.max_support(0.25)
        self.assertAlmostEqual(Scenario(2, 1000, 1, max_support, 100, 0.1).margin, 0.25)

    def test_invalid_inputs(self):
        for args in [(2,1000,0,.3), (2,1000,1,2.1), (2,1000,math.nan,.3), (2,0,1,.3)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Scenario(*args)


if __name__ == "__main__":
    unittest.main()
