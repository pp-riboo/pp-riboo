"""Exact ties must not create order-dependent AP or acceptance sets."""
import unittest
from selection50 import top_choice_ap,calibration_gates


class SelectionTest(unittest.TestCase):
    def test_ties_order_invariant(self):
        rows=[dict(present=True,quality=[1.]),dict(present=False,quality=[0.])]
        a=top_choice_ap(rows,[[.5],[.5]]);b=top_choice_ap(rows[::-1],[[.5],[.5]])
        self.assertEqual(a,b);self.assertEqual(a['top_choice_ap'],.5)
    def test_scale_invariance_and_recall(self):
        rows=[dict(present=True,quality=[1.]),dict(present=True,quality=[0.]),dict(present=False,quality=[0.])]
        a=top_choice_ap(rows,[[.9],[.8],[.1]]);b=top_choice_ap(rows,[[.09],[.08],[.01]])
        self.assertEqual(a,b);self.assertEqual(a['selection_objective'],.5)
    def test_no_candidate(self):
        a=top_choice_ap([dict(present=True,quality=[])],[[]]);self.assertEqual(a['selection_objective'],0.)
    def test_gates_cover_acceptance_sets(self):
        self.assertEqual(calibration_gates([[.2],[.2],[.6],[]]),[0.,.1,.4,1.000001])


if __name__=='__main__':unittest.main()
