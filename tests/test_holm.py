import os
import random
import sys

from hamcrest import assert_that, close_to, equal_to, has_entries

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from holm import holm, pvalue


def test_pvalue_of_interval_excluding_zero_at_its_border_is_five_percent():
    half = random.uniform(0.001, 0.05)
    assert_that(pvalue(1.959964 * half, 0.0, 2 * half), close_to(0.05, 1e-3), "pvalue of a border interval is not five percent")


def test_pvalue_of_centered_interval_is_one():
    width = random.uniform(0.001, 0.05)
    assert_that(pvalue(0.0, -width, width), close_to(1.0, 1e-12), "pvalue of a centered interval is below one")


def test_pvalue_of_degenerate_interval_is_one():
    assert_that(pvalue(0.5, 0.5, 0.5), equal_to(1.0), "pvalue of a degenerate interval is below one")


def test_holm_scales_sorted_pvalues_and_keeps_them_monotone():
    names = random.sample(["a", "b", "c", "d"], 3)
    adjusted = holm(dict(zip(names, [0.01, 0.04, 0.03])))
    assert_that(adjusted, has_entries({names[0]: close_to(0.03, 1e-12), names[2]: close_to(0.06, 1e-12), names[1]: close_to(0.06, 1e-12)}), "holm does not scale and order the pvalues")


def test_holm_never_lowers_a_pvalue():
    raw = {str(index): random.random() for index in range(random.randint(2, 30))}
    adjusted = holm(raw)
    assert_that(all(adjusted[name] >= raw[name] for name in raw), equal_to(True), "holm lowers a pvalue")
