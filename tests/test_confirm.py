from eval.confirm import holm, mcnemar_exact, power


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-9      # 2 * 0.5**6
    assert mcnemar_exact(5, 5) == 1.0


def test_holm_step_down():
    rs = [{"p": 0.01, "diff": 0.1}, {"p": 0.04, "diff": 0.1}, {"p": 0.03, "diff": -0.1}]
    holm(rs)
    assert [r["p_holm"] for r in rs] == [0.03, 0.06, 0.06]
    assert rs[0]["verdict"].startswith("difference") and rs[1]["verdict"] == "no evidence of a difference"


def test_power_grows_with_n():
    assert power(0.10, 0.02, 50, 400) < power(0.10, 0.02, 400, 400)
