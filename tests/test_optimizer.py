import numpy as np
import pytest

from optimizer import (
    InfeasibleError,
    InputError,
    SolverError,
    _min_variance_weights,
    ledoit_wolf_covariance,
    optimize_portfolio,
    parse_returns_csv,
    shrink_means,
)


def make_returns(n_assets=10, n_days=500, seed=0):
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0004, 0.010, n_days)
    betas = rng.uniform(0.4, 1.4, n_assets)
    drift = rng.uniform(-0.0001, 0.0008, n_assets)
    idio = rng.uniform(0.004, 0.015, n_assets)
    data = drift + np.outer(market, betas) + rng.normal(size=(n_days, n_assets)) * idio
    return [f"T{i}" for i in range(n_assets)], data


def annual_cov(returns):
    cov, _ = ledoit_wolf_covariance(returns)
    return cov * 252


# ------------------------------------------------------------------------- parsing


def csv_bytes(header, rows, sep=","):
    return ("\n".join([sep.join(header)] + [sep.join(map(str, r)) for r in rows]) + "\n").encode()


def test_parse_with_date_column():
    rows = [[f"2024-01-{d:02d}", 0.01 * (d % 3), -0.002 * (d % 5)] for d in range(1, 32)]
    tickers, data = parse_returns_csv(csv_bytes(["date", "AAA", "BBB"], rows))
    assert tickers == ["AAA", "BBB"]
    assert data.shape == (31, 2)


def test_parse_without_date_column_and_semicolon_decimal_comma():
    rows = [[f"{0.01 * (d % 3)}".replace(".", ","), f"{-0.002 * (d % 5)}".replace(".", ",")] for d in range(40)]
    tickers, data = parse_returns_csv(csv_bytes(["AAA", "BBB"], rows, sep=";"))
    assert tickers == ["AAA", "BBB"]
    assert data.shape == (40, 2)
    assert data[2, 0] == pytest.approx(0.02)


def test_parse_drops_rows_with_missing_values():
    rows = [[f"2024-02-{d:02d}", 0.01, 0.02] for d in range(1, 29)]
    rows += [["2024-03-01", "", 0.01], ["2024-03-02", 0.01, "NA"], ["2024-03-03", 0.01, 0.01], ["2024-03-04", 0.0, 0.01]]
    _, data = parse_returns_csv(csv_bytes(["date", "AAA", "BBB"], rows))
    assert data.shape[0] == 30


@pytest.mark.parametrize(
    "raw, message",
    [
        (b"\xff\xfe\x00", "UTF-8"),
        (b"AAA,BBB\n", "at least one row"),
        (csv_bytes(["date", "AAA"], [["2024-01-01", 0.1]] * 40), "At least 2 assets"),
        (csv_bytes(["date", "AAA", "AAA"], [["2024-01-01", 0.1, 0.1]] * 40), "Duplicated"),
        (csv_bytes(["date", "AAA", "BBB"], [["2024-01-01", 0.1, 0.1]] * 5), "complete rows"),
        (csv_bytes(["date", "AAA", "BBB"], [["2024-01-01", 0.1, "abc"]] * 40), "not a number"),
        (csv_bytes(["date", "AAA", "BBB"], [["2024-01-01", 0.1, "inf"]] * 40), "infinite"),
        (csv_bytes(["date", "AAA", "BBB"], [["2024-01-01", 0.1, -1.5]] * 40), "greater than -1"),
        (b"date,AAA,BBB\n" + b"2024-01-01,0.1\n" * 40, "fields"),
    ],
)
def test_parse_errors(raw, message):
    with pytest.raises(InputError, match=message):
        parse_returns_csv(raw)


# ----------------------------------------------------------------------- estimators


def test_ledoit_wolf_matches_scikit_learn():
    covariance = pytest.importorskip("sklearn.covariance")
    _, data = make_returns()
    ours, shrinkage = ledoit_wolf_covariance(data)
    theirs, their_shrinkage = covariance.ledoit_wolf(data)
    np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-14)
    assert shrinkage == pytest.approx(their_shrinkage)


def test_ledoit_wolf_is_positive_definite_with_more_assets_than_observations():
    rng = np.random.default_rng(1)
    data = rng.normal(0, 0.01, size=(20, 40))
    cov, shrinkage = ledoit_wolf_covariance(data)
    assert 0 < shrinkage <= 1
    assert np.linalg.eigvalsh(cov).min() > 0


def test_shrink_means_pulls_towards_a_common_value():
    _, data = make_returns()
    cov, _ = ledoit_wolf_covariance(data)
    mean = data.mean(axis=0)
    shrunk, intensity = shrink_means(mean, cov, data.shape[0])
    assert 0 < intensity < 1
    assert np.ptp(shrunk) < np.ptp(mean)


# ---------------------------------------------------------------------- optimisation


def test_weights_are_valid_for_the_example_parameters():
    tickers, data = make_returns()
    result = optimize_portfolio(tickers, data, risk_level=1.0, max_weight=0.15)
    weights = np.array(list(result.weights.values()))
    assert weights.sum() == pytest.approx(1.0, abs=1e-9)
    assert weights.max() <= 0.15 + 1e-12
    assert weights.min() > 0


def test_loose_risk_budget_gives_top_assets_at_the_cap():
    tickers, data = make_returns()
    result = optimize_portfolio(tickers, data, risk_level=10.0, max_weight=0.3)
    assert not result.risk_constraint_binding
    values = sorted(result.weights.values(), reverse=True)
    assert values[:3] == pytest.approx([0.3, 0.3, 0.3])
    assert values[3] == pytest.approx(0.1)


def min_risk(data, max_weight):
    """Smallest achievable annualised volatility (the feasibility floor of the problem)."""
    cov = annual_cov(data)
    w = _min_variance_weights(cov, max_weight)
    return float(np.sqrt(w @ cov @ w))


def test_binding_risk_budget_is_respected_and_used():
    tickers, data = make_returns()
    cov = annual_cov(data)
    loose = optimize_portfolio(tickers, data, risk_level=10.0, max_weight=0.4)
    floor = min_risk(data, 0.4)
    assert floor < loose.volatility
    tight_level = floor + 0.5 * (loose.volatility - floor)
    result = optimize_portfolio(tickers, data, risk_level=tight_level, max_weight=0.4)
    assert result.risk_constraint_binding
    assert result.volatility <= tight_level * (1 + 1e-6)
    assert result.volatility == pytest.approx(tight_level, rel=1e-3)  # budget fully used
    w = np.array([result.weights.get(t, 0.0) for t in tickers])
    assert float(np.sqrt(w @ cov @ w)) == pytest.approx(result.volatility)


def test_expected_return_is_monotone_in_the_risk_budget():
    tickers, data = make_returns()
    floor = min_risk(data, 0.5)
    levels = [floor * (1 + 1e-4)] + [floor + k * 0.01 for k in (1, 2, 3, 4)] + [10.0]
    returns = [optimize_portfolio(tickers, data, lvl, 0.5).expected_return for lvl in levels]
    assert all(a <= b + 1e-9 for a, b in zip(returns, returns[1:]))
    assert returns[-1] > returns[0]


def test_no_feasible_neighbour_has_a_higher_return():
    """Optimality check: random feasible perturbations must not improve the objective."""
    tickers, data = make_returns(seed=3)
    cov = annual_cov(data)
    max_weight = 0.35
    loose = optimize_portfolio(tickers, data, 10.0, max_weight)
    floor = min_risk(data, max_weight)
    risk_level = floor + 0.4 * (loose.volatility - floor)
    result = optimize_portfolio(tickers, data, risk_level, max_weight)
    assert result.risk_constraint_binding
    w = np.array([result.weights.get(t, 0.0) for t in tickers])

    mean, _ = shrink_means(data.mean(axis=0), ledoit_wolf_covariance(data)[0], data.shape[0])
    mu = mean * 252
    rng = np.random.default_rng(7)
    for _ in range(5000):
        direction = rng.normal(size=w.size)
        direction -= direction.mean()  # keep the weights summing to 1
        candidate = w + rng.uniform(1e-4, 5e-2) * direction / np.linalg.norm(direction)
        feasible = (
            (candidate >= 0).all()
            and (candidate <= max_weight).all()
            and np.sqrt(candidate @ cov @ candidate) <= risk_level
        )
        if feasible:
            assert mu @ candidate <= mu @ w + 1e-7


def test_risk_level_equal_to_the_minimum_is_feasible():
    tickers, data = make_returns()
    with pytest.raises(InfeasibleError) as excinfo:
        optimize_portfolio(tickers, data, risk_level=0.001, max_weight=0.5)
    floor = excinfo.value.min_achievable_risk
    result = optimize_portfolio(tickers, data, risk_level=floor * (1 + 1e-6), max_weight=0.5)
    assert result.volatility == pytest.approx(floor, rel=1e-4)


def test_max_weight_too_small_is_infeasible():
    tickers, data = make_returns(n_assets=5)
    with pytest.raises(InfeasibleError, match="too small"):
        optimize_portfolio(tickers, data, risk_level=1.0, max_weight=0.19)


def test_max_weight_exactly_one_over_n_gives_equal_weights():
    tickers, data = make_returns(n_assets=5)
    result = optimize_portfolio(tickers, data, risk_level=1.0, max_weight=0.2)
    assert list(result.weights.values()) == pytest.approx([0.2] * 5)


@pytest.mark.parametrize("risk_level", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_risk_level(risk_level):
    tickers, data = make_returns()
    with pytest.raises(InputError, match="risk_level"):
        optimize_portfolio(tickers, data, risk_level, 0.2)


@pytest.mark.parametrize("max_weight", [0.0, -0.1, 1.5, float("nan")])
def test_invalid_max_weight(max_weight):
    tickers, data = make_returns()
    with pytest.raises(InputError, match="max_weight"):
        optimize_portfolio(tickers, data, 0.2, max_weight)


def test_constant_series_are_rejected():
    data = np.zeros((60, 3))
    with pytest.raises(InputError, match="constant"):
        optimize_portfolio(["A", "B", "C"], data, 0.2, 0.5)


def test_more_assets_than_observations_still_works():
    rng = np.random.default_rng(5)
    data = rng.normal(0.0003, 0.01, size=(35, 60))
    tickers = [f"X{i}" for i in range(60)]
    result = optimize_portfolio(tickers, data, risk_level=0.2, max_weight=0.1)
    assert sum(result.weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert max(result.weights.values()) <= 0.1 + 1e-12


def test_solver_error_is_a_runtime_error():
    assert issubclass(SolverError, RuntimeError)
