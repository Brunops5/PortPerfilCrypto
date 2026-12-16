'''Tests for publication figures and their numerical consistency.'''

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC_DIR))

import names
import visualization


@pytest.fixture
def captured_figures(monkeypatch):
    figures = []
    monkeypatch.setattr(
        visualization,
        '_save_figure',
        lambda figure, save_path: figures.append(figure),
    )
    yield figures
    plt.close('all')


def _backtest_results():
    dates = pd.date_range('2024-01-01', periods=10, freq='D')
    return {
        names.RISK_Q25: pd.DataFrame(
            {
                'portfolio_value': np.linspace(10000, 11000, len(dates)),
            },
            index=dates,
        ),
        names.BENCHMARK: pd.DataFrame(
            {
                'portfolio_value': np.linspace(10000, 10500, len(dates)),
            },
            index=dates,
        ),
    }


def test_constituent_membership_preserves_entries_exits_and_reentries():
    history = pd.DataFrame(
        {
            names.QUARTER: ['2025-Q4', '2026-Q1', '2026-Q2'],
            names.CONSTITUENTS: [
                ('BTC', 'ETH'),
                ('BTC', 'SOL'),
                ('BTC', 'ETH', 'SOL'),
            ],
        }
    )

    membership = visualization._constituent_membership(history)

    assert membership.index.tolist() == ['BTC', 'ETH', 'SOL']
    assert membership.columns.tolist() == ['2025-Q4', '2026-Q1', '2026-Q2']
    assert membership.loc['BTC'].tolist() == [1, 1, 1]
    assert membership.loc['ETH'].tolist() == [1, 0, 1]
    assert membership.loc['SOL'].tolist() == [0, 1, 1]


def test_constituent_eligibility_distinguishes_excluded_members():
    history = pd.DataFrame(
        {
            names.QUARTER: ['2026-Q1'],
            names.CONSTITUENTS: [('BTC', 'ETH', 'SOL')],
        },
        index=pd.to_datetime(['2025-12-01']),
    )
    diagnostics = pd.DataFrame(
        {
            names.REBALANCE_DATE: pd.to_datetime(['2026-01-05', '2026-01-12']),
            names.STRATEGY: [names.RISK_Q25, names.RISK_Q25],
            names.NCI_QUARTER: ['2026-Q1', '2026-Q1'],
            names.EXCLUDED_CONSTITUENTS: ['SOL', ''],
        }
    )

    eligibility, rows = visualization._constituent_eligibility(history, diagnostics)

    assert len(rows) == 2
    assert eligibility.loc['BTC'].tolist() == [2, 2]
    assert eligibility.loc['ETH'].tolist() == [2, 2]
    assert eligibility.loc['SOL'].tolist() == [1, 2]


def test_realized_volatility_uses_complete_rebalance_intervals():
    dates = pd.date_range('2024-01-01', periods=4, freq='D')
    daily_returns = pd.Series([0.01, -0.01, 0.02, 0.0], index=dates)
    rebalance_dates = pd.DatetimeIndex(
        ['2024-01-01', '2024-01-03', '2024-01-05']
    )

    realized = visualization._realized_volatility_by_rebalance(
        daily_returns,
        rebalance_dates,
    )

    expected = daily_returns.iloc[:2].std(ddof=1) * np.sqrt(
        names.ANNUALIZATION_FACTOR
    )
    assert realized.index.tolist() == [dates[0], dates[2]]
    assert realized.iloc[0] == pytest.approx(expected)
    assert realized.iloc[1] == pytest.approx(expected)


def test_portfolio_evolution_uses_lines_only(captured_figures):
    visualization.plot_portfolio_evolution(_backtest_results())

    axes = captured_figures[0].axes[0]
    assert len(axes.lines) == 2
    assert not axes.collections


def test_drawdowns_use_lines_only(captured_figures):
    visualization.plot_drawdowns(_backtest_results())

    axes = captured_figures[0].axes[0]
    assert len(axes.lines) == 3
    assert not axes.collections


def test_efficient_frontier_combines_identical_points(
    monkeypatch,
    captured_figures,
):
    generator = np.random.default_rng(42)
    dates = pd.date_range('2023-01-01', periods=400, freq='D')
    returns = pd.DataFrame(
        generator.normal(
            [0.0003, 0.0005, 0.0007],
            [0.015, 0.025, 0.035],
            (len(dates), 3),
        ),
        index=dates,
        columns=['BTC', 'ETH', 'SOL'],
    )
    monkeypatch.setattr(
        visualization,
        'load_constituent_history',
        lambda: pd.DataFrame(),
    )
    monkeypatch.setattr(
        visualization,
        'prepare_estimation_window',
        lambda *args: (returns, None, list(returns.columns)),
    )

    rebalance_date = dates[-1] + pd.Timedelta(days=1)
    identical_weights = pd.DataFrame(
        {'BTC': [1.0], 'ETH': [0.0], 'SOL': [0.0]},
        index=[rebalance_date],
    )
    weights = {
        names.RISK_Q50: identical_weights,
        names.RISK_Q75: identical_weights.copy(),
    }

    visualization.plot_efficient_frontier(
        returns,
        weights,
        n_random=100,
    )

    axes = captured_figures[0].axes[0]
    assert axes.get_title() == ''
    legend_labels = [text.get_text() for text in axes.legend_.get_texts()]
    assert 'Moderada (Q50) / Agressiva (Q75)' in legend_labels
    assert not axes.texts


def test_single_point_frontier_keeps_coincident_portfolio_visible(
    monkeypatch,
    captured_figures,
):
    generator = np.random.default_rng(42)
    dates = pd.date_range('2023-01-01', periods=400, freq='D')
    returns = pd.DataFrame(
        generator.normal([0.0003, 0.0005, 0.0007], 0.02, (len(dates), 3)),
        index=dates,
        columns=['BTC', 'ETH', 'SOL'],
    )
    monkeypatch.setattr(
        visualization,
        'load_constituent_history',
        lambda: pd.DataFrame(),
    )
    monkeypatch.setattr(
        visualization,
        'prepare_estimation_window',
        lambda *args: (returns, None, list(returns.columns)),
    )
    monkeypatch.setattr(
        visualization,
        '_efficient_frontier_points',
        lambda *args: ([], [], 0.2, 0.1, 0.2),
    )
    weights = pd.DataFrame(
        {'BTC': [1.0], 'ETH': [0.0], 'SOL': [0.0]},
        index=[dates[-1] + pd.Timedelta(days=1)],
    )

    visualization.plot_efficient_frontier(
        returns,
        {names.RISK_Q25: weights},
        n_random=100,
    )

    axes = captured_figures[0].axes[0]
    single_point = next(
        collection
        for collection in axes.collections
        if (collection.get_sizes() == 260).any()
    )
    assert single_point.get_facecolors().size == 0
    assert single_point.get_edgecolors().size > 0


def test_single_point_frontier_is_mathematically_consistent():
    expected_returns = pd.Series([-0.2, -0.1], index=['A', 'B'])
    covariance = pd.DataFrame(
        [[0.25, 0.05], [0.05, 0.01]],
        index=expected_returns.index,
        columns=expected_returns.index,
    )

    (
        frontier_volatilities,
        frontier_returns,
        minimum_volatility,
        minimum_return,
        maximum_return_volatility,
    ) = visualization._efficient_frontier_points(
        expected_returns,
        covariance,
        (0.0, 1.0),
    )

    assert frontier_volatilities == []
    assert frontier_returns == []
    assert minimum_volatility == pytest.approx(0.1)
    assert maximum_return_volatility == pytest.approx(minimum_volatility)
    assert minimum_return == pytest.approx(-0.1)
