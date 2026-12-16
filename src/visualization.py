'''Create publication-ready figures for the portfolio experiment.'''

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import pandas as pd
import seaborn as sns
import yaml
from pypfopt import EfficientFrontier

import names
from backtester import compute_drawdown_series
from optimizer import (
    calculate_volatility_targets,
    estimate_inputs,
    load_constituent_history,
    prepare_estimation_window,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / names.CONFIG_FILENAME
with CONFIG_PATH.open('r', encoding='utf-8') as config_file:
    CONFIG = yaml.safe_load(config_file)

PALETTE = {
    names.RISK_Q25: '#1B5E20',
    names.RISK_Q50: '#1565C0',
    names.RISK_Q75: '#C62828',
    names.BENCHMARK: '#616161',
}

PUBLICATION_STYLE = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans'],
    'axes.labelsize': 16,
    'axes.titlesize': 18,
    'axes.titleweight': 'bold',
    'axes.linewidth': 0.8,
    'axes.edgecolor': '#333333',
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 13,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.15,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.5,
    'grid.color': '#BBBBBB',
    'grid.linestyle': '--',
}


def _comma_percent_formatter(decimals: int = 0) -> mticker.FuncFormatter:
    return mticker.FuncFormatter(
        lambda value, _: f'{value:.{decimals}%}'.replace('.', ',')
    )


def _strategy_label(strategy: str) -> str:
    if strategy == names.BENCHMARK:
        return 'Referência 1/N'
    profile = CONFIG[names.PROFILES].get(strategy)
    if profile is not None:
        label = profile[names.PROFILE_NAME]
        translations = {
            'Conservative': 'Conservadora',
            'Moderate': 'Moderada',
            'Aggressive': 'Agressiva',
        }
        for english, portuguese in translations.items():
            label = label.replace(english, portuguese)
        return label
    return strategy.replace('_', ' ').title()


def _save_figure(fig: plt.Figure, save_path: Optional[Path]) -> None:
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
        print(f'[SAVED] {save_path}')
    plt.close(fig)


def plot_portfolio_evolution(
    backtest_results: Dict[str, pd.DataFrame],
    log_scale: bool = True,
    save_path: Optional[Path] = None,
) -> None:
    '''Plot portfolio values as simple lines without filled areas.'''
    fig, ax = plt.subplots(figsize=(14, 7))

    for name, dataframe in backtest_results.items():
        ax.plot(
            dataframe.index,
            dataframe[names.PORTFOLIO_VALUE],
            label=_strategy_label(name),
            linewidth=2.0,
            color=PALETTE.get(name, '#333333'),
        )

    ax.set_title('Evolução do valor líquido das carteiras', loc='left', pad=15)
    ax.set_xlabel('Data', labelpad=10)
    ax.set_ylabel('Valor da carteira (US$)', labelpad=10)
    if log_scale:
        ax.set_yscale('log')
        ax.set_ylabel('Valor da carteira (US$, escala logarítmica)', labelpad=10)

    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda value, _: f'{value:,.0f}'.replace(',', '.'))
    )
    ax.xaxis.set_major_locator(mticker.MaxNLocator(8))
    ax.legend(loc='upper left', frameon=True)
    fig.autofmt_xdate(rotation=30)
    sns.despine(ax=ax, top=True, right=True)
    _save_figure(fig, save_path)


def plot_drawdowns(
    backtest_results: Dict[str, pd.DataFrame],
    initial_capital: float = 10000.0,
    save_path: Optional[Path] = None,
) -> None:
    '''Plot drawdowns as independent lines without overlapping filled areas.'''
    fig, ax = plt.subplots(figsize=(14, 6))

    for name, dataframe in backtest_results.items():
        drawdown = compute_drawdown_series(
            dataframe[names.PORTFOLIO_VALUE],
            initial_capital=initial_capital,
        )
        ax.plot(
            drawdown.index,
            drawdown,
            label=_strategy_label(name),
            linewidth=1.6,
            color=PALETTE.get(name, '#333333'),
        )

    ax.axhline(0, color='#333333', linewidth=0.8)
    ax.set_title('Drawdown das carteiras ao longo do tempo', loc='left', pad=15)
    ax.set_xlabel('Data', labelpad=10)
    ax.set_ylabel('Drawdown', labelpad=10)
    ax.yaxis.set_major_formatter(_comma_percent_formatter())
    ax.xaxis.set_major_locator(mticker.MaxNLocator(8))
    ax.legend(loc='lower left', frameon=True)
    fig.autofmt_xdate(rotation=30)
    sns.despine(ax=ax, top=True, right=True)
    _save_figure(fig, save_path)


def plot_allocation_heatmap(
    weights_df: pd.DataFrame,
    title: str = 'Weekly Allocation',
    save_path: Optional[Path] = None,
) -> None:
    '''Show asset weights at each rebalance date as a heatmap.'''
    label_step = max(1, int(np.ceil(len(weights_df.index) / 24)))
    tick_labels = [
        date.strftime('%Y-%m-%d') if position % label_step == 0 else ''
        for position, date in enumerate(weights_df.index)
    ]

    number_of_dates = len(weights_df.index)
    number_of_assets = len(weights_df.columns)
    fig_width = min(24, max(12, number_of_dates * 0.15))
    fig_height = max(5, number_of_assets * 0.6)
    show_values = number_of_dates <= 24 and number_of_assets <= 12

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    sns.heatmap(
        weights_df.T * 100,
        cmap='Blues',
        annot=show_values,
        fmt='.1f',
        annot_kws={'size': 10, 'color': '#111111'},
        cbar_kws={'label': 'Weight (%)', 'shrink': 0.6, 'pad': 0.02},
        linewidths=0.3,
        linecolor='#E0E0E0',
        ax=ax,
        xticklabels=tick_labels,
        yticklabels=True,
    )

    ax.set_title(title, loc='left', pad=15, fontweight='bold')
    ax.set_xlabel('Rebalance date', labelpad=10)
    ax.set_ylabel('Asset', labelpad=10)
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.yticks(rotation=0, fontsize=11)
    _save_figure(fig, save_path)


def _constituent_membership(history: pd.DataFrame) -> pd.DataFrame:
    '''Build an asset-by-quarter membership matrix from the NCI history.'''
    first_seen = {}
    for position, constituents in enumerate(history[names.CONSTITUENTS]):
        for asset in constituents:
            first_seen.setdefault(asset, position)

    assets = sorted(first_seen, key=lambda asset: (first_seen[asset], asset))
    quarters = history[names.QUARTER].tolist()
    membership = pd.DataFrame(0, index=assets, columns=quarters, dtype=int)
    for quarter, constituents in zip(quarters, history[names.CONSTITUENTS]):
        membership.loc[list(constituents), quarter] = 1
    return membership


def _constituent_eligibility(
    history: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''Build weekly NCI membership and optimization eligibility matrices.'''
    rows = diagnostics.loc[
        diagnostics[names.STRATEGY] == names.RISK_Q25
    ].sort_values(names.REBALANCE_DATE)
    if rows.empty:
        raise ValueError('Optimization diagnostics have no Q25 rows.')

    dates = pd.DatetimeIndex(rows[names.REBALANCE_DATE])
    membership = _constituent_membership(history)
    eligibility = pd.DataFrame(0, index=membership.index, columns=dates, dtype=int)

    for _, row in rows.iterrows():
        date = pd.Timestamp(row[names.REBALANCE_DATE])
        record = history.loc[history.index <= date].iloc[-1]
        constituents = set(record[names.CONSTITUENTS])
        excluded_value = row[names.EXCLUDED_CONSTITUENTS]
        excluded = (
            set(str(excluded_value).split('|'))
            if pd.notna(excluded_value) and str(excluded_value)
            else set()
        )
        eligibility.loc[sorted(constituents), date] = 1
        eligibility.loc[sorted(constituents - excluded), date] = 2

    return eligibility, rows


def plot_nci_constituent_history(
    history: pd.DataFrame,
    save_path: Optional[Path] = None,
    optimization_diagnostics: Optional[pd.DataFrame] = None,
) -> None:
    '''Show NCI membership and, when available, weekly asset eligibility.'''
    absent_color = '#F2F2F2'
    member_color = '#90CAF9'
    eligible_color = '#1565C0'

    if optimization_diagnostics is None:
        membership = _constituent_membership(history)
        colors = [absent_color, eligible_color]
        vmax = 1
        title = 'Evolução dos constituintes do NCI'
        legend_handles = [
            Patch(facecolor=eligible_color, label='Constituinte do NCI'),
            Patch(facecolor=absent_color, label='Fora do índice'),
        ]
        tick_positions = np.arange(len(membership.columns)) + 0.5
        tick_labels = [
            quarter.replace('-Q', '-T') for quarter in membership.columns
        ]
    else:
        membership, rows = _constituent_eligibility(
            history,
            optimization_diagnostics,
        )
        colors = [absent_color, member_color, eligible_color]
        vmax = 2
        title = 'Constituintes do NCI e ativos elegíveis para otimização'
        legend_handles = [
            Patch(facecolor=eligible_color, label='Elegível para otimização'),
            Patch(facecolor=member_color, label='No NCI, mas não elegível'),
            Patch(facecolor=absent_color, label='Fora do índice'),
        ]
        quarters = rows[names.NCI_QUARTER].astype(str)
        changes = np.flatnonzero(quarters.ne(quarters.shift()).to_numpy())
        tick_positions = changes + 0.5
        tick_labels = [
            quarters.iloc[position].replace('-Q', '-T') for position in changes
        ]

    fig, ax = plt.subplots(figsize=(16, 9))
    sns.heatmap(
        membership,
        cmap=ListedColormap(colors),
        vmin=0,
        vmax=vmax,
        cbar=False,
        linewidths=0.3,
        linecolor='white',
        ax=ax,
        xticklabels=False,
    )

    ax.set_title(title, loc='left', pad=15)
    ax.set_xlabel('Trimestre de reconstituição', labelpad=10)
    ax.set_ylabel('Ativo', labelpad=10)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=45, ha='right')
    ax.set_yticklabels(membership.index, rotation=0)
    ax.grid(False)
    ax.legend(
        handles=legend_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.14),
        ncol=len(legend_handles),
        frameon=False,
    )
    _save_figure(fig, save_path)


def _efficient_frontier_points(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    bounds: tuple[float, float],
) -> tuple[list[float], list[float], float, float, float]:
    '''Calculate the efficient curve from minimum risk to maximum return.'''
    minimum_frontier = EfficientFrontier(
        expected_returns,
        covariance,
        weight_bounds=bounds,
    )
    minimum_frontier.min_volatility()
    minimum_return, minimum_volatility, _ = minimum_frontier.portfolio_performance()

    # No long-only portfolio can exceed the largest individual asset volatility.
    maximum_asset_volatility = float(np.sqrt(np.diag(covariance)).max())
    maximum_frontier = EfficientFrontier(
        expected_returns,
        covariance,
        weight_bounds=bounds,
    )
    maximum_frontier.efficient_risk(maximum_asset_volatility * 1.001)
    maximum_return_volatility = maximum_frontier.portfolio_performance()[1]

    frontier_returns = []
    frontier_volatilities = []
    if maximum_return_volatility > minimum_volatility + 1e-8:
        targets = np.linspace(
            minimum_volatility * (1 + 1e-5),
            maximum_return_volatility * (1 + 1e-5),
            80,
        )
        for target in targets:
            frontier = EfficientFrontier(
                expected_returns,
                covariance,
                weight_bounds=bounds,
            )
            frontier.efficient_risk(float(target))
            annual_return, annual_volatility, _ = frontier.portfolio_performance()
            frontier_returns.append(annual_return)
            frontier_volatilities.append(annual_volatility)

    return (
        frontier_volatilities,
        frontier_returns,
        minimum_volatility,
        minimum_return,
        maximum_return_volatility,
    )


def plot_efficient_frontier(
    daily_returns: pd.DataFrame,
    weights_dict: Dict[str, pd.DataFrame],
    n_random: int = 5000,
    save_path: Optional[Path] = None,
    ema_span: Optional[int] = None,
) -> None:
    '''Plot the feasible set and exact efficient frontier for the last window.

    The curve is obtained by repeatedly solving the same risk-constrained
    optimization used by the experiment. Simulated portfolios provide context;
    they are not used to approximate the frontier itself.
    '''
    last_rebalance = max(weights.index.max() for weights in weights_dict.values())
    constituent_history = load_constituent_history()
    estimation_window, _, eligible = prepare_estimation_window(
        daily_returns,
        last_rebalance,
        constituent_history,
    )
    if estimation_window.shape[1] < 2:
        raise ValueError('Insufficient data to plot the efficient frontier.')

    expected_returns, covariance, _ = estimate_inputs(
        estimation_window,
        ema_span=ema_span,
    )
    targets = calculate_volatility_targets(
        covariance,
        CONFIG[names.PROFILES],
    )
    mean_returns = expected_returns.to_numpy()
    cov_matrix = covariance.to_numpy()
    number_of_assets = len(mean_returns)

    generator = np.random.default_rng(42)
    candidates = generator.dirichlet(
        np.ones(number_of_assets),
        n_random * 4,
    )
    min_weight = CONFIG[names.OPTIMIZATION][names.MIN_WEIGHT]
    max_weight = CONFIG[names.OPTIMIZATION][names.MAX_WEIGHT]
    within_bounds = (candidates.min(axis=1) >= min_weight - 1e-12) & (
        candidates.max(axis=1) <= max_weight + 1e-12
    )
    valid = candidates[within_bounds]
    if len(valid) < n_random:
        raise ValueError('Could not simulate enough portfolios within the bounds.')

    random_weights = valid[:n_random]
    random_returns = random_weights @ mean_returns
    random_variances = np.einsum(
        'ij,jk,ik->i',
        random_weights,
        cov_matrix,
        random_weights,
    )
    random_volatilities = np.sqrt(random_variances)

    bounds = (min_weight, max_weight)
    (
        frontier_volatilities,
        frontier_returns,
        minimum_volatility,
        minimum_return,
        _,
    ) = _efficient_frontier_points(expected_returns, covariance, bounds)

    region_start = max(
        0.0,
        min(random_volatilities.min(), minimum_volatility) - 0.01,
    )
    fig, ax = plt.subplots(figsize=(11, 8))
    region_edge = region_start
    for name in CONFIG[names.PROFILES]:
        color = PALETTE.get(name, '#333333')
        target = targets[name]
        ax.axvspan(
            region_edge,
            target,
            color=color,
            alpha=0.07,
            zorder=0,
        )
        target_label = _strategy_label(name).split(' ', 1)[-1]
        percentage = f'{target:.1%}'.replace('.', ',')
        ax.axvline(
            target,
            color=color,
            linestyle='--',
            linewidth=1.2,
            alpha=0.65,
            label=f'Teto {target_label}: {percentage}',
            zorder=1,
        )
        region_edge = target

    ax.scatter(
        random_volatilities,
        random_returns,
        color='#4C78A8',
        s=8,
        alpha=0.2,
        edgecolors='none',
        label='Carteiras viáveis simuladas',
    )

    if frontier_volatilities:
        ax.plot(
            frontier_volatilities,
            frontier_returns,
            color='#111111',
            linewidth=2.5,
            label='Fronteira eficiente',
            zorder=4,
        )
    else:
        ax.scatter(
            minimum_volatility,
            minimum_return,
            facecolors='none',
            edgecolors='#111111',
            linewidths=1.5,
            marker='*',
            s=260,
            label='Fronteira eficiente (ponto único)',
            zorder=7,
        )

    portfolio_points = []
    for name, strategy_weights in weights_dict.items():
        weights = strategy_weights.loc[last_rebalance]
        weights = weights.reindex(eligible).fillna(0).to_numpy(dtype=float)
        if weights.sum() <= 0:
            continue

        weights = weights / weights.sum()
        annual_return = float(weights @ mean_returns)
        annual_volatility = float(np.sqrt(weights @ cov_matrix @ weights))
        portfolio_points.append(
            (annual_volatility, annual_return, _strategy_label(name), name)
        )

    # Combine identical points instead of moving them away from their true values.
    grouped_points = {}
    for volatility, annual_return, label, name in portfolio_points:
        coordinate = (round(volatility, 6), round(annual_return, 6))
        grouped_points.setdefault(coordinate, []).append((label, name))

    for (volatility, annual_return), entries in grouped_points.items():
        labels = [entry[0] for entry in entries]
        strategy_names = [entry[1] for entry in entries]
        color = PALETTE.get(strategy_names[0], '#333333')
        marker = 'o' if names.BENCHMARK in strategy_names else 'D'
        ax.scatter(
            volatility,
            annual_return,
            color=color,
            s=130,
            zorder=5,
            edgecolors='white',
            linewidths=1.5,
            marker=marker,
            label=' / '.join(labels),
        )

    ax.set_xlabel('Volatilidade anualizada', labelpad=10)
    ax.set_ylabel('Retorno anualizado esperado', labelpad=10)
    ax.xaxis.set_major_formatter(_comma_percent_formatter())
    ax.yaxis.set_major_formatter(_comma_percent_formatter())
    ax.legend(loc='best', frameon=True)
    sns.despine(ax=ax, top=True, right=True)
    _save_figure(fig, save_path)


def _realized_volatility_by_rebalance(
    daily_returns: pd.Series,
    rebalance_dates: pd.DatetimeIndex,
) -> pd.Series:
    '''Calculate annualized volatility over each complete rebalance interval.'''
    dates = pd.DatetimeIndex(rebalance_dates).sort_values().unique()
    values = {}
    for start, end in zip(dates[:-1], dates[1:]):
        interval = daily_returns.loc[
            (daily_returns.index >= start) & (daily_returns.index < end)
        ]
        if len(interval) >= 2:
            values[start] = float(
                interval.std(ddof=1) * np.sqrt(names.ANNUALIZATION_FACTOR)
            )
    return pd.Series(values, dtype=float)


def plot_volatility_diagnostics(
    backtest_results: Dict[str, pd.DataFrame],
    optimization_diagnostics: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> None:
    '''Compare target, ex ante, and ex post volatility for each risk profile.'''
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)

    for ax, name in zip(axes, CONFIG[names.PROFILES]):
        rows = optimization_diagnostics.loc[
            optimization_diagnostics[names.STRATEGY] == name
        ].sort_values(names.REBALANCE_DATE)
        dates = pd.DatetimeIndex(rows[names.REBALANCE_DATE])
        ex_ante = pd.Series(
            rows[names.ANNUAL_VOLATILITY].to_numpy(),
            index=dates,
        )
        target = pd.Series(
            rows[names.TARGET_VOLATILITY].to_numpy(),
            index=dates,
        )
        ex_post = _realized_volatility_by_rebalance(
            backtest_results[name][names.DAILY_RETURN],
            dates,
        )

        color = PALETTE.get(name, '#333333')
        ax.plot(
            ex_ante.index,
            ex_ante,
            color=color,
            linewidth=1.5,
            label='Volatilidade prevista (ex ante)',
        )
        ax.plot(
            ex_post.index,
            ex_post,
            color='#212121',
            linewidth=1.2,
            alpha=0.8,
            label='Volatilidade realizada (ex post)',
        )
        ax.plot(
            target.index,
            target,
            color=color,
            linestyle='--',
            linewidth=1.1,
            alpha=0.7,
            label='Teto de volatilidade',
        )
        ax.set_title(_strategy_label(name), loc='left', fontsize=15)
        ax.set_ylabel('Volatilidade anualizada')
        ax.yaxis.set_major_formatter(_comma_percent_formatter())
        sns.despine(ax=ax, top=True, right=True)

    axes[0].legend(loc='upper left', frameon=True)
    axes[-1].set_xlabel('Data do rebalanceamento', labelpad=10)
    axes[-1].xaxis.set_major_locator(mticker.MaxNLocator(8))
    fig.autofmt_xdate(rotation=30)
    _save_figure(fig, save_path)


def generate_all_figures(
    backtest_results: Dict[str, pd.DataFrame],
    weights_dict: Dict[str, pd.DataFrame],
    daily_returns: pd.DataFrame,
    outdir: Path,
    optimization_diagnostics: Optional[pd.DataFrame] = None,
    ema_span: Optional[int] = None,
) -> None:
    '''Generate every figure from validated experiment outputs.'''
    print('\n' + '=' * 60)
    print('STEP 5 — VISUALIZATION')
    print('=' * 60)

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(PUBLICATION_STYLE):
        plot_nci_constituent_history(
            load_constituent_history(),
            save_path=outdir / names.NCI_CONSTITUENTS_FILENAME,
            optimization_diagnostics=optimization_diagnostics,
        )
        plot_portfolio_evolution(
            backtest_results,
            save_path=outdir / names.PORTFOLIO_EVOLUTION_FILENAME,
        )
        plot_drawdowns(
            backtest_results,
            initial_capital=CONFIG[names.BACKTEST][names.INITIAL_CAPITAL],
            save_path=outdir / names.DRAWDOWNS_FILENAME,
        )
        plot_efficient_frontier(
            daily_returns,
            weights_dict,
            save_path=outdir / names.EFFICIENT_FRONTIER_FILENAME,
                ema_span=ema_span,
        )
        if optimization_diagnostics is not None:
            plot_volatility_diagnostics(
                backtest_results,
                optimization_diagnostics,
                save_path=outdir / names.VOLATILITY_DIAGNOSTICS_FILENAME,
            )
        for name, weights in weights_dict.items():
            plot_allocation_heatmap(
                weights,
                title=f'Weekly Allocation — {_strategy_label(name)}',
                save_path=outdir / f'heatmap_{name}.pdf',
            )

    print(f'\n[ALL FIGURES SAVED IN] {outdir}')
