"""Volume of individual stations in every scenario, for site sets small enough to read."""

import matplotlib.pyplot as plt

from link_budget.core.results import SCENARIOS
from link_budget.reporting.figures.style import GRID_ALPHA, SCENARIO_COLORS, tbit

COLORS = [SCENARIO_COLORS[name] for name in SCENARIOS]


def annual_figure(title, annual):
    """Bars of the volume of each station in every scenario, from the annual table."""
    volumes = tbit(annual.set_index('station')[list(SCENARIOS)])
    ax = volumes.plot.bar(figsize=(12, 6), color=COLORS, rot=0)
    ax.set(xlabel='station', ylabel='annual volume (Tbit/yr)', title=f'{title}: annual volume of each station')
    ax.legend(title='scenario')
    ax.grid(axis='y', alpha=GRID_ALPHA)
    return ax.figure


def monthly_figures(title, monthly):
    """(station, figure) with the volume of each month in every scenario, from the monthly table. Months
    are labelled with their year when the period spans several years."""
    several_years = monthly['year'].nunique() > 1
    for station, months in monthly.groupby('station', sort=False):
        labels = (months['year'].astype(str) + '-' + months['month'] if several_years else months['month'])
        fig, ax = plt.subplots(figsize=(12, 6))
        for name, color in zip(SCENARIOS, COLORS):
            ax.plot(range(len(months)), tbit(months[name]), marker='o', linewidth=2, color=color, label=name)
        ax.set_xticks(range(len(months)), labels)
        ax.set(xlabel='month', ylabel='monthly volume (Tbit)', title=f'{title}: monthly volume of {station}')
        ax.set_ylim(bottom=0)
        ax.legend(title='scenario')
        ax.grid(axis='y', alpha=GRID_ALPHA)
        yield station, fig
