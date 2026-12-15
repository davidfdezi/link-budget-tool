"""How the volume of the site sets of a study depends on the peak elevation of its passes."""

import matplotlib.pyplot as plt

from link_budget.reporting.figures.style import GRID_ALPHA, SITE_SET_COLORS


def elevation_figure(title, profiles):
    """Closed fraction of the passes and share of the volume against peak elevation.

    `profiles` maps a label (a site set and its terminal) to its elevation table.
    """
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14, 4.2))
    for (label, table), color in zip(profiles.items(), SITE_SET_COLORS):
        middle = (table['elevation_from_deg'] + table['elevation_to_deg']) / 2
        style = dict(marker='o', ms=4, color=color, label=label)
        a1.plot(middle, 100*table['closed_fraction_ideal'], **style)
        a2.plot(middle, 100*table['closed_fraction_real'], **style)
        a3.plot(middle, table['volume_share_pct_real'], **style)
    a1.set(ylabel='pass time with the link closed (%)', title='Ideal: free space and receive optics')
    a2.set(ylabel='pass time with the link closed (%)', title='Real: every loss and the clouds')
    a3.set(ylabel='share of the real volume (%)', title='Where the real volume comes from')
    for ax in (a1, a2, a3):
        ax.set(xlabel='peak elevation of the pass (deg)')
        ax.grid(alpha=GRID_ALPHA)
    a1.set_ylim(0, 105)
    a2.set_ylim(bottom=0)
    a3.legend(fontsize=8)
    fig.suptitle(f'{title}: closed pass time and volume against peak elevation')
    return fig
