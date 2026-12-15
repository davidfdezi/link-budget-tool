"""Maps of a value computed at every point of a grid, up to the coast."""

from matplotlib.patches import PathPatch
from matplotlib.path import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from link_budget.reporting.figures.style import VOLUME_COLORMAP
from link_budget.sites.grids import KM_PER_DEG

FIELD_ALPHA = .75  # The land shows through the field
PIXEL_KM = 2.5
BLUR_CELLS = .5  # Gaussian sigma, in grid spacings
MIN_WEIGHT = .01  # Pixels farther from land are not drawn


def _local_km(longitude, latitude):
    return np.column_stack([longitude*np.cos(np.radians(latitude)), latitude])*KM_PER_DEG


class _Raster:
    """Pixels of one map: which are land of its regions, and the nearest point of each."""

    def __init__(self, tree, sigma, basemap):
        lon_min, lon_max, lat_min, lat_max = basemap.extent
        dlat = PIXEL_KM/KM_PER_DEG
        dlon = dlat/np.cos(np.radians((lat_min+lat_max)/2))
        lon, lat = np.meshgrid(np.arange(lon_min, lon_max, dlon), np.arange(lat_min, lat_max, dlat))
        pixels = np.column_stack([lon.ravel(), lat.ravel()])
        in_region = np.any([Path(region).contains_points(pixels) for region in basemap.regions], axis=0)
        on_land = np.any([Path(ring).contains_points(pixels) for ring in basemap.rings], axis=0)
        self.basemap, self.sigma = basemap, sigma
        self.land = (in_region & on_land).reshape(lon.shape)
        self.in_region = in_region.reshape(lon.shape)
        self.nearest = tree.query(_local_km(*pixels.T))[1].reshape(lon.shape)
        self.weight = gaussian_filter(self.land.astype(float), sigma)
        self.extent = (lon_min-dlon/2, lon[0, -1]+dlon/2, lat_min-dlat/2, lat[-1, 0]+dlat/2)

    def raster(self, values):
        filled = np.where(self.land, np.asarray(values, dtype=float)[self.nearest], 0.)
        smooth = gaussian_filter(filled, self.sigma)/np.where(self.weight > 0, self.weight, 1)
        # Sea pixels next to the coast keep the blurred value; the coast path clips them.
        return np.where(self.in_region & (self.weight > MIN_WEIGHT), smooth, np.nan)


class BlurredField:
    """Rasters of grid values up to the coast, blurred over half a cell, one per map of a grid map.

    Each land pixel of the regions takes its nearest point (the nearest-point
    regions of a hexagonal grid are its cells), so the coastal strip beyond the
    outer cells repeats them. The blur is normalised by the blurred land mask, so
    the coast does not fade towards zero. Only a visual smoothing: the data keep
    the grid resolution.
    """

    def __init__(self, nodes, spacing_km, grid_map):
        self.grid_map = grid_map
        tree = cKDTree(_local_km(nodes.lon.to_numpy(), nodes.lat.to_numpy()))
        self.maps = [_Raster(tree, BLUR_CELLS*spacing_km/PIXEL_KM, basemap) for basemap in grid_map.maps]

    def rasters(self, values):
        """The raster of every map, main map first."""
        return [raster.raster(values) for raster in self.maps]


def _draw_field(ax, field, nodes, column):
    """Field and its largest point on every map, on a scale from zero to the best single station."""
    best = nodes[column].idxmax()
    images = []
    for axes, raster, values in zip(field.grid_map.draw(ax), field.maps, field.rasters(nodes[column])):
        aspect, limits = axes.get_aspect(), (axes.get_xlim(), axes.get_ylim())
        image = axes.imshow(values, extent=raster.extent, origin='lower', cmap=VOLUME_COLORMAP,
                            vmin=0, vmax=nodes['real'].max(), alpha=FIELD_ALPHA, interpolation='bilinear', zorder=2)
        axes.set(aspect=aspect, xlim=limits[0], ylim=limits[1])
        coast = Path.make_compound_path(*[Path(ring) for ring in raster.basemap.rings])
        image.set_clip_path(PathPatch(coast, transform=axes.transData))
        axes.plot(nodes.lon[best], nodes.lat[best], 'o', ms=9, mfc='none', mec='black', mew=2, zorder=6)
        images.append(image)
    return images[0], best


def _place(node):
    return f"{node.lat:.2f}° N {abs(node.lon):.2f}° {'E' if node.lon >= 0 else 'W'}, {node.alt:.0f} m"


def volume_map(title, nodes, spacing_km, field):
    """Annual real volume of one station at each grid cell."""
    fig, ax = plt.subplots(figsize=(9.5, field.grid_map.figure_height(7.7, 7.5)))
    image, best = _draw_field(ax, field, nodes, 'real')
    fig.colorbar(image, ax=ax, shrink=.75, label='annual real volume of one station (Tbit/yr)')
    node = nodes.loc[best]
    ax.set_title(f'{title}: one station at each {spacing_km} km cell, full link budget\n'
                 f'{nodes.real.min():.1f}–{nodes.real.max():.1f} Tbit/yr; best cell (circle) {node.real:.1f} Tbit/yr '
                 f'at {_place(node)}', fontsize=10)
    return fig
