"""Land of any map region, from the Natural Earth 1:50m polygons.

Download ne_50m_land (https://www.naturalearthdata.com/downloads/50m-physical-vectors/)
into data/basemaps/. The shapefile is read directly, without GIS dependencies.
"""

from dataclasses import dataclass
import math
import struct

from matplotlib.path import Path
import numpy as np

from link_budget.reporting.figures.style import COAST_COLOR, LAND_COLOR
from link_budget.sites.grids import KM_PER_DEG

MARGIN_DEG = .3
INSET_GAP_KM = 300  # A region farther than this from the first region of a grid is drawn in an inset
WIDEN_STEP_DEG = .1  # The main map widens by these steps to make room for its insets
INSET_ZORDER = 10  # Above every mark of the main map
TITLE_ROOM_IN = 1.6  # Height of a map figure beyond its main map: titles and margins


def polygons(path):
    """Rings of every polygon record ([lon, lat] arrays) of an ESRI shapefile."""
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}; download ne_50m_land from Natural Earth into {path.parent}')
    data = path.read_bytes()
    position = 100
    while position < len(data):
        _, length = struct.unpack('>2i', data[position:position+8])
        record = data[position+8:position+8+2*length]
        position += 8 + 2*length
        if struct.unpack('<i', record[:4])[0] != 5:  # Polygon records only
            continue
        n_parts, n_points = struct.unpack('<2i', record[36:44])
        parts = [*struct.unpack(f'<{n_parts}i', record[44:44+4*n_parts]), n_points]
        points = np.frombuffer(record[44+4*n_parts:44+4*n_parts+16*n_points]).reshape(-1, 2)
        for first, last in zip(parts[:-1], parts[1:]):
            yield points[first:last]


def _box(regions, margin=0.):
    """(lon min, lon max, lat min, lat max) of [lon, lat] polygons."""
    corners = np.concatenate([np.asarray(region, dtype=float) for region in regions])
    (lon_min, lat_min), (lon_max, lat_max) = corners.min(axis=0) - margin, corners.max(axis=0) + margin
    return lon_min, lon_max, lat_min, lat_max


def _overlaps(ring, box):
    lon_min, lon_max, lat_min, lat_max = box
    return (ring[:, 0].max() > lon_min and ring[:, 0].min() < lon_max
            and ring[:, 1].max() > lat_min and ring[:, 1].min() < lat_max)


def _gap_km(a, b):
    """Shortest distance between two boxes, zero when they overlap."""
    dlon, dlat = max(a[0]-b[1], b[0]-a[1], 0.), max(a[2]-b[3], b[2]-a[3], 0.)
    return KM_PER_DEG*math.hypot(dlon*math.cos(math.radians((a[2]+a[3]+b[2]+b[3])/4)), dlat)


def _covers_land(box, rings):
    """Whether any land ring reaches into a box: a vertex inside it, or its corners or centre on land."""
    lon_min, lon_max, lat_min, lat_max = box
    probes = [(lon_min, lat_min), (lon_min, lat_max), (lon_max, lat_min), (lon_max, lat_max),
              ((lon_min+lon_max)/2, (lat_min+lat_max)/2)]
    for ring in rings:
        if not _overlaps(ring, box):
            continue
        inside = ((ring[:, 0] > lon_min) & (ring[:, 0] < lon_max) & (ring[:, 1] > lat_min) & (ring[:, 1] < lat_max))
        if inside.any() or Path(ring).contains_points(probes).any():
            return True
    return False


@dataclass(frozen=True)
class Basemap:
    """Land rings inside an extent, and the [lon, lat] region polygons of the grid it shows."""
    regions: list
    extent: tuple  # (lon min, lon max, lat min, lat max)
    rings: list

    @classmethod
    def of(cls, regions, rings, extent=None):
        """Map of some regions, around them unless an extent is given."""
        extent = extent or _box(regions, MARGIN_DEG)
        return cls(regions, extent, [ring for ring in rings if _overlaps(ring, extent)])

    def draw(self, ax):
        """Grey land on axes of equal distances at the central latitude, without ticks."""
        for ring in self.rings:
            ax.fill(ring[:, 0], ring[:, 1], color=LAND_COLOR, ec=COAST_COLOR, lw=.4, zorder=0)
        lon_min, lon_max, lat_min, lat_max = self.extent
        ax.set(xlim=(lon_min, lon_max), ylim=(lat_min, lat_max), xticks=[], yticks=[],
               aspect=1/np.cos(np.radians((lat_min+lat_max)/2)))


@dataclass(frozen=True)
class GridMap:
    """The regions of a grid: a main map of the first region and those near it, and an inset per distant region.

    A region whose bounding box lies more than INSET_GAP_KM from the box of the first
    region would leave most of a single map empty, so it is drawn in an inset at the same
    scale, in the corner of the main map that faces it (several insets of one corner side by
    side). The main map widens on that side until its insets cover no land.
    """
    main: Basemap
    insets: list  # (Basemap, (lon, lat, width, height) of its frame in the coordinates of the main map)
    corners: list  # Corners of the main map that hold insets, e.g. 'lower left'

    @classmethod
    def around(cls, regions, shapefile):
        return cls.of(regions, list(polygons(shapefile)))

    @classmethod
    def of(cls, regions, rings):
        regions = [np.asarray(region, dtype=float) for region in regions]
        first = _box(regions[:1])
        near = [region for region in regions if _gap_km(first, _box([region])) <= INSET_GAP_KM]
        far = [region for region in regions if _gap_km(first, _box([region])) > INSET_GAP_KM]
        lon_min, lon_max, lat_min, lat_max = _box(near, MARGIN_DEG)
        # A degree of longitude of the main map spans `scale` times the km of a degree of latitude.
        scale = math.cos(math.radians((lat_min+lat_max)/2))
        rows = {}  # Corner (west, south): its insets as (region, extent, width, height) in main-map degrees
        for region in far:
            box = _box([region], MARGIN_DEG)
            width = (box[1]-box[0])*math.cos(math.radians((box[2]+box[3])/2))/scale
            corner = ((box[0]+box[1])/2 < (lon_min+lon_max)/2, (box[2]+box[3])/2 < (lat_min+lat_max)/2)
            rows.setdefault(corner, []).append((region, box, width, box[3]-box[2]))

        def room(corner, widening):
            """Area the insets of a corner cover, with a margin towards the land, once their side widens."""
            west, south = corner
            width = sum(inset[2] for inset in rows[corner]) + MARGIN_DEG/scale
            height = max(inset[3] for inset in rows[corner]) + MARGIN_DEG
            lons = (lon_min-widening, lon_min-widening+width) if west else (lon_max+widening-width, lon_max+widening)
            return (*lons, *((lat_min, lat_min+height) if south else (lat_max-height, lat_max)))

        widenings = {}
        for west in (True, False):
            corners = [corner for corner in rows if corner[0] == west]
            widening, limit = 0., 2*max([room(corner, 0)[1]-room(corner, 0)[0] for corner in corners], default=0.)
            while widening < limit and any(_covers_land(room(corner, widening), rings) for corner in corners):
                widening += WIDEN_STEP_DEG
            widenings[west] = widening
        extent = (lon_min-widenings[True], lon_max+widenings[False], lat_min, lat_max)
        insets = []
        for (west, south), row in rows.items():
            lon = extent[0] if west else extent[1]
            for region, box, width, height in row:
                frame = (lon if west else lon-width, lat_min if south else lat_max-height, width, height)
                insets.append((Basemap.of([region], rings, box), frame))
                lon += width if west else -width
        corners = [f"{'lower' if south else 'upper'} {'left' if west else 'right'}" for west, south in rows]
        return cls(Basemap.of(near, rings, extent), insets, corners)

    @property
    def maps(self):
        """The main map, then every inset."""
        return [self.main, *(basemap for basemap, _ in self.insets)]

    def figure_height(self, map_width, largest):
        """Height (inches) of a figure whose main map is `map_width` inches wide: no taller than the map needs,
        so a wide map with insets leaves no empty bands, and at most `largest`."""
        lon_min, lon_max, lat_min, lat_max = self.main.extent
        aspect = (lon_max-lon_min)*math.cos(math.radians((lat_min+lat_max)/2))/(lat_max-lat_min)
        return min(largest, TITLE_ROOM_IN + map_width/aspect)

    @property
    def legend_corner(self):
        """First corner of the main map without an inset."""
        return next((corner for corner in ('lower left', 'upper left', 'lower right', 'upper right')
                     if corner not in self.corners), 'best')

    def draw(self, ax):
        """The main map on `ax` and every inset in its corner; returns all the axes, main first."""
        self.main.draw(ax)
        axes = [ax]
        for basemap, frame in self.insets:
            inset = ax.inset_axes(frame, transform=ax.transData, zorder=INSET_ZORDER)
            basemap.draw(inset)
            axes.append(inset)
        return axes
