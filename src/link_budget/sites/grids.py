"""Candidate site grids: hexagonal points over land, generated once as shared data.

A grid is defined in the site catalog by its spacing, an origin node and named
region polygons. Rows of constant latitude are spacing*sqrt(3)/2 apart and
alternate rows are shifted by half a spacing, so every node is `spacing_km` from
its six neighbours. Every region takes its nodes from this one lattice, so
distant regions share the spacing and the node IDs do not depend on the other
regions. Site altitude is the Copernicus DEM (90 m) value from the Open-Meteo
elevation API; points at 0 m are taken as sea and dropped.
"""

import json
import logging
import math

from matplotlib.path import Path as Polygon
import numpy as np

from link_budget.core.datastore import atomic_write, grid_file
from link_budget.sources.elevation import fetch_elevations

KM_PER_DEG = math.pi*6371.0/180  # Spherical Earth, consistent with the spacing in km


def grid_regions(spec):
    """Region polygons of a grid, {name: [[lon, lat], ...]} as arrays, in catalog order."""
    if 'region' in spec:
        raise ValueError('Grid region was replaced by regions, a mapping of region name to [[lon, lat], ...]')
    regions = spec.get('regions')
    if not isinstance(regions, dict) or not regions:
        raise ValueError('Grid regions must map each region name to its [[lon, lat], ...] polygon')
    polygons = {}
    for name, vertices in regions.items():
        try:
            polygon = np.asarray(vertices, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Grid region {name} must list [lon, lat] vertices') from exc
        if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or not np.isfinite(polygon).all():
            raise ValueError(f'Grid region {name} must list at least three [lon, lat] vertices')
        polygons[name] = polygon
    return polygons


def grid_points(spec):
    """(lat, lon) hexagonal nodes through the origin inside any region, by rows from the south.

    A node inside several regions appears once.
    """
    spacing = float(spec['spacing_km'])
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('Grid spacing_km must be finite and positive')
    lat0, lon0 = map(float, spec['origin'])
    row_step = spacing*math.sqrt(3)/2/KM_PER_DEG
    nodes = {}  # (row, column): (lat, lon)
    for region in grid_regions(spec).values():
        polygon = Polygon(region)
        (lon_min, lat_min), (lon_max, lat_max) = region.min(axis=0), region.max(axis=0)
        for row in range(math.floor((lat_min-lat0)/row_step), math.ceil((lat_max-lat0)/row_step)+1):
            lat = lat0 + row*row_step
            if not -90 < lat < 90:
                continue
            lon_step = spacing/(KM_PER_DEG*math.cos(math.radians(lat)))
            shift = 0.5*(row % 2)
            for column in range(math.floor((lon_min-lon0)/lon_step - shift),
                                math.ceil((lon_max-lon0)/lon_step - shift)+1):
                lon = lon0 + (column+shift)*lon_step
                if polygon.contains_point((lon, lat)):
                    # About 10 m: stable IDs and weather/pass cache identities.
                    nodes[row, column] = (round(lat, 4), round(lon, 4))
    return [nodes[key] for key in sorted(nodes)]


def point_id(lat, lon):
    """Readable, file-safe ID in hundredths of a degree, e.g. g4000n00400w."""
    return (f"g{round(abs(lat)*100):04d}{'n' if lat >= 0 else 's'}"
            f"{round(abs(lon)*100):05d}{'e' if lon >= 0 else 'w'}")


def generate_grid(data_root, name, geometry, refresh=False, elevation=fetch_elevations):
    """Write the land points of a grid once; reuse them while its geometry holds."""
    path = grid_file(data_root, name, geometry)
    if path.exists() and not refresh:
        logging.info('Reusing grid %s: %s', name, path)
        return path
    points = grid_points(geometry)
    land = [(lat, lon, alt) for (lat, lon), alt in zip(points, elevation(points)) if alt > 0]
    if not land:
        raise ValueError(f'Grid {name} contains no land points')
    sites = {point_id(lat, lon): {'lat': lat, 'lon': lon, 'alt': alt} for lat, lon, alt in land}
    if len(sites) != len(land):
        raise ValueError(f'Grid {name} is too fine for unique point IDs')
    payload = {'grid': name, 'geometry': geometry, 'altitude_source': 'Copernicus DEM GLO-90 (Open-Meteo)',
               'sea_points_dropped': len(points)-len(land), 'sites': sites}
    with atomic_write(path) as temporary:
        temporary.write_text(json.dumps(payload, indent=1)+'\n')
    logging.info('Grid %s: %d land points (%d at sea dropped) in %s',
                 name, len(land), len(points)-len(land), path)
    return path
