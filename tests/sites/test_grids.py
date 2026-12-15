"""Candidate grids: hexagonal geometry and land selection."""
import json

import numpy as np
import pytest

from link_budget.core.datastore import grid_file
from link_budget.sites.grids import generate_grid, grid_points, KM_PER_DEG, point_id

SQUARE = {'spacing_km': 100, 'origin': [40.0, -4.0],
          'regions': {'square': [[-8.0, 37.0], [0.0, 37.0], [0.0, 43.0], [-8.0, 43.0]]}}


def distance_km(a, b):
    p1, l1, p2, l2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    return KM_PER_DEG*np.degrees(np.arccos(np.clip(
        np.sin(p1)*np.sin(p2) + np.cos(p1)*np.cos(p2)*np.cos(l1-l2), -1, 1)))


def test_nodes_are_spacing_apart_from_their_six_neighbours():
    points = grid_points(SQUARE)
    assert (40.0, -4.0) in points
    inner = [p for p in points if 38.5 < p[0] < 41.5 and -6.5 < p[1] < -1.5]
    for point in inner:
        distances = sorted(distance_km(point, other) for other in points if other != point)
        # Six neighbours at the spacing; the next ring is sqrt(3) times farther.
        assert distances[:6] == pytest.approx([100.]*6, rel=0.02)
        assert distances[6] > 1.6*100


def test_region_polygon_bounds_the_nodes():
    triangle = dict(SQUARE, regions={'triangle': [[-8.0, 37.0], [0.0, 37.0], [-4.0, 43.0]]})
    points = grid_points(triangle)
    assert 0 < len(points) < len(grid_points(SQUARE))
    assert all(37 <= lat <= 43 and -8 <= lon <= 0 for lat, lon in points)
    with pytest.raises(ValueError, match='spacing_km'):
        grid_points(dict(SQUARE, spacing_km=0))


def test_distant_regions_share_one_lattice():
    island = [[-17.0, 27.0], [-15.0, 27.0], [-15.0, 29.0], [-17.0, 29.0]]
    points = grid_points(dict(SQUARE, regions={**SQUARE['regions'], 'island': island}))
    assert points[:len(points)-len(grid_points(SQUARE))] == grid_points(dict(SQUARE, regions={'island': island}))
    assert points[-len(grid_points(SQUARE)):] == grid_points(SQUARE)  # Rows from the south
    # Rows far from the origin keep the spacing along them.
    row = [p for p in points if p[0] == points[0][0]]
    assert [distance_km(a, b) for a, b in zip(row, row[1:])] == pytest.approx([100.]*(len(row)-1), rel=1e-3)
    # A node inside overlapping regions appears once.
    assert grid_points(dict(SQUARE, regions={'a': SQUARE['regions']['square'], 'b': SQUARE['regions']['square']})) \
        == grid_points(SQUARE)


@pytest.mark.parametrize('regions,message', [
    ({}, 'regions must map'), ([[-8.0, 37.0], [0.0, 37.0], [0.0, 43.0]], 'regions must map'),
    ({'line': [[-8.0, 37.0], [0.0, 37.0]]}, 'region line must list at least three'),
    ({'ragged': [[-8.0, 37.0], [0.0], [0.0, 43.0]]}, 'region ragged must list')])
def test_invalid_regions_are_named(regions, message):
    with pytest.raises(ValueError, match=message):
        grid_points(dict(SQUARE, regions=regions))


def test_a_single_region_key_asks_for_named_regions():
    old = {key: value for key, value in SQUARE.items() if key != 'regions'}
    with pytest.raises(ValueError, match='replaced by regions'):
        grid_points(dict(old, region=SQUARE['regions']['square']))


def test_point_ids_are_readable_and_file_safe():
    assert point_id(40.0, -4.0) == 'g4000n00400w'
    assert point_id(-33.456, 151.2) == 'g3346s15120e'


def sea_west_of(lon_limit):
    """Stub DEM: 0 m (sea) west of a meridian, 500 m elsewhere."""
    calls = []

    def elevation(points):
        calls.append(len(points))
        return [0. if lon < lon_limit else 500. for _, lon in points]
    return elevation, calls


def test_land_points_are_stored_once_unless_refreshed(tmp_path):
    elevation, calls = sea_west_of(-6.0)
    stored = generate_grid(tmp_path, 'test_grid', SQUARE, elevation=elevation)
    assert stored.parent == tmp_path/'grids' and stored.name.startswith('test_grid_')
    land = [p for p in grid_points(SQUARE) if p[1] >= -6.0]
    points = json.loads(stored.read_text())
    assert len(points['sites']) == len(land)
    assert points['sites']['g4000n00400w'] == {'lat': 40.0, 'lon': -4.0, 'alt': 500.}
    assert generate_grid(tmp_path, 'test_grid', SQUARE, elevation=elevation) == stored and len(calls) == 1
    generate_grid(tmp_path, 'test_grid', SQUARE, refresh=True, elevation=elevation)
    assert len(calls) == 2


def test_grid_identity_is_its_geometry():
    reference = grid_file('data', 'test_grid', SQUARE)
    assert grid_file('data', 'test_grid', dict(SQUARE)) == reference
    assert grid_file('data', 'test_grid', dict(SQUARE, spacing_km=50)) != reference
