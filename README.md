# Link Budget Tool

Expected-capacity simulator for LEO-to-ground optical downlinks. For every
satellite and ground site of a study it:

1. downloads the historical orbital elements of the satellite and propagates
   its passes over each site;
2. downloads the hourly weather of each site;
3. evaluates the optical link budget at every sample of every pass and
   integrates the volume of each pass;
4. tabulates the volume of each station and selects the network of stations
   with the largest volume;
5. draws the figures of the study from its tables.

## Installation

Python 3.12 or later:

```bash
pip install -e ".[dev]"
```

`[dev]` adds pytest and ruff. The package installs the `link-budget` command,
equivalent to `python -m link_budget`.

The tool downloads from the IAU CPS SatChecker and ETH Zurich satellite
archives (orbital elements) and from the Open-Meteo Historical Forecast and
Elevation APIs (weather and grid altitudes). Maps of grids also need the
Natural Earth 1:50m land polygons: place `ne_50m_land.shp` (from the
`ne_50m_land` archive at naturalearthdata.com) in `data/basemaps/`.

## Quick start

```bash
link-budget run configs/studies/iberia_2024_ukmo.yml        # every step of a study
link-budget run configs/studies/iberia_2024_ukmo.yml --satellites iss --sites observatories
link-budget schedule configs/studies/iberia_2024_ukmo.yml --stations snv caha --name snv_caha
```

`run` reuses everything already stored, so it can be repeated after an
interruption and only the missing parts are computed. Results go to
`results/<study name>/`, shared inputs to `data/`.

## Configuration

What to calculate is data, not code:

- `configs/model.yml`: the physical model (link, atmosphere, terminals and
  station optics), commented line by line with units and sources;
- `configs/catalog.yml`: the satellites and site sets that studies select by
  name;
- `configs/studies/`: one file per study, combining model, catalog, period and
  selections.

Another year, region, orbit or model variant is another study file.

### Studies

```yaml
# configs/studies/iberia_2024_ukmo.yml
name: iberia_2024_ukmo
model: ../model.yml
catalog: ../catalog.yml
settings: {weather_model: ukmo_global_deterministic_10km}
paths: {data_root: ../../data, results_root: ../../results}
period: {start: "2024-01-01", end: "2024-12-31"}
satellites: [iss, skysat_c1, flying_laptop, sentinel_1a]
sites: [observatories, iberia_25km]
selection: {sites: iberia_25km, size: 10, swaps_up_to: 10, exact_up_to: 2}
comparison: {references: observatories, network: iberia_25km}
```

| Key | Required | Meaning |
| --- | --- | --- |
| `name` | yes | Study name; results go to `<results_root>/<name>/` |
| `model`, `catalog` | yes | Model and catalog files, relative to the study file |
| `paths.data_root`, `paths.results_root` | yes | Shared input and result roots, relative to the study file |
| `period.start`, `period.end` | yes | UTC dates `YYYY-MM-DD`; `end` includes the entire final day |
| `satellites` | yes | Keys of `catalog.yml: satellites` |
| `sites` | yes | Keys of `catalog.yml: sites` (site sets) |
| `settings` | no | Replaces keys of `model.yml: settings` (for example `weather_model`) |
| `model_overrides` | no | Changes any part of the model, merged key by key (`null` removes a key) |
| `selection` | no | Network selection of the `select` step |
| `comparison` | no | Compares the selected network with reference stations |

```yaml
selection:
  sites: iberia_25km      # Site set whose sites are the candidates
  size: 10                # Largest greedy network
  swaps_up_to: 10         # Swap search for greedy networks up to this size (default 0)
  exact_up_to: 2          # Exhaustive search up to this size (default 0)
  # scenario: real        # Scenario whose volume drives the selection (default real)
  # fixed: [...]          # Stations always in the network
  # exclude: [...]        # Stations never selected
comparison:
  references: observatories   # Site set of single reference stations
  network: iberia_25km        # Site set of the selected network
model_overrides:              # Example: binary clouds, clear below 20 % cover
  atmosphere:
    clouds: {model: cloud_cover_threshold, clear_below_percent: 20}
```

Every satellite combined with every site set is one **run**. The figures of the
selection need `selection.sites` to be a grid and `swaps_up_to` of at least 2.

`configs/studies/` holds the base studies of 2024 for two weather models
(`*_gfs`, `*_ukmo`), the same studies over 2023, and sensitivity studies:
binary clouds (`*_clouds20/50/80`), an extinction layer with a fixed top
(`*_haze_top_1km`) and 3 or 6 dB more transmit power (`*_margin3db`,
`*_margin6db`).

### Catalog

```yaml
satellites:
  iss:
    name: "ISS"
    cat_id: 25544                       # NORAD catalog number
    max_tle_age_days: 3                 # Default 3
    orbital_sources: [satchecker, eth]  # Default both
sites:
  observatories:                        # Named stations
    locations:
      snv: {name: "Sierra_Nevada_OSN", lat: 37.064167, lon: -3.384722, alt: 2896, gs_type: large_aperture}
  iberia_25km:                          # Generated grid
    gs_type: small_aperture
    grid:
      spacing_km: 25
      origin: [40.0, -4.0]
      regions:                          # Region name: [[lon, lat], ...]
        peninsula: [[-10.0, 44.2], ...]
```

`gs_type` is a station class of `ground_optics` in the model. A grid covers its
`regions` with nodes `spacing_km` apart; nodes at sea level are dropped.

## Commands

```text
link-budget [-v] run STUDY [--steps STEP ...] [--satellites SAT ...] [--sites SET ...] [--stations ID ...]
                           [--samples] [--refresh]
link-budget [-v] schedule STUDY (--stations ID ... | --networks FILE [--column COLUMN] [--keep COLUMN ...])
                                --name NAME [--satellites SAT ...] [--sites SET ...]
```

`-v` logs debugging detail. Each command also writes its log to
`results/<study>/logs/<command>.log`.

### `run`

Runs the selected steps for every satellite and site set of the study.

| Option | Effect |
| --- | --- |
| `--steps STEP ...` | Steps to run (default: all, in the order of [Steps](#steps)) |
| `--satellites SAT ...` | Restrict to these satellites of the study |
| `--sites SET ...` | Restrict to these site sets of the study |
| `--stations ID ...` | Restrict the `weather`, `passes` and `link` steps to these stations |
| `--samples` | Also store per-sample results (about ten times larger than per-pass volumes) |
| `--refresh` | Recompute the stored outputs of the selected `grids`, `weather`, `orbits`, `passes` and `link` steps |

```bash
link-budget run configs/studies/iberia_2024_ukmo.yml --steps link summary figures
link-budget run configs/studies/iberia_2024_ukmo.yml --satellites iss --sites observatories --stations snv --samples
```

### `schedule`

Computes the volume of given networks with the stored passes of a study,
without recomputing anything else. The networks are one list of stations
(`--stations`) or the rows of a CSV file (`--networks`), for example the
selection table of another study.

| Option | Effect |
| --- | --- |
| `--stations ID ...` | One network of these stations |
| `--networks FILE` | A CSV file with one network per row |
| `--column COLUMN` | Column of `FILE` with the station IDs joined by ` + ` (default `stations`) |
| `--keep COLUMN ...` | Columns of `FILE` copied to the result |
| `--name NAME` | Required: name of the result table, `tables/<set>/<NAME>_<sat>.csv` |
| `--satellites SAT ...`, `--sites SET ...` | Restrict to these satellites and site sets |

```bash
link-budget schedule configs/studies/iberia_2023_ukmo.yml --sites iberia_25km --name networks_of_2024 \
    --networks results/iberia_2024_ukmo/tables/iberia_25km/network_selection_swaps_iss.csv \
    --column swapped_stations --keep n_stations --satellites iss
```

## Steps

| Step | Does | Reuse rule |
| --- | --- | --- |
| `grids` | Generates the land nodes of each grid | Reused while the grid geometry is unchanged |
| `weather` | Downloads the hourly weather of every site | Reused per site, period and weather model |
| `orbits` | Downloads and validates the orbital elements of the period; writes the `orbits` table | Reused if the stored archive covers the period |
| `passes` | Propagates the passes above the elevation mask at every site | Reused per orbital archive, site, mask and sampling rate |
| `link` | Evaluates the link budget; stores per-pass volumes and margin profile per station | Recomputed when missing or computed by other code |
| `summary` | Writes the tables of the run | Rewritten when any per-pass volume is newer |
| `select` | Selects networks and compares them with the references | Every time |
| `figures` | Draws the figures of the study | Every time |

Each step needs the outputs of the previous ones. Passes and link budgets of
different stations run in parallel, one process per core. Weather downloads are
sequential and wait out the Open-Meteo rate limits, so the first download of a
large grid takes long. Results are written atomically, so an interrupted run
resumes without partial results.

## Storage and recomputation

Inputs are shared by all studies, and their file names carry a digest of what
determines them, so a new study reuses every input that has not changed:

| Input | Path |
| --- | --- |
| Grid | `data/grids/<set>_<digest>.json` |
| Orbital elements | `data/orbital/<cat_id>/<start>_<end>.json` |
| Passes | `data/passes/<cat_id>/<start>_<end>/<station>_<digest>.parquet` |
| Weather | `data/weather/<start>_<end>/<station>_<digest>.parquet` |
| Basemap | `data/basemaps/ne_50m_land.shp` (placed manually) |

Passes are the largest input (about 9 MB per site, satellite and year). Only the
`link` step reads them, so they can be deleted once it is complete; `passes`
regenerates them when needed.

Each run directory, `results/<study>/runs/<satellite>/<site set>/`, stores its
resolved configuration (`config.yml`) and its digest and provenance
(`metadata.json`). A run refuses a different configuration: after changing the
model, the period or a site set, give the study a new name or remove its run
directories. A change of the calculation code needs nothing: the `link` step
recomputes the stations computed by other code.

Inputs replaced in place are not detected:

| After | Do |
| --- | --- |
| `--steps orbits --refresh` | `--steps link --refresh` |
| `--steps weather --refresh` or `--steps passes --refresh` | `--steps link --refresh` |

## Outputs

```text
results/<study>/
├── logs/<command>.log
├── runs/<satellite>/<site set>/
│   ├── config.yml
│   ├── metadata.json
│   └── capacity/
│       ├── <station>_margin_profile.parquet
│       ├── <station>_pass_volumes.parquet
│       └── <station>_samples.parquet          # With --samples
├── tables/orbits.csv
├── tables/<site set>/<table>_<satellite>.csv
├── figures/elevation_<satellite>.png
└── figures/<site set>/...
```

Volumes are in Mbit in tables and in Tbit in figures. Each sample and pass is
evaluated in five scenarios, which suffix the per-sample columns
(`Prx_real_dBm`, `Data_ideal_Mbit`) and name the scenario columns of the tables:

| Scenario | Detector power includes | Fades in the outage model | Rate weighting |
| --- | --- | --- | --- |
| `ideal` | Transmitter EIRP, free-space loss, receive gain and optical efficiency, aligned detector clipping | none | none |
| `pointing` | `ideal` + mean TX and RX pointing loss | TX pointing jitter | none |
| `atmosphere` | `ideal` + Kim extinction; daytime background raises the threshold | scintillation | none |
| `weather` | as `atmosphere` | scintillation | clear-sky fraction |
| `real` | `atmosphere` + pointing; background | scintillation and TX jitter | clear-sky fraction, acquisition time, Sun exclusion |

Detector capture is split into aligned clipping (`L_rx_collection_dB`) and the
additional loss from RX pointing (`L_rx_pointing_dB`), for either a fixed
Gaussian image or the short-exposure turbulent image derived from the Fried
parameter.

| Table | Content |
| --- | --- |
| `orbits` | Inclination, altitude and LTAN range of each satellite |
| `annual`, `monthly` | Volume of each station per year and per month |
| `elevation` | Passes, closed fraction and volume share per 10° of peak elevation |
| `closure` | Closed fraction of all the pass time of the run |
| `margin` | Clear-sky link margin of each station per 10° of elevation |
| `network_selection` | Greedy networks of every size |
| `network_selection_swaps` | Greedy networks improved by swaps |
| `network_selection_exact` | Exhaustive optimum of the smallest sizes |
| `comparison` | Smallest network that matches each reference station |
| `<NAME>` | Networks scheduled by `schedule --name NAME` |

| Figure | Content |
| --- | --- |
| `<set>/sites.png` | Altitudes of the grid nodes |
| `<set>/heatmap_<sat>.png` | Volume of one station at each grid node |
| `<set>/annual_<sat>.png`, `<set>/monthly/<sat>/<station>.png` | Volume per named station, and per month |
| `<set>/network_curve_<sat>.png` | Network volume and marginal gain against size |
| `<set>/selected_networks_<sat>.png` | Maps of the selected networks |
| `<set>/comparison_<sat>.png` | Network against the single reference stations |
| `elevation_<sat>.png` | Closed fraction and volume share against peak elevation |

## Code layout

```text
configs/                   # Model, catalog and studies
src/link_budget/
├── cli.py                 # Reads arguments and calls the workflow
├── core/                  # Configuration, studies, data paths, runs, result storage, processes, HTTP
├── sources/               # Downloads of orbital elements, weather and elevation
├── sites/                 # Candidate grids
├── orbits/                # Passes over a site
├── link/                  # Physical model: budget, channel and terminals
├── network/               # Scheduling and selection of stations
├── reporting/             # Tables and figures
└── workflow/              # The steps: read inputs, call the calculations, store results
tests/                     # Same layout as src/link_budget, plus integration/
data/                      # Shared inputs (not versioned)
results/                   # Results of each study (not versioned)
```

Each layer imports only from the layers before it. Downloads are implemented
only in `sources/`.

## Testing

```bash
python -m pytest
python -m ruff check src tests
```

The tests follow the layout of `src/link_budget` and include an integration
suite and a reproduction of a published reference link budget
(`tests/link/test_published_link_budget.py`). Several tests use
`configs/model.yml`, so changing its values can change their expected results.
CI (`.gitea/workflows/tests.yaml`) runs ruff and pytest on every push and pull
request.
