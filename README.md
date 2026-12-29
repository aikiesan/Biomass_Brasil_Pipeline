# Biomass Brasil Pipeline (`bbp`)

**Same fields, different numbers.** An open, annually updatable pipeline that
compares the two sources of crop *activity data* used in Brazilian biomass
inventories — satellite land cover (**MapBiomas**) and official agricultural
statistics (**IBGE PAM**) — for all 5,571 municipalities, from 2008 onwards,
and carries the difference through to the theoretical methane potential (N1)
of crop residues.

The same ingest also builds the municipal livestock series (**IBGE PPM**:
herds, animal products, milked cows, aquaculture) and the full PAM crop tables
that the PILAR-2b platform's database is built from, so every number the
platform serves can be regenerated from the raw exports.

Developed at the Centro Paulista de Estudos de Biogás e Bioprodutos (CP2b),
NIPE – Unicamp, as the reproducible basis of the paper prepared for *Geocarto
International* (special issue FOSS4G Europe 2026). The data products feed the
PILAR-2b platform.

```
 MapBiomas Col. 11 ─┐                      ┌─ agreement by scale (H1)
 2nd-crop rasters  ─┤                      ├─ divergence predictors (H2)
 IBGE PAM · PPM    ─┼─ ingest → harmonise → area → reconcile → inventory → publish
 IBGE mesh 2025    ─┘                                          │          │
 CP2b factors ─────────────────────────────────────────────────┘          └─ CSV · GeoPackage · manifest
```

## What it answers

| Hypothesis | Question | Stage | Main output |
|---|---|---|---|
| H1 – scale | Do the sources agree in aggregate and diverge per municipality? | `reconcile` | `agreement_by_scale` (municipality → AMC → intermediate region → state → nation); `trend_*`, `landcover_change`: do they also agree on the change between 2008–2012 and 2020–2024? |
| H2 – structure | Is the divergence systematic and explainable? | `reconcile` | `unit_ratios_*`, `predictors` |
| H3 – consequence | Does switching source move N1 and the municipal ranking as much as the conversion-factor uncertainty does? | `inventory` | `n1_municipal`, `source_vs_factor_effect`, `rank_shift` |

## Install

Python ≥ 3.10.

```bash
git clone https://github.com/aikiesan/Biomass_Brasil_Pipeline.git
cd Biomass_Brasil_Pipeline
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

## Configure the inputs

Raw data are **not** in the repository. `config/pipeline.yaml` lists every
input relative to `raw_root` (default: the folder that contains the
repository). To point elsewhere, create `config/paths.local.yaml` (git-ignored):

```yaml
raw_root: "C:/Users/<you>/Documents/Reposicionamento_Submissão_ESD"
```

Then check that every file is found:

```bash
bbp info
```

| Input | Source | Used for |
|---|---|---|
| `BR_Municipios_2025.shp` | IBGE Malha Municipal 2025 | units, label grid, maps |
| `MAPBIOMAS_BRAZIL-COL.11-BIOME_STATE_MUNICIPALITY.xlsx` | MapBiomas Collection 11 statistics | observed area, 2008–2025 |
| `*_agriculture_agricultural_use_second_crop_*.tif` | MapBiomas second-crop layer (beta) | observed 2nd-season corn, 2008–2024 |
| PAM tables 5457, 839, 1612, 1613 (`sidra:` in `pipeline.yaml`) | IBGE SIDRA, Produção Agrícola Municipal | declared area and production, 2008–2025 (2025 preliminary) |
| PPM tables 3939, 74, 94, 3940 (`sidra:` in `pipeline.yaml`) | IBGE SIDRA, Pesquisa da Pecuária Municipal | herds, animal products, milked cows, aquaculture, 2008–2025 (2025 preliminary) |
| `config/conversion_factors.yaml` | CP2b canonical parameters | g, TS, VS/TS, BMP (min/ref/max) |
| SNIS `{year}_SNIS_ConsolidadoMunicipio-*.csv` (`sanitation:` in `pipeline.yaml`) | Ministério das Cidades, SNIS série histórica | urban waste, sewage, population, 2008–2022 |
| SINISA waste and sewage workbooks (`sanitation:` in `pipeline.yaml`) | Ministério das Cidades, SINISA | the same series from 2023 (replaces SNIS); field pairs in `config/sanitation.yaml` |

See [`docs/data_sources.md`](docs/data_sources.md) for versions, access dates
and how to re-export the SIDRA tables.

## Run

```bash
bbp run ingest                 # parse every source once into data/interim/
bbp run sanitation             # SNIS + SINISA -> one urban waste / sewage series (platform feed)
bbp second-crop                # raster zonal statistics (long; resumable; run once per new raster year)
bbp run --from harmonise       # harmonise → area → reconcile → inventory → publish
```

For the paper release, the tables that need the 30 m coverage rasters come from the October 2026 run
(`imports` in `config/profiles/paper.yaml`, checked by SHA-256 and marked `imported` in the manifest):

```bash
bbp --profile paper run ingest             # first: second-crop needs the municipal mesh it writes
bbp --profile paper second-crop
bbp --profile paper run sanitation plants harmonise area reconcile inventory monitor
bbp import-tables              # reach, scale, border share and H2 predictors of October 2026
bbp --profile paper run analyse            # after the import: fits the H2 models on its predictors
bbp demo                       # typology and mandate ruler, recomputed from the imported reach
bbp --profile paper run publish
```

`bbp run` alone runs every tabular stage in order. `bbp check-factors` confirms
that `conversion_factors.yaml` still matches the CP2b canonical parameter file.

Every stage records **invariant checks** in `data/logs/checks_<stage>.json`, for example:

* MapBiomas municipal area is constant across years (|drift| < 0.1 %);
* each crop class still carries the expected label (guards against class renumbering between collections);
* PAM table 839 seasons add up to the table total;
* second-crop national totals match the series published by MapBiomas (± 2 %);
* every aggregation scale sums to the same national total;
* where both sources give the same area, both N1 variants are identical.

A failed `error` check stops the run; `warn` checks are reported and shipped in the release manifest.
`publish` refuses a release while any of its stages has a failed `error` check, and leaves the current release
as it was. Run `bbp paper` after `publish`: `numbers.json` and the workflow figure count its checks too.

## Docker and the database

```bash
copy .env.example .env                   # once (cp on Git Bash)
docker compose up -d db                  # local PostGIS 15 on localhost:5433
docker compose run --rm bbp run          # the pipeline in a pinned environment
docker compose run --rm bbp load         # load results into schema bbp as a new release
bbp load --target prod --yes --keep 2    # publish to the production database (PILAR-2b)
```

`bbp load` writes only inside schema `bbp`, versions every load in
`bbp.release`, and exposes the current release through `bbp.v_*` views for
PILAR-2b. See [`docs/deployment.md`](docs/deployment.md) for Supabase, the
Unicamp VM (SSH tunnel) and the read-only role.

## Outputs

| Table (`data/processed/`) | Grain | Content |
|---|---|---|
| `crop_area` | municipality × year × crop | `a_obs_ha` (MapBiomas), `a_dec_ha`, `a_harv_ha`, `prod_t` (PAM) + SIDRA flags |
| `agreement_by_scale` | scale × crop × year | ratio of totals, log-ratio percentiles, share within ±10/25 %, Lin's CCC, Spearman ρ |
| `unit_ratios_<scale>` | unit × crop × year | A_obs, A_dec, ratio, log-ratio, presence class |
| `trend_units` | scale × unit × crop | mean A_obs and A_dec in the early and late windows (`reconcile.trend_windows`), Δlog of each source, direction class |
| `trend_agreement` | scale × crop | do the sources agree on the change? share with the same sign, by direction, Spearman ρ and Lin's CCC of Δlog, median and total Δlog per source |
| `trend_by_magnitude` | scale × crop × size of change | direction agreement and share of the area by bin of mean \|Δlog\| |
| `landcover_change` | municipality | change in the share of natural vegetation, pasture, mosaic of uses, other crops and forest plantation between the windows (pp, MapBiomas) |
| `trend_landcover` | crop × cover × quantile | Spearman ρ between the trend gap (Δlog map − Δlog PAM) and the cover change; median gap and direction agreement per quantile of the change |
| `predictors` | municipality × year | municipal area, dominant biome, crop share, double-crop intensity (not used by the H2 models, which take second-season maize as a share of the municipality from `crop_area`), new-municipality flag |
| `n1_municipal` | municipality × year × crop × variant | N1 (Nm³ CH₄/yr) at ref/min/max and one-at-a-time bounds |
| `source_vs_factor_effect` | crop × year | \|ln(N1_obs/N1_dec)\| vs ln(N1_max/N1_min) and per-factor widths |
| `rank_shift` | year | Spearman ρ and top-decile turnover of the municipal N1 ranking |
| `livestock` | municipality × year × product | IBGE PPM herds, animal products, milked cows, aquaculture, in physical units; `subset_of` = the total that already contains the product |
| `sanitation` | municipality × year × variable | urban waste, sewage, population on harmonised variables; `survey` = SNIS (≤ 2022) or SINISA (≥ 2023), `field`, `match` |
| `sanitation_continuity` | variable | the SNIS → SINISA break: last SNIS year vs first SINISA year over municipalities reporting both |

`bbp run publish` writes `data/release/bbp_v<version>_<date>/` with gzipped CSVs,
a GeoPackage for the latest common year, `manifest.json` (git commit,
configuration, SHA-256 of every input and output, check summary) and a
self-contained STAC catalogue (`catalog.json`: one collection, one item per
file, with size, SHA-256, row count and columns) — ready to deposit on Zenodo/REDU.
It also copies the manifest to `data/release/manifest.json`, the current release that
`bbp load`, the figures and `scripts/capture_monitor.py` read.

## Paper package

```bash
bbp paper                      # numbers.json, Tables 1–5, Figs 1–7 + S1–S12, captions (profile `paper`)
bbp paper --no-figures         # numbers and tables only
bbp figures --only 4 5         # selected figures
bbp landcover [--budget 150]   # Fig 2 land-cover display rasters from the 30 m coverage (once; resumable;
                               # bbp figures builds them on first use otherwise)
bbp run plants                 # processing plants (ANP, CIBiogás, ANEEL, MAPA SIF): one register, checked
bbp reach [--budget 600]       # crop area within reach of the plants from the 30 m pixels (resumable)
bbp scale                      # the same reach at the pixel, the municipality and the region (MAUP)
bbp demo                       # typology of the regions (CLR, Ward) and the biomethane mandate ruler
bbp explore [--only x01 x04]   # exploratory figures x01–x08, each element also on its own (data/paper/explore)
bbp --profile paper run ...    # any command with config/profiles/paper.yaml merged over pipeline.yaml
```

The `paper` profile fixes the period (2008–2024), the crops and the factor
version (checked against `conversion_factors.yaml`). `bbp paper` reads the tables
of the full run in `data/processed` and keeps the profile's years and crops; every
table it uses is per year (or over the reference years for H2), so this gives the
same numbers as a run restricted to the profile. Outputs go to `data/paper/`
(git-ignored): `numbers.json` (every number quoted in the text, with the SHA-256 of
the tables it was read from), `tables/table<N>_*.csv|md` and
`figures/fig<NN>_*.pdf|png` and `captions.md`, made with matplotlib, GeoPandas and rasterio only.
Figures follow the NIPE/Unicamp cartographic style at Geocarto sizes (132 or 90 mm wide): laid out in
millimetres, maps at a fixed scale in SIRGAS 2000 / Brazil Polyconic with north arrow, scale bar and
credits, Liberation Sans (installed in the Docker image), one colour per crop across all figures;
exported as PDF, SVG, PNG and TIFF (600 dpi). `bbp.figstyle` and `bbp.cartography` hold the style.

## Repository layout

```
config/       pipeline.yaml · crops.yaml · conversion_factors.yaml · municipality_changes.yaml · sanitation.yaml · profiles/
src/bbp/      ingest/ (sources) · harmonise · area · reconcile · inventory · analyse · publish · stac · paper · figures · checks · cli
tests/        synthetic-data unit tests (run in CI; no source data needed)
docs/         methods · data sources · decisions log · deployment
docker/       initdb scripts for the local PostGIS · roles.sql for production
Dockerfile · compose.yaml · .env.example
data/         generated, git-ignored
```

## Scope

In: crop *stocks* per year (area, production) and N1 for crop residues. Also
built here for the PILAR-2b platform, outside the paper: the municipal
sanitation series (SNIS → SINISA).
Out (other CP2b work): the N2–N4 availability cascade, logistics and hubs
(ESD paper); land-use transitions and iLUC matrices (ABIOVE project).

## Credits and licence

* **Code:** GPL-3.0 (see `LICENSE`). Cite via `CITATION.cff`.
* **Released data** (the folder `bbp run publish` writes):
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The manifest and the STAC catalogue state it.

The data licence covers the compilation and its derived values. The sources keep their own terms:

* **MapBiomas** © Projeto MapBiomas, CC BY 4.0. Cite the collection and the second-crop layer as indicated on
  mapbiomas.org.
* **IBGE** (PAM, PPM, municipal mesh) and **Ministério das Cidades** (SNIS, SINISA): cite the source.
* **Plants:** ANP (ethanol, biodiesel, biomethane), CIBiogás (BiogasMap), ANEEL (SIGA) and MAPA (SIF
  slaughterhouses). The last three came through the MapBiomas infrastructure layers. Most cut-off dates were not
  recorded.
* **CP2b:** conversion factors of the canonical parameter set.

Funding: FAPESP 2024/01112-1 (CP2b) and 2025/08745-2.
