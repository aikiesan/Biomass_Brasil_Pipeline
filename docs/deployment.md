# Deployment: from the pipeline to PILAR-2b

```
 your computer (Docker Desktop or a venv)          database                     web VM (Debian, nginx + PM2)
 ┌───────────────────────────────────────┐   ┌──────────────────────────┐   ┌──────────────────────────────┐
 │ raw data (1.2 GB rasters, xlsx, csv)  │   │ schema bbp               │   │ PILAR-2b backend (FastAPI)   │
 │ bbp run · bbp second-crop · publish   │──▶│  release (versions)      │◀──│  reads bbp.v_* views         │
 │ bbp load --target prod --yes          │   │  crop_area, n1_…, …      │   │ PILAR-2b frontend (Next.js)  │
 │ local PostGIS (compose, :5433)        │   │  v_* = current release   │   │                              │
 └───────────────────────────────────────┘   └──────────────────────────┘   └──────────────────────────────┘
          heavy compute, once per update         Supabase today; or           serves only — never touches
                                                 PostgreSQL on the VM         the raw data
```

The pipeline never runs on the web VM. It computes on your machine and
*loads* finished tables; the platform only reads them.

## 1. Local stack (Docker Desktop)

```bash
copy .env.example .env                 # Windows (cp on Git Bash); edit if needed
docker compose build                   # once, and after changing pyproject.toml
docker compose up -d db                # PostGIS 15 on localhost:5433, data in a named volume
docker compose run --rm bbp info       # inputs found?
docker compose run --rm bbp run        # full pipeline inside the container
docker compose run --rm bbp load --with-geometry --simplify 0.0005
docker compose run --rm bbp db-status
docker compose run --rm --entrypoint pytest bbp   # tests inside the image
```

* Raw data: the parent folder of the repository, mounted read-only at
  `/data/raw` (change with `BBP_RAW_HOST` in `.env`).
* Outputs go to `./data` on the host, exactly as when running without Docker.
* `src/` and `config/` are mounted, so code/YAML edits apply without rebuilding.
* Open the local database in QGIS or DBeaver: host `localhost`, port `5433`,
  database `cp2b_maps`, user `bbp`, password from `.env`. With
  `--with-geometry`, `bbp.municipality_geom` joins to every table on `geocode`.

Without Docker the same commands work from the venv (`bbp load` then reads
`BBP_DATABASE_URL` from `.env`, which points to the compose database on 5433).

## 2. What `bbp load` writes

| Object | Content |
|---|---|
| `bbp.release` | one row per load: version, label, git commit, years, row counts, publish manifest (input SHA-256, checks), `is_current` |
| `bbp.<table>` | `municipality_attributes`, `crop_area`, `agreement_by_scale`, `unit_ratios` (all scales, `scale` column), `predictors`, `n1_municipal`, `source_vs_factor_effect`, `rank_shift`, plus the Biomass Monitor tables: `biomass_by_unit`, `map_breaks`, `source_coverage`, `checks`, `plants` (strict 9-column whitelist; MAPA SIF `slaughterhouse` and `dairy` rows kept anonymised with `name = NULL`), `plants_biomethane_snapshots`, `reach_units` (`year`, `spatial_unit`, `rule='pixel_sum'`), `reach_scale` (`radius_km=NULL` + `radius_all=true` where infinite) — each with `release_id` |
| `bbp.v_<table>` | the same tables filtered to the current release — **what PILAR-2b reads by default** |
| `bbp.v_<table>_all` | all retained releases (`SELECT t.* FROM bbp.<table> t`, with `release_id`) — used by the release switcher. Both `v_<table>` and `v_<table>_all` are explicitly granted `SELECT` to `pilar_reader` whenever that role exists. |
| `bbp.municipality_geom` | optional (`--with-geometry`), for local use; production already has municipalities |
| `bbp.sidra` / `bbp.v_sidra` | the IBGE SIDRA tables in `database.sidra_tables` (PAM 1612, 1613; PPM 3939, 74, 94, 3940), long: `sidra_table, survey, geocode, year, product, variable, unit, value, flag, preliminary, source_file`. Every cell is kept: `flag` tells a measured zero (`zero`) from a missing value (`not_available`, `suppressed`). Production value is excluded. About 5.7 M rows, 1 GB |

* One load is one transaction: readers see the old release until the new one is complete.
* Releases are never overwritten. `--keep N` deletes all but the newest N (cascade).
* `bbp activate <release_id>` makes an earlier release the current one again (section 3b).
* Default is compact: rows where a municipality has neither observed nor declared
  area/production for a crop are skipped, except the `crop_area` rows IBGE marks
  `not_available` (`...`), which load with their flag and NULL declared values
  (a mapped area of 0 stays 0), `biomass_by_unit` drops rows whose
  `value_ref` is 0 or NULL (a missing row means "zero or not reported"), and the
  AMC copy of the unit ratios is omitted (≈ 225 MB per release instead of
  ≈ 600 MB). `--full` loads everything.
* `biomass_by_unit` aggregates each source (`mapbiomas`, `pam`) independently
  from municipal `crop_area` so `sum(unit) == sum(municipal)` holds at `rgint`,
  `uf` and `nation`. Its `rgint` and `uf` area sums can therefore differ from
  `bbp.v_unit_ratios`, which keeps matched `(a_obs_ha, a_dec_ha)` pairs only and
  excludes declared-only crops (`corn_1st`) and municipal `mesh_mismatch` rows.
  `unit_ratios` is left untouched.
* `bbp.checks` has one row per invariant check, by stage. The stages that only draw or format
  (`paper`, `figures`, `explore`, `landcover`) are never counted or loaded. `sanitation` feeds the platform and not the paper: it is
  loaded under its own stage name and counted apart. The manifest gives the totals in `check_totals`
  (`paper`, `sanitation`, `all`); `numbers.json` and the workflow figure use the same count.
* Columns are added automatically when a new version adds them; none are dropped.

## 2b. Feeding the local PILAR-2b stack

The PILAR-2b development stack (NewLook `docker compose`, database container
`cp2b-db-dev`) reads PAM and PPM from `bbp.v_sidra` (PILAR-2b
`backend/ingest/bbp.py`). To load a release into it:

```bash
# once: in .env (git-ignored), with the user/password of NewLook's docker-compose.yml
#   BBP_PILAR2B_DATABASE_URL=postgresql://<user>:<password>@cp2b-db-dev:5432/cp2b_maps
# the NewLook db must be running (it creates the newlook_default network)
docker compose --profile pilar2b run --rm bbp-pilar2b load --target pilar2b --label "<what changed>" --keep 2
```

`bbp-pilar2b` is the same image attached to the `newlook_default` network. The
target counts as local (no `--yes`), and the load writes only schema `bbp`.
Then promote in PILAR-2b (`promote_ibge_ppm.py` / `promote_pam.py --source bbp`;
see PILAR-2b `backend/ingest/README.md`).

## 3. Production database

### Option A — Supabase (current PILAR-2b database)

1. In the Supabase SQL editor, run `docker/sql/roles.sql` (edit the passwords).
   If the backend uses an existing role, grant that role instead (see the end of the file).
2. In `.env`: `BBP_PROD_DATABASE_URL=postgresql://bbp_loader:<pw>@<project>.pooler.supabase.com:5432/postgres?sslmode=require`
3. `bbp load --target prod --yes --keep 2 --label "Col11 + PAM 2024"`
4. Size: the free plan caps the database at 500 MB — use `--keep 1` there.
5. Only if the frontend queries Supabase's REST API directly: add `bbp` to
   *Settings → API → Exposed schemas*. The FastAPI backend does not need this.

### Option B — PostgreSQL + PostGIS on the Unicamp VM (no Supabase)

On the VM (Debian 12), once:

```bash
sudo apt install postgresql-15 postgresql-15-postgis-3
sudo -u postgres createdb cp2b_maps
sudo -u postgres psql -d cp2b_maps -c "CREATE EXTENSION postgis"
sudo -u postgres psql -d cp2b_maps -f docker/sql/roles.sql
```

PostgreSQL stays bound to `localhost` on the VM (no port opened). From your
computer, open a tunnel through the SSH port you already use, then load:

```bash
ssh -N -p <ssh-port> -L 5434:localhost:5432 <user>@<vm-host>    # leave it open
# .env:  BBP_PROD_DATABASE_URL=postgresql://bbp_loader:<pw>@localhost:5434/cp2b_maps
bbp load --target prod --yes --keep 3
```

Port 5434 is deliberate: anything that is not the compose database (5433)
requires `--yes`, so a tunnel to production can never be written by accident.

Any database that is not local also needs a clean release: `bbp load` refuses when
`data/release/manifest.json` is missing, when it or the working tree is `-dirty`, or when the
manifest's commit is not the one checked out. Publish and load from the same clean commit.
Run this load from the host: the Docker image has no git, so it cannot check the tree and
is refused. `--dry-run` reports the same problems without loading.

Back up with `pg_dump -n bbp` (or the whole database) from a cron job on the VM.

## 3b. Going back to an earlier release

```bash
bbp db-status --target prod                 # the releases in the database and which one is current
bbp activate 6 --target prod --yes          # make release 6 current; --yes for any database that is not local
```

* It is one transaction that only changes `is_current`. The `bbp.v_*` views follow it, so PILAR-2b shows
  the restored release without a new deploy. No row is written or deleted, and the newer release can be
  activated again in the same way.
* An unknown `release_id` is refused and nothing changes.
* **Only a release still in the database can be restored.** `bbp load --keep N` deletes all but the newest N,
  so keep at least 2 (`--keep 1` leaves nothing to go back to). `--keep` counts by age, not by which one is
  current. After going back, a new load becomes the current release again.
* **The outlines are not versioned.** `activate` restores the data tables; `bbp.municipality_geom` keeps the
  outlines of the last load made with `--with-geometry`.

## 4. Reading from PILAR-2b

```sql
-- observed vs declared soybean area, current release, one year
SELECT geocode, a_obs_ha, a_dec_ha
FROM bbp.v_crop_area WHERE crop = 'soybean' AND year = 2024;

-- municipal log-ratio map layer joined to the platform's municipality table
SELECT m.*, u.log_ratio
FROM public.municipalities m
JOIN bbp.v_unit_ratios u ON u.scale = 'municipality' AND u.unit = m.ibge_code::text
WHERE u.crop = 'soybean' AND u.year = 2024;

-- which release is live, and from which commit
SELECT release_id, label, git_commit, loaded_at FROM bbp.release WHERE is_current;
```

(`public.municipalities.ibge_code` is illustrative — use the platform's actual
table and key.)
