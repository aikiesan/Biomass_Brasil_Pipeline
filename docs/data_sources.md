# Data sources

Record the access date and version of every input here when you add or
refresh it. The release `manifest.json` stores the SHA-256 of each file, so
a later run can prove it used the same bytes.

| Source | File(s) | Version / period | Access | Notes |
|---|---|---|---|---|
| IBGE Malha Municipal | `BR_Municipios_2025.shp` | 2025 | — | 5,573 features (5,571 municipalities + 2 lagoons) |
| MapBiomas Brasil statistics | `MAPBIOMAS_BRAZIL-COL.11-BIOME_STATE_MUNICIPALITY.xlsx`, sheet `COVERAGE_11` | Collection 11, 1985–2025, published Aug 2026 | — | keyed by geocode; one row per municipality × biome × class |
| MapBiomas legend | `legend_code_mapbiomas_brazil_collection_11.csv` | Collection 11 | — | class 13 (Herbaceous-Shrub Mosaic) appears in the statistics but not in this CSV; labels are taken from the sheet itself |
| MapBiomas second crop (beta) | `{year}_agriculture_agricultural_use_second_crop_*.tif` | 2008–2024, 30 m, EPSG:4326, 131 072 × 131 072 px | — | pixel 1 = corn, 62 = cotton, 41 = other / cover crops |
| MapBiomas second-crop national series | `Série temporal de Agricultura • Uso agrícola - Segunda safra por classe • 2000 - 2024.csv` | platform export, 2000–2024, in `07_MapBiomas/Segunda_Safra_Serie_Nacional` | — | invariant check only; the raster totals match it to 1e-8 for the three classes, 2008–2024 |
| IBGE PAM | `SIDRA_API_2026-12-26_PAM_2008_2025/tabela5457_*_api.csv` (2008–2025) | SIDRA table 5457 | 2026-12-26 (API) | variables: planted, harvested, production; products kept: rice, coffee, sugarcane, orange, corn, soybean, wheat |
| IBGE PAM corn by season | `SIDRA_API_2026-12-26_PAM_2008_2025/tabela839_*_api.csv` (2008–2025) | SIDRA table 839 | 2026-12-26 (API) | SP 2009–2010 not available by season (IBGE note 3) |
| IBGE PAM temporary crops | `SIDRA_API_2026-12-26_PAM_2008_2025/tabela1612_*_api.csv` (2008–2025) | SIDRA table 1612 | 2026-12-26 (API) | products kept: sugarcane, soybean, corn, rice, herbaceous cotton |
| IBGE PAM permanent crops | `SIDRA_API_2026-12-26_PAM_2008_2025/tabela1613_*_api.csv` (2008–2025) | SIDRA table 1613 | 2026-12-26 (API) | products kept: coffee (total, arábica, canephora), orange |
| IBGE PPM herds | `TABELA_3939_PPM_2008A2024.xlsx`, `SIDRA_2025/tabela3939_PPM_2025.xlsx` | SIDRA table 3939 | 2025 file: 2026-10-13 | head on 31 Dec; sow data from 2013 |
| IBGE PPM animal products | `TABELA_74_2008A2024.xlsx`, `SIDRA_2025/tabela74_PPM_2025.xlsx` | SIDRA table 74 | 2025 file: 2026-10-13 | units in the product name; "Total" not ingested |
| IBGE PPM milked cows | `TABELA_94_VACAS_ORDENHADAS_PPM_2008_A2024.xlsx`, `SIDRA_2025/tabela94_PPM_2025.xlsx` | SIDRA table 94 | 2025 file: 2026-10-13 | no product dimension |
| IBGE PPM aquaculture | `TABELA_3940_2008A2024.xlsx` (2013–2024), `SIDRA_2025/tabela3940_PPM_2025.xlsx` | SIDRA table 3940 | 2025 file: 2026-10-13 | fish aggregate empty: sum the species |
| SNIS série histórica | `03_SNIS_Series/{year}_SNIS_ConsolidadoMunicipio-20260716124911.csv` | 2008–2022, "Consolidado por Município" | 2026-07-16 | UTF-16-LE, `;`, Brazilian numbers; 6-digit municipality key; last row = "TOTAL da AMOSTRA" (used as a check) |
| SINISA waste (resíduos sólidos) | `12_SINISA/{2023,2024}/residuos/SINISA_RESIDUOS_Informacoes_Formulario_Manejo_{year}.xlsx`, sheet `Manejo_Resíduos_Sólidos_Urbanos` | reference years 2023 (generated 18/03/2025) and 2024 | 2026-10-15 (re-download) | code row 13; non-respondents carry `null`; respondents 4,778 (2023) and 4,854 (2024) |
| SINISA sewage (esgotamento sanitário) | `12_SINISA/{year}/esgoto/base_municipal/…Gestão Técnica de Esgoto…_Base Municipal_{year}.xlsx` + `consolidado_uf_mr_br/` | reference years 2023 (V2) and 2024 | 2026-10-15 (re-download) | 1,000 m³/yr; the UF/MR/BR workbook checks the municipal sums |
| SINISA glossaries | `12_SINISA/glossario/Glossario_{Indicadores,Informacoes}_SINISA_2024.pdf` | 2024 (waste) | 2026-10-15 | evidence for the SNIS↔SINISA pairs in `config/sanitation.yaml` |
| ANP ethanol plants | `14_Processing_Plants/anp/Plantas de etanol.csv` | Painel Dinâmico export | cut-off not recorded | 448 rows: 416 cane (incl. 17 flex), 49 corn (incl. 17 flex); crushing class, corn capacity |
| ANP biodiesel plants | `14_Processing_Plants/anp/Plantas de biodiesel.csv` | Painel Dinâmico export | cut-off not recorded | 77 plants, capacity m³/day; status Operação / Ampliação / Construção |
| ANP biomethane open data | `biometano-dados-abertos/Biometano_DadosAbertos_CSV_{Capacidade,Producao}.csv` | to 08/2026 | 2026-10-02 (file date) | capacity per plant and month (22 plants ever, 21 in 08/2026); production per state and month, mixed decimal notation (see methods §7). The April 2026 extract (`05c_anp_biometano_plants_latest.csv`) is kept as a record only |
| CIBiogás biogas plants | MapBiomas `structure_biogas_plant/usina_biogas.shp` | BiogasMap via MapBiomas infrastructure | cut-off not recorded | 543 points; scale class, main use |
| ANEEL biomass power plants | MapBiomas `structure_biomass_thermal_power_plant/…UTE_Biomassa.shp` | SIGA via MapBiomas | cut-off not recorded | 627 points; fuel, power (kW) |
| MAPA SIF slaughterhouses | `14_Processing_Plants/mapbiomas_infra/structure_slaughterhouse/frigorificos.shp` | via MapBiomas | cut-off not recorded | 207 points; no capacity |
| CONAB sugar/ethanol units | `14_Processing_Plants/conab/UNIDADE_PRODUCAO_ETANOL_ACUCAR_BR_ATIVAS_2025.zip` | active units 2025 | — | 324 units; cross-check of the ANP mills only |
| MapBiomas / EPE ethanol plants | MapBiomas `structure_ethanol_plant/usina_etanol.shp` | EPE webmap 2018 (most points) | — | 397 points (365 operating); cross-check only |
| CP2b conversion factors | `conversion_factors.yaml` (copy of canonical v1.0 + Método CP2b v5.1) | — | — | `bbp check-factors` compares with the canonical YAML |

## Re-exporting SIDRA tables

The parser reads SIDRA exports as produced by the SIDRA web interface (CSV or
XLSX, all variables in one file, municipalities in rows, *year × product* in
columns). It is robust to the trailing-cell trimming of the merged year row.
For a new year (e.g. PAM/PPM 2026), export each table for the new year **and
the year before it** (IBGE revises the previous, preliminary year at every
release), save the files under `04_IBGE_Tabelas/SIDRA_<year>/`, append them
to that table's `files` in the `sidra:` section, and rerun
`bbp run --from ingest`. Where two files cover the same municipality × year ×
product × variable, the file listed later wins, so list the newest export
last. Level: Município; municipalities in rows, *year × product* in columns;
CSV or XLSX. The parser also reads tables with no product dimension (e.g. 94).

`bbp sidra-export --years 2024 2025 --out <folder>` does the same from the IBGE
API: one CSV per table in the web-export layout, with a `.json` beside it that
records the requests and the date. Append the files to `files` as above.

## Known source issues found by the checks

* Table 839 total vs table 5457 corn: 1,206 of 97,613 municipality-years (2008–2025) differ
  by more than 1 ha (IBGE revisions between tables) — reported, not corrected.
* 107 municipalities (outside the listed new ones) have at least one year where every PAM 5457 cell is `...`
  (no statistics published); listed in `processed/pam_gaps.parquet`.
* Fernando de Noronha (2605459) is not in the MapBiomas municipal statistics.
* PPM 3939: 4 municipality-years where a subset exceeds its total: sows above
  all swine in Itaquara-BA 2021; hens above all poultry in Primavera-PE 2020,
  Japeri-RJ 2017 and Andradina-SP 2023 — reported, not corrected.
* PPM 3940: the fish aggregate ("Peixes", "Peixes (Quilogramas)") is empty
  until 2024 and filled for 2025; sum the species.
* PAM 2025: Divinópolis de Goiás (5208301) has no statistics ("...") for 2025.
* IBGE also corrects years it has already revised. All PAM years were read again on 2026-12-26
  (`04_IBGE_Tabelas/SIDRA_API_2026-12-26_PAM_2008_2025`); the only
  area or production that differs from the earlier exports is soybean 2021 in Tangará da Serra-MT (5107958):
  205,111 → 110,000 ha and 713,811 → 382,800 t. `differences_from_earlier_exports.csv` in that folder has every
  cell; the others are production values in R$ (not used) and municipalities with no statistics.
* IBGE revised 2024 in 2026. 2024 and 2025 of the PPM tables come from the API export of
  2026-12-26 (`04_IBGE_Tabelas/SIDRA_API_2026-12-26`, listed last, so it wins). National declared
  area of the earlier 2024 values against the revised ones: citrus −0.42 %, coffee +0.15 %,
  second-season corn +0.21 %, sugarcane +0.31 %, soybean and cotton 0.
* SNIS: CO119 ≠ CO111 + CO115 in 15 municipality-years (2008: 3, 2009: 6, 2010: 3,
  2014: 1, 2021: 2), e.g. Presidente Prudente-SP 2009 (CO111 1,416 vs CO119 72,468) —
  reported, kept as published.
* SINISA 2024: GTR1028 ≠ GTR1025 + GTR1027 in 2 municipalities — reported, kept as published.
* SNIS 2022 has no POP_URB; `population_urban` stops at 2021 on the SNIS side.
* The 2024 SINISA sewage base covers fewer municipalities (3,903) than 2023 (4,249).
* Not used: SINISA disposal-unit fields GTR3235/GTR3236 (biomethane, electricity: 25–31 rows,
  implausible magnitudes) and GTR3223 (2023 sum inflated by double counting across units).
