"""Licence of the released data and credits of its sources, for the manifest and the STAC catalogue."""

from __future__ import annotations

from bbp.config import Config

# The code is GPL-3.0; this is the licence of the data that `publish` writes.
DATA_LICENSE = {
    "id": "CC-BY-NC-4.0",
    "name": "Creative Commons Attribution-NonCommercial 4.0 International",
    "url": "https://creativecommons.org/licenses/by-nc/4.0/",
    "source_terms": "The licence covers this compilation and its derived values. The original data keep the terms of "
                    "their providers: MapBiomas is CC BY 4.0, and the other sources are cited as their providers ask.",
}

CREDITS = {
    "MapBiomas": "Projeto MapBiomas — Collection 11 of the annual land use and land cover maps of Brazil and the "
                 "second-crop (beta) layer, accessed via mapbiomas.org.",
    "IBGE": "IBGE — Produção Agrícola Municipal (PAM), SIDRA tables 5457, 839, 1612, 1613; Pesquisa da Pecuária Municipal (PPM), tables 3939, 74, 94, 3940; Malha Municipal 2025.",
    "CP2b": "Conversion factors from the CP2b canonical parameter set (FAPESP 2024/01112-1).",
    "Ministério das Cidades": "SNIS — Sistema Nacional de Informações sobre Saneamento, série histórica "
                              "(Consolidado por Município), 2008–2022; SINISA — Sistema Nacional de "
                              "Informações em Saneamento Básico, waste and sewage modules, 2023–2024.",
}

# credit key: (provider, address, [(dataset, its key in `plants.sources`)], how it was obtained)
_VIA_MAPBIOMAS = "obtained through the MapBiomas infrastructure layers"
PLANT_SOURCES = {
    "ANP": ("ANP — Agência Nacional do Petróleo, Gás Natural e Biocombustíveis", "https://www.gov.br/anp",
            [("ethanol plants (Painel Dinâmico)", "anp_ethanol"), ("biodiesel plants (Painel Dinâmico)", "anp_biodiesel"),
             ("biomethane open data", "anp_biomethane")], None),
    "CIBiogás": ("CIBiogás", "https://cibiogas.org",
                 [("BiogasMap, biogas plants", "biogas")], _VIA_MAPBIOMAS),
    "ANEEL": ("ANEEL — Agência Nacional de Energia Elétrica", "https://www.gov.br/aneel",
              [("SIGA, biomass power plants", "biomass_power")], _VIA_MAPBIOMAS),
    "MAPA": ("MAPA — Ministério da Agricultura e Pecuária", "https://www.gov.br/agricultura",
             [("Serviço de Inspeção Federal (SIF), slaughterhouses", "slaughterhouses")], _VIA_MAPBIOMAS),
}


def uses_plants(table: str) -> bool:
    """True for the plants table and the tables made from it."""
    return table.startswith(("plants", "reach_")) or table in ("demo_typology", "demo_mandate_stock")


def plant_credits(cfg: Config) -> dict[str, str]:
    """One credit per plant source, with the cut-off date in `plants.sources`, or that none was recorded."""
    sources = cfg.section("plants").get("sources") or {}
    out = {}
    for key, (provider, _, datasets, via) in PLANT_SOURCES.items():
        parts = []
        for label, src in datasets:
            spec = sources.get(src)
            spec = spec if isinstance(spec, dict) else {}
            cutoff = spec.get("snapshot") or spec.get("cutoff")
            parts.append(f"{label}, " + (f"cut-off {cutoff}" if cutoff else "cut-off date not recorded"))
        out[key] = f"{provider}: {'; '.join(parts)}" + (f"; {via}." if via else ".")
    return out


def release_credits(cfg: Config, tables: list[str]) -> dict[str, str]:
    """Credits of a release that holds `tables`."""
    return {**CREDITS, **(plant_credits(cfg) if any(map(uses_plants, tables)) else {})}
