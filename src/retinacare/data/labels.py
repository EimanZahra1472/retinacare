"""Full names for the RFMiD label abbreviations.

The label ORDER and abbreviations are always read from the dataset's
info.yaml (task "disease labels"), never from this file. This file only maps
an abbreviation to its full name, because the dataset files do not contain
full names.

Source: Pachade S. et al. (2021). Retinal Fundus Multi-Disease Image Dataset
(RFMiD): A Dataset for Multi-Disease Detection Research. Data 6(2):14.
https://doi.org/10.3390/data6020014 , section 3.2 (condition definitions),
read 2026-12-19. Spelling kept as in the paper, except capitalisation.
"""
from __future__ import annotations

RFMID_CITATION = ("Pachade et al. (2021), Retinal Fundus Multi-Disease Image Dataset (RFMiD), "
                  "Data 6(2):14, https://doi.org/10.3390/data6020014, section 3.2")

FULL_NAMES: dict[str, str] = {
    "DR": "Diabetic retinopathy",
    "ARMD": "Age-related macular degeneration",
    "MH": "Media haze",
    "DN": "Drusens",
    "MYA": "Myopia",
    "BRVO": "Branch retinal vein occlusion",
    "TSLN": "Tessellation",
    "ERM": "Epiretinal membrane",
    "LS": "Laser scars",
    "MS": "Macular scar",
    "CSR": "Central serous retinopathy",
    "ODC": "Optic disc cupping",
    "CRVO": "Central retinal vein occlusion",
    "TV": "Tortuous vessels",
    "AH": "Asteroid hyalosis",
    "ODP": "Optic disc pallor",
    "ODE": "Optic disc edema",
    "ST": "Optociliary shunt",
    "AION": "Anterior ischemic optic neuropathy",
    "PT": "Parafoveal telangiectasia",
    "RT": "Retinal traction",
    "RS": "Retinitis",
    "CRS": "Chorioretinitis",
    "EDN": "Exudation",
    "RPEC": "Retinal pigment epithelium changes",
    "MHL": "Macular hole",
    "RP": "Retinitis pigmentosa",
    "CWS": "Cotton-wool spots",
    "CB": "Coloboma",
    "ODPM": "Optic disc pit maculopathy",
    "PRH": "Preretinal hemorrhage",
    "MNF": "Myelinated nerve fibers",
    "HR": "Hemorrhagic retinopathy",
    "CRAO": "Central retinal artery occlusion",
    "TD": "Tilted disc",
    "CME": "Cystoid macular edema",
    "PTCR": "Post-traumatic choroidal rupture",
    "CF": "Choroidal folds",
    "VH": "Vitreous hemorrhage",
    "MCA": "Macroaneurysm",
    "VS": "Vasculitis",
    "BRAO": "Branch retinal artery occlusion",
    "PLQ": "Plaque",
    "HPED": "Hemorrhagic pigment epithelial detachment",
    "CL": "Collateral",
}


def full_name(code: str) -> str:
    """Full name, or an explicit 'unverified' marker if the paper lacks it."""
    return FULL_NAMES.get(code, f"{code} (full name unverified)")
