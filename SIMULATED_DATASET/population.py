from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from SIMULATED_DATASET.enums import (
    DistributionType,
    EvidenceLevel,
)

# ============================================================
# Generic Distribution
# ============================================================

@dataclass(frozen=True)
class Distribution:
    """
    Generic statistical distribution used throughout the simulator.
    """

    distribution_type: DistributionType

    parameters: Dict[str, Any]

    evidence: EvidenceLevel

    source: str

    description: str = ""

# ============================================================
# Demographic Distributions
# ============================================================

@dataclass
class DemographicDistributions:

    age: Distribution

    sex: Distribution

    race: Distribution

    height_cm: Distribution

    weight_kg: Distribution

# ============================================================
# Disease Distributions
# ============================================================

@dataclass
class DiseaseDistributions:

    ecog: Distribution

    prior_therapy_lines: Distribution

    prior_anthracycline: Distribution

    liver_metastases: Distribution

    lung_metastases: Distribution

    bone_metastases: Distribution

    brain_metastases: Distribution

# ============================================================
# Baseline Laboratory Distributions
# (Observed baseline values before treatment)
# ============================================================

@dataclass
class LaboratoryDistributions:

    platelets: Distribution

    anc: Distribution

    hemoglobin: Distribution

    alt: Distribution

    ast: Distribution

    alp: Distribution

    bilirubin: Distribution

    albumin: Distribution

    lvef: Distribution





# ============================================================
# Population Definition
# ============================================================

@dataclass
class PopulationDefinition:

    name: str

    description: str

    study_name: str

    sample_size: Optional[int]

    demographics: DemographicDistributions

    disease: DiseaseDistributions

    laboratories: LaboratoryDistributions



# ============================================================
# Registry
# ============================================================

POPULATION_REGISTRY: Dict[str, PopulationDefinition] = {}

def register_population(population: PopulationDefinition):

    POPULATION_REGISTRY[population.name] = population

def get_population(name: str) -> PopulationDefinition:

    if name not in POPULATION_REGISTRY:
        raise KeyError(f"Unknown population '{name}'")

    return POPULATION_REGISTRY[name]

EMILIA_POPULATION = PopulationDefinition(

    name="EMILIA",

    description=(
        "Virtual HER2-positive metastatic breast cancer population "
        "calibrated from the EMILIA Phase III trial."
    ),

    study_name="EMILIA",

    sample_size=1000,

    demographics=DemographicDistributions(

        age=Distribution(

            distribution_type=DistributionType.TRUNCATED_NORMAL,

            parameters={
                "mean": 53.0,
                "sd": 11.0,
                "minimum": 26.0,
                "maximum": 84.0,
            },

            evidence=EvidenceLevel.CLINICAL_TRIAL,

            source="EMILIA Trial",

            description="Baseline age",

        ),

        sex=Distribution(

            distribution_type=DistributionType.CATEGORICAL,

            parameters={
                "female": 0.997,
                "male": 0.003,
            },

            evidence=EvidenceLevel.CLINICAL_TRIAL,

            source="EMILIA Trial",

            description="Sex distribution",

        ),

        race=Distribution(

            distribution_type=DistributionType.CATEGORICAL,

            parameters={
                "white": 0.74,
                "black": 0.05,
                "asian": 0.17,
                "other": 0.04,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="EMILIA publication",

            description="Race distribution",

        ),

        height_cm=Distribution(

            distribution_type=DistributionType.TRUNCATED_NORMAL,

            parameters={
                "mean": 163.0,
                "sd": 7.5,
                "minimum": 145.0,
                "maximum": 190.0,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Population literature",

            description="Height",

        ),

        weight_kg=Distribution(

            distribution_type=DistributionType.TRUNCATED_NORMAL,

            parameters={
                "mean": 68.0,
                "sd": 14.0,
                "minimum": 38.0,
                "maximum": 130.0,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Population literature",

            description="Body weight",

        ),

    ),

    disease=DiseaseDistributions(        ecog=Distribution(

            distribution_type=DistributionType.CATEGORICAL,

            parameters={
                "0": 0.61,
                "1": 0.36,
                "2": 0.03,
            },

            evidence=EvidenceLevel.CLINICAL_TRIAL,

            source="EMILIA Trial",

            description="Baseline ECOG performance status",

        ),

        prior_therapy_lines=Distribution(

            distribution_type=DistributionType.CATEGORICAL,

            parameters={
                "values": [1, 2, 3],
                "weights": [0.65, 0.28, 0.07],
            },

            evidence=EvidenceLevel.CLINICAL_TRIAL,

            source="EMILIA Trial",

            description="Number of prior therapy lines",

        ),

        prior_anthracycline=Distribution(

            distribution_type=DistributionType.BERNOULLI,

            parameters={
                "probability": 0.62,
            },

            evidence=EvidenceLevel.CLINICAL_TRIAL,

            source="EMILIA Trial",

            description="Previous anthracycline exposure",

        ),

        liver_metastases=Distribution(

            distribution_type=DistributionType.BERNOULLI,

            parameters={
                "probability": 0.31,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Published metastatic breast cancer cohorts",

            description="Baseline liver metastases",

        ),

        lung_metastases=Distribution(

            distribution_type=DistributionType.BERNOULLI,

            parameters={
                "probability": 0.28,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Published metastatic breast cancer cohorts",

            description="Baseline lung metastases",

        ),

        bone_metastases=Distribution(

            distribution_type=DistributionType.BERNOULLI,

            parameters={
                "probability": 0.46,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Published metastatic breast cancer cohorts",

            description="Baseline bone metastases",

        ),

        brain_metastases=Distribution(

            distribution_type=DistributionType.BERNOULLI,

            parameters={
                "probability": 0.08,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Published metastatic breast cancer cohorts",

            description="Baseline brain metastases",

        ),

    ),

    laboratories=LaboratoryDistributions(        platelets=Distribution(

            distribution_type=DistributionType.TRUNCATED_NORMAL,

            parameters={
                "mean": 255.0,
                "sd": 55.0,
                "minimum": 75.0,
                "maximum": 500.0,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Baseline oncology laboratory reference",

            description="Platelet count (×10⁹/L)",

        ),

        anc=Distribution(

            distribution_type=DistributionType.TRUNCATED_NORMAL,

            parameters={
                "mean": 4.2,
                "sd": 1.1,
                "minimum": 0.5,
                "maximum": 9.0,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Baseline oncology laboratory reference",

            description="Absolute neutrophil count",

        ),

        hemoglobin=Distribution(

            distribution_type=DistributionType.TRUNCATED_NORMAL,

            parameters={
                "mean": 12.7,
                "sd": 1.3,
                "minimum": 8.0,
                "maximum": 17.0,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Baseline oncology laboratory reference",

            description="Hemoglobin",

        ),

        alt=Distribution(

            distribution_type=DistributionType.TRUNCATED_NORMAL,

            parameters={
                "mean": 24.0,
                "sd": 8.0,
                "minimum": 5.0,
                "maximum": 120.0,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Baseline chemistry",

            description="ALT",

        ),

        ast=Distribution(

            distribution_type=DistributionType.TRUNCATED_NORMAL,

            parameters={
                "mean": 23.0,
                "sd": 7.0,
                "minimum": 5.0,
                "maximum": 120.0,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Baseline chemistry",

            description="AST",

        ),

        alp=Distribution(

            distribution_type=DistributionType.TRUNCATED_NORMAL,

            parameters={
                "mean": 88.0,
                "sd": 24.0,
                "minimum": 30.0,
                "maximum": 300.0,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Baseline chemistry",

            description="Alkaline phosphatase",

        ),

        bilirubin=Distribution(

            distribution_type=DistributionType.TRUNCATED_NORMAL,

            parameters={
                "mean": 0.70,
                "sd": 0.20,
                "minimum": 0.1,
                "maximum": 2.5,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Baseline chemistry",

            description="Total bilirubin",

        ),

        albumin=Distribution(

            distribution_type=DistributionType.TRUNCATED_NORMAL,

            parameters={
                "mean": 4.10,
                "sd": 0.40,
                "minimum": 2.5,
                "maximum": 5.5,
            },

            evidence=EvidenceLevel.LITERATURE,

            source="Baseline chemistry",

            description="Albumin",

        ),

        lvef=Distribution(

            distribution_type=DistributionType.TRUNCATED_NORMAL,

            parameters={
                "mean": 63.0,
                "sd": 5.0,
                "minimum": 45.0,
                "maximum": 80.0,
            },

            evidence=EvidenceLevel.CLINICAL_TRIAL,

            source="EMILIA Trial",

            description="Left ventricular ejection fraction",

        ),

    ),


    )

register_population(
    EMILIA_POPULATION
)
