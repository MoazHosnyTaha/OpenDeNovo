"""De novo molecular generators and diversity filters."""

from opendenovo.config import PipelineConfig
from opendenovo.generators.base import BaseGenerator, DiversityFilter, GenerationRecord
from opendenovo.generators.genetic import BricsGeneticGenerator
from opendenovo.generators.reinvent4 import Reinvent4Generator


def build_generator(config: PipelineConfig) -> BaseGenerator:
    """Instantiate the configured generative engine."""
    if config.generator.engine == "genetic_brics":
        return BricsGeneticGenerator(config)
    if config.generator.engine == "reinvent4":
        return Reinvent4Generator(config)
    raise ValueError(f"Unsupported generator engine: {config.generator.engine}")


__all__ = [
    "BaseGenerator",
    "BricsGeneticGenerator",
    "DiversityFilter",
    "GenerationRecord",
    "Reinvent4Generator",
    "build_generator",
]
