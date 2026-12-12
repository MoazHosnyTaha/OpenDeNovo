"""Phase 4 benchmarking harness: multi-target comparison tables and figures."""

from opendenovo.benchmarking.figures import generate_benchmark_figures
from opendenovo.benchmarking.metrics import (
    BenchmarkRow,
    aggregate_by_target_mode,
    compute_novel_scaffolds,
    export_benchmark_csv,
    export_manuscript_latex_table,
    export_manuscript_markdown_table,
    extract_unidock_affinities,
    load_reference_scaffolds,
)
from opendenovo.benchmarking.runner import (
    BenchmarkRunner,
    BenchmarkSuiteConfig,
    BenchmarkTargetSpec,
    load_benchmark_suite,
)

__all__ = [
    "BenchmarkRow",
    "BenchmarkRunner",
    "BenchmarkSuiteConfig",
    "BenchmarkTargetSpec",
    "aggregate_by_target_mode",
    "compute_novel_scaffolds",
    "export_benchmark_csv",
    "export_manuscript_latex_table",
    "export_manuscript_markdown_table",
    "extract_unidock_affinities",
    "generate_benchmark_figures",
    "load_benchmark_suite",
    "load_reference_scaffolds",
]
