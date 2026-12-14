"""UI-agnostic service API for front-ends (desktop GUI, web, scripts).

Typical flow of a front-end:

* build forms from :func:`config_form_schema`, fill them from :func:`default_config`
  or :func:`suggest_config`, check them live with :func:`validate_config`;
* run with :func:`config_job` / :func:`auto_job` (thread, progress events, Stop);
* show finished work with :func:`list_campaigns`, :func:`load_hits`,
  :func:`depict_smiles` and :func:`pose_molblock`;
* prepare a target on its own with :func:`inspect_structure` and
  :func:`prepare_structure`.
"""

from opendenovo.service.recommendations import (
    Context,
    Option,
    Recommendation,
    WorkflowInfo,
    recommend,
    recommended_config,
    suggest_workflow,
    workflow_steps,
)
from opendenovo.service.results import (
    depict_smiles,
    list_campaigns,
    load_hits,
    load_score_history,
    pose_molblock,
)
from opendenovo.service.runner import (
    BackgroundJob,
    ConfigInvalid,
    SuggestResult,
    auto_job,
    config_job,
    run_config,
    suggest_config,
    suggest_job,
)
from opendenovo.service.runs import RunManager, RunRecord
from opendenovo.service.schema import (
    FIELD_META,
    FieldMeta,
    Problem,
    ValidationReport,
    config_form_schema,
    default_config,
    validate_config,
)
from opendenovo.service.summary import describe_config
from opendenovo.service.targets import inspect_structure, prepare_structure

__all__ = [
    "RunManager",
    "RunRecord",
    "Context",
    "Option",
    "Recommendation",
    "WorkflowInfo",
    "describe_config",
    "recommend",
    "recommended_config",
    "suggest_workflow",
    "workflow_steps",
    "FIELD_META",
    "BackgroundJob",
    "ConfigInvalid",
    "FieldMeta",
    "Problem",
    "SuggestResult",
    "ValidationReport",
    "auto_job",
    "config_form_schema",
    "config_job",
    "default_config",
    "depict_smiles",
    "inspect_structure",
    "list_campaigns",
    "load_hits",
    "load_score_history",
    "pose_molblock",
    "prepare_structure",
    "run_config",
    "suggest_config",
    "suggest_job",
    "validate_config",
]
