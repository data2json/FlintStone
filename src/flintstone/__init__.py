"""FlintStone: 5-LoRA Qwen3.5-4B Synthetic Pre-Training Data Forge."""

from flintstone.hub import (
    BASE_MODEL_ID,
    FLINTSTONE_ADAPTER_REPOS,
    ensure_adapters_downloaded,
    publish_dataset_to_hub,
    write_dataset_bundle,
)
from flintstone.steno import (
    StenoAudit,
    audit_steno_trace,
    calibrate_trace_entropy,
    has_container_phrase,
    platt_prob,
    select_dpp_subset,
    split_think_and_body,
)

__version__ = "0.1.0"

__all__ = [
    "BASE_MODEL_ID",
    "FLINTSTONE_ADAPTER_REPOS",
    "StenoAudit",
    "__version__",
    "audit_steno_trace",
    "calibrate_trace_entropy",
    "ensure_adapters_downloaded",
    "has_container_phrase",
    "platt_prob",
    "publish_dataset_to_hub",
    "select_dpp_subset",
    "split_think_and_body",
    "write_dataset_bundle",
]
