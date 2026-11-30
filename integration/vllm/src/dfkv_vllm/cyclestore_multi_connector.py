# SPDX-License-Identifier: Apache-2.0
"""Optional parent-boundary capability propagation for CycleStore shadow.

This wrapper changes no upstream vLLM method signatures. It preserves the
existing child configuration ``kv_connector="DfkvStoreConnector"`` and merely
provides an explicit opt-in outer type for deployments that need shadow support
in both legacy and companion environments.
"""

from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector


def apply_prefill_hook_support(parent: MultiConnector) -> None:
    """Apply the actual outer MultiConnector's hook availability to dfkv only."""
    unavailable = not callable(getattr(parent, "on_prefill_executed", None))
    for child in parent._connectors:
        scheduler = getattr(child, "connector_scheduler", None)
        if scheduler is not None and hasattr(scheduler, "_prefill_hook_unavailable"):
            scheduler._prefill_hook_unavailable = unavailable


class DfkvMultiConnector(MultiConnector):
    """Opt-in outer wrapper with an actual parent/child capability boundary."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        apply_prefill_hook_support(self)


try:
    KVConnectorFactory.register_connector(
        "DfkvMultiConnector", __name__, DfkvMultiConnector.__name__)
except ValueError:
    # Same module may be reloaded by vLLM's factory discovery. A different class
    # registered for this unique name would indicate an integration error.
    if KVConnectorFactory.get_connector_class_by_name("DfkvMultiConnector") is not DfkvMultiConnector:
        raise
