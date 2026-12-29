"""Workbench orchestration services: persistent queue, SSE event bus, and workspace manager."""

from .events import EventBus, WorkbenchEvent
from .workbench import (
    JobSubmissionOptions,
    LLMClientFactory,
    PartialWritebackResult,
    WorkbenchService,
    default_llm_client_factory,
    detect_track_for_filename,
)
from .workspace import JobArtifactManifest, WorkbenchWorkspace

__all__ = [
    "EventBus",
    "JobArtifactManifest",
    "JobSubmissionOptions",
    "LLMClientFactory",
    "PartialWritebackResult",
    "WorkbenchEvent",
    "WorkbenchService",
    "WorkbenchWorkspace",
    "default_llm_client_factory",
    "detect_track_for_filename",
]
