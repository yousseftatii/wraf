"""WRAF — an agentic scientific research assistant for wireless foundation models."""

from .branch_manager import BranchManager
from .coding_agent import CodingResult, apply_hypothesis, execute_change
from .orchestrator_agent import orchestrate_autopilot_step, orchestrate_chat
from .experiment_runner import ExperimentRunner, RunResult
from .hypothesis_engine import (
    Hypothesis,
    HypothesisEngine,
    ProposedChange,
    classify_change_kind,
)
from .llm_backend import LLMBackend, LLMBackendError, OllamaBackend
from .memory import ExperimentMemory, ExperimentRecord
from .orchestrator import Orchestrator, WRAFConfig
from .repo_analyst import ConventionsProfile, RepoAnalyst, RepoProfile
from .report_writer import ReportWriter
from .web_search import DuckDuckGoSearch, SearchResult, SerpAPISearch, WebSearchTool
from .web_ui import UIState, create_app, serve_in_thread

__all__ = [
    "BranchManager",
    "CodingResult",
    "apply_hypothesis",
    "execute_change",
    "orchestrate_chat",
    "orchestrate_autopilot_step",
    "ExperimentRunner",
    "RunResult",
    "Hypothesis",
    "HypothesisEngine",
    "ProposedChange",
    "classify_change_kind",
    "LLMBackend",
    "LLMBackendError",
    "OllamaBackend",
    "ExperimentMemory",
    "ExperimentRecord",
    "Orchestrator",
    "WRAFConfig",
    "ConventionsProfile",
    "RepoAnalyst",
    "RepoProfile",
    "ReportWriter",
    "DuckDuckGoSearch",
    "SearchResult",
    "SerpAPISearch",
    "WebSearchTool",
    "UIState",
    "create_app",
    "serve_in_thread",
]
