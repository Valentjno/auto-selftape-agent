"""Rendering orchestration: pipeline, encoder and run report."""

from auto_selftape_agent.rendering.pipeline import PipelineError, RunReport, run_pipeline
from auto_selftape_agent.rendering.report import report_path_for, write_report

__all__ = ["PipelineError", "RunReport", "report_path_for", "run_pipeline", "write_report"]
