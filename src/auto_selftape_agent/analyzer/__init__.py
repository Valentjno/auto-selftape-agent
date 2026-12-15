"""Frame/mat analysis: scene, subject and background stats + model router."""

from auto_selftape_agent.analyzer.background import BackgroundStats, background_stats
from auto_selftape_agent.analyzer.router import choose_matting_model
from auto_selftape_agent.analyzer.scene import SceneInfo, analyze_frame
from auto_selftape_agent.analyzer.subject import SubjectStats, subject_stats

__all__ = [
    "BackgroundStats",
    "SceneInfo",
    "SubjectStats",
    "analyze_frame",
    "background_stats",
    "choose_matting_model",
    "subject_stats",
]
