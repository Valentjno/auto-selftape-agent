"""Video probe/IO package (RGB frames downstream of the reader)."""

from auto_selftape_agent.video.audio import mux_audio
from auto_selftape_agent.video.probe import VideoInfo, VideoProbeError, probe_video
from auto_selftape_agent.video.reader import iter_frames
from auto_selftape_agent.video.writer import write_video

__all__ = [
    "VideoInfo",
    "VideoProbeError",
    "iter_frames",
    "mux_audio",
    "probe_video",
    "write_video",
]
