"""Final encoding: move the silent temp video to output, muxing audio if present."""

import shutil
from pathlib import Path

from auto_selftape_agent.video.audio import mux_audio


def encode_output(
    temp_path: Path,
    input_path: Path,
    output_path: Path,
    *,
    has_audio: bool,
    preserve_audio: bool = True,
) -> bool:
    """Produce ``output_path`` from the silent ``temp_path`` video.

    When the input has audio and preservation is on, the input audio is
    stream-copied onto the rewritten video via :func:`mux_audio`.
    Otherwise the temp file is moved into place. Returns True when audio
    was muxed. Parent directories are created.
    """
    temp_path = Path(temp_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if has_audio and preserve_audio:
        return bool(mux_audio(temp_path, Path(input_path), output_path))
    shutil.move(str(temp_path), str(output_path))
    return False
