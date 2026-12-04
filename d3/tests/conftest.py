import subprocess
from pathlib import Path

import numpy as np
import pytest

from d3repro.data.decode import ffmpeg_exe


def make_video(path: Path, fps: int, seconds: float, level_fn, size=(96, 64), codec="libx264") -> Path:
    """Write a gray video whose brightness at time t is level_fn(t) (0..255)."""
    w, h = size
    n = int(round(fps * seconds))
    frames = np.stack([np.full((h, w, 3), int(level_fn(i / fps)), np.uint8) for i in range(n)])
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", codec, "-pix_fmt", "yuv420p", "-qp", "0", str(path)]
    subprocess.run(cmd, input=frames.tobytes(), check=True)
    return path


def step_level(t: float) -> int:
    """Brightness steps every 1/8 s: 10, 20, ..., so frame k at 8 fps should read 10*(k+1)."""
    return min(10 * (int(np.floor(t * 8 + 1e-6)) + 1), 250)


@pytest.fixture
def video_factory(tmp_path):
    def _make(name, fps, seconds, level_fn=step_level, **kw):
        return make_video(tmp_path / name, fps, seconds, level_fn, **kw)
    return _make
