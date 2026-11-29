"""Loading the Lund2013 image-viewing recordings (Andersson et al., 2017).

File format (verified against the dataset's README.docx and the files themselves):
each ``.mat`` file holds a struct ``ETdata`` with ``pos`` (n x 6), ``screenDim`` (m),
``screenRes`` (px), ``viewDist`` (m) and ``sampFreq`` (Hz). Columns of ``pos``:
timestamp (us), horizontal pupil diameter, vertical pupil diameter, gaze x (px),
gaze y (px), label. Labels: 1 fixation, 2 saccade, 3 PSO, 4 pursuit, 5 blink, 6 undefined.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from saccade_benchmark.preprocess import pixels_to_degrees

FIXATION, SACCADE, PSO, PURSUIT, BLINK, UNDEFINED = 1, 2, 3, 4, 5, 6
CODERS = ("MN", "RA")

# Corrected label file from Zemblys (2018); replaces the original MN file of this recording.
FIXES = {"UH29_img_Europe_labelled_MN.mat": "fix/UH29_img_Europe_labelled_FIX_MN.mat"}


@dataclass
class Recording:
    """One participant viewing one image, with labels from each expert coder."""

    name: str
    participant: str
    fs: float
    x_deg: np.ndarray  # horizontal gaze angle in degrees, NaN where the tracker lost the eye
    y_deg: np.ndarray
    labels: dict[str, np.ndarray] = field(default_factory=dict)  # coder -> int label per sample

    def __len__(self) -> int:
        return len(self.x_deg)


def _read(path: Path):
    etdata = loadmat(str(path), squeeze_me=True, struct_as_record=False)["ETdata"]
    return etdata


def load_recording(data_dir: Path, name: str) -> Recording:
    """Load recording ``name`` (e.g. ``UH21_img_Rome``) with both coders' labels.

    Gaze samples are identical across the two coders' files. In one recording
    (TH34_img_vy) the MN file has two extra trailing samples; all arrays are trimmed to the
    common length.
    """
    data_dir = Path(data_dir)
    pos, labels, geom = {}, {}, None
    for coder in CODERS:
        fname = f"{name}_labelled_{coder}.mat"
        path = data_dir / FIXES[fname] if fname in FIXES else data_dir / "img" / fname
        e = _read(path)
        pos[coder] = np.asarray(e.pos, dtype=float)
        geom = (
            float(e.sampFreq),
            float(e.viewDist),
            np.asarray(e.screenDim, float),
            np.asarray(e.screenRes, float),
        )
    n = min(len(p) for p in pos.values())
    ref = pos[CODERS[0]][:n]
    for coder in CODERS:
        if not np.array_equal(pos[coder][:n, 3:5], ref[:, 3:5]):
            raise ValueError(f"{name}: gaze differs between coders")
        labels[coder] = pos[coder][:n, 5].astype(int)
    fs, dist, dim, res = geom
    x_px, y_px = ref[:, 3].copy(), ref[:, 4].copy()
    # The tracker writes (0, 0) when it loses the eye (blink); treat as missing.
    lost = (x_px == 0) & (y_px == 0)
    x_px[lost] = np.nan
    y_px[lost] = np.nan
    x_deg, y_deg = pixels_to_degrees(x_px, y_px, dist, dim, res)
    return Recording(
        name=name,
        participant=name.split("_")[0],
        fs=fs,
        x_deg=x_deg,
        y_deg=y_deg,
        labels=labels,
    )


def list_recordings(data_dir: Path) -> list[str]:
    """Names of all image recordings that have both coders' files, sorted."""
    names = set()
    for p in (Path(data_dir) / "img").glob("*_labelled_MN.mat"):
        m = re.match(r"(.+)_labelled_MN\.mat", p.name)
        if m and (p.parent / f"{m.group(1)}_labelled_RA.mat").exists():
            names.add(m.group(1))
    return sorted(names)


def load_all(data_dir: Path) -> list[Recording]:
    """Load every image recording."""
    return [load_recording(data_dir, n) for n in list_recordings(data_dir)]
