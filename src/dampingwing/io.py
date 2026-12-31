"""Spectrum files: one .npz per spectrum with a JSON metadata block.

Arrays: wl_obs_um, fl_uJy, flerr_uJy. Metadata (meta_json) carries at least
z, A_1500_uJy, beta_fnu, and either grating or R_obs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_spectrum(path, wl_obs_um, fl_uJy, flerr_uJy, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        wl_obs_um=np.asarray(wl_obs_um, float),
        fl_uJy=np.asarray(fl_uJy, float),
        flerr_uJy=np.asarray(flerr_uJy, float) if flerr_uJy is not None else np.array([]),
        meta_json=json.dumps(meta),
    )


def load_spectrum(path):
    """Return (wl_obs_um, fl_uJy, flerr_uJy or None, meta)."""
    d = np.load(path, allow_pickle=True)
    err = d["flerr_uJy"]
    return (np.asarray(d["wl_obs_um"], float), np.asarray(d["fl_uJy"], float),
            None if err.size == 0 else np.asarray(err, float),
            json.loads(str(d["meta_json"])))
