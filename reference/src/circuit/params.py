"""Parameters of the Shiu Drosophila brain model, read from the clone.

[확실] Values are never copied into this file: `upstream_params()` imports
`third_party/Drosophila_brain_model/model.py` and returns its
`default_params` dict as-is, so the pinned commit is the single source of
truth. `PARAM_PROVENANCE` only records where each value comes from and which
paper the upstream comments cite, for the manifest and the report.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
UPSTREAM_DIR = PROJECT_ROOT / "third_party" / "Drosophila_brain_model"
UPSTREAM_MODEL = UPSTREAM_DIR / "model.py"

#: Which upstream key holds which quantity, and the citation in its comment.
#: [확실] read from model.py of the pinned commit; no value is restated here.
PARAM_PROVENANCE: dict[str, dict[str, str]] = {
    "v_0": {"quantity": "resting potential", "source": "Kakaria & de Bivort 2017, 10.3389/fnbeh.2017.00008"},
    "v_rst": {"quantity": "reset potential after spike", "source": "Kakaria & de Bivort 2017"},
    "v_th": {"quantity": "spike threshold", "source": "Kakaria & de Bivort 2017"},
    "t_mbr": {"quantity": "membrane time constant", "source": "Kakaria & de Bivort 2017 (C*R = .002 uF * 10 Mohm)"},
    "tau": {"quantity": "synaptic time constant", "source": "Juergensen et al., 10.1088/2634-4386/ac3ba6"},
    "t_rfc": {"quantity": "refractory period", "source": "Lazar et al., 10.7554/eLife.62362"},
    "t_dly": {"quantity": "synaptic delay", "source": "Paul et al. 2015, 10.3389/fncel.2015.00029"},
    "w_syn": {"quantity": "weight per synapse", "source": "free parameter (upstream comment)"},
    "r_poi": {"quantity": "default Poisson rate", "source": "upstream default"},
    "r_poi2": {"quantity": "second Poisson rate", "source": "upstream default"},
    "f_poi": {"quantity": "Poisson synapse scaling factor", "source": "upstream default"},
    "t_run": {"quantity": "trial duration", "source": "upstream default"},
    "n_run": {"quantity": "number of trials", "source": "upstream default"},
}

#: Keys whose values the parameter report has to show.
REPORTED_KEYS = (
    "v_0", "v_rst", "v_th", "t_mbr", "tau", "t_rfc", "t_dly", "w_syn",
    "r_poi", "r_poi2", "f_poi", "t_run", "n_run",
)


class UpstreamMissingError(RuntimeError):
    """The pinned clone is not where it is expected to be."""


def upstream_module(path: str | Path | None = None):
    """Import the upstream `model.py` from the clone (not a copy of it)."""
    model_path = Path(path) if path else UPSTREAM_MODEL
    if not model_path.is_file():
        raise UpstreamMissingError(
            f"{model_path} not found - clone philshiu/Drosophila_brain_model into "
            "third_party/ first (its commit is recorded in the manifest)"
        )
    if str(model_path.parent) not in sys.path:
        sys.path.insert(0, str(model_path.parent))
    spec = importlib.util.spec_from_file_location("shiu_model", model_path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise UpstreamMissingError(f"cannot import {model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upstream_params(path: str | Path | None = None) -> dict[str, Any]:
    """`default_params` of the pinned upstream model, unmodified."""
    return dict(upstream_module(path).default_params)


def param_table(params: Mapping[str, Any] | None = None) -> list[dict[str, str]]:
    """Rows of (key, quantity, value as read, citation) for the report/manifest."""
    params = params if params is not None else upstream_params()
    rows = []
    for key in REPORTED_KEYS:
        meta = PARAM_PROVENANCE.get(key, {})
        rows.append(
            {
                "key": key,
                "quantity": meta.get("quantity", "unknown"),
                "value": str(params.get(key, "unknown")),
                "source": meta.get("source", "unknown"),
            }
        )
    return rows
