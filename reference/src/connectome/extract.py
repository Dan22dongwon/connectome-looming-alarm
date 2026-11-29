"""Extract the LC4/LPLC2 -> Giant Fiber graphs from a connectome release.

Two graphs, per ch.2:

    direct    seed cell types (LC4, LPLC2) -> output cell type (GF), nothing else
    extended  the direct graph plus the hand-curated cell types listed in
              `extended.candidates` of the config, each with a literature
              reference. Nothing is ever added automatically: a cell type that
              is not written down by a human does not enter the graph.

Outputs under `data/derived/`:

    neurons.parquet       one row per node of the primary-threshold graph
    edges.parquet         one row per aggregated (pre, post) pair
    fidelity.csv          sensitivity across synapse thresholds, including
                          retained_input_fraction
    graph_manifest.json   run manifest + extraction parameters and counts

The required-column lists are read from the config (`schema.required.*` when
present), so the ch.2 table can be applied without touching this module. The
defaults below are a draft.

CLI:
    python -m src.connectome.extract --config configs/graph_extraction.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from src import manifest as mf

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
UNKNOWN = mf.UNKNOWN

#: Required columns, exactly as implementation_spec.md ch.2 lists them.
#: Still overridable from the config via schema.required.*, but the defaults
#: are now the document's.
REQUIRED_NEURON_COLUMNS: tuple[str, ...] = (
    "dataset",
    "release",
    "neuron_id",
    "cell_type",
    "side",
    "annotation_source",
)
REQUIRED_EDGE_COLUMNS: tuple[str, ...] = (
    "pre_id",
    "post_id",
    "synapse_count",
    "sign",
    "sign_basis",
    "inclusion_reason",
)
REQUIRED_FIDELITY_COLUMNS: tuple[str, ...] = (
    "component",
    "evidence_level",
    "source",
    "assumed_value",
    "uncertainty",
)
REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "selection_rule",
    "edge_threshold",
    "hashes",
    "removed_nodes",
    "retained_input_fraction",
)

ROLE_SEED = "seed"
ROLE_OUTPUT = "output"
ROLE_EXTENDED = "extended"

SIDE_UNKNOWN = "unknown"


class ExtractionError(RuntimeError):
    """Raised when the raw tables violate an invariant that must not be fixed silently."""


@dataclass
class ValidationReport:
    """What had to be repaired or dropped while reading the raw tables."""

    n_raw_edge_rows: int = 0
    n_negative_syn_rows: int = 0
    n_zero_syn_rows_dropped: int = 0
    n_dangling_edges_dropped: int = 0
    n_duplicate_pairs_merged: int = 0
    n_self_connections: int = 0
    n_self_connections_dropped: int = 0
    n_missing_nt: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_raw_edge_rows": self.n_raw_edge_rows,
            "n_negative_syn_rows": self.n_negative_syn_rows,
            "n_zero_syn_rows_dropped": self.n_zero_syn_rows_dropped,
            "n_dangling_edges_dropped": self.n_dangling_edges_dropped,
            "n_duplicate_pairs_merged": self.n_duplicate_pairs_merged,
            "n_self_connections": self.n_self_connections,
            "n_self_connections_dropped": self.n_self_connections_dropped,
            "n_missing_nt": self.n_missing_nt,
            "notes": list(self.notes),
        }


@dataclass
class GraphResult:
    """One graph at one threshold."""

    kind: str
    threshold: int
    neurons: pd.DataFrame
    edges: pd.DataFrame
    stats: dict[str, Any]


# --------------------------------------------------------------------------- #
# reading and canonicalising
# --------------------------------------------------------------------------- #
def graph_hash(neurons_file: str | Path, edges_file: str | Path) -> str:
    """The single value configs carry as `connectome.graph_hash`.

    One definition for both sides: `extract` writes it into
    `graph_manifest.json`, and a run checks the files it loaded against the
    hash its config states.
    """
    return mf.sha256_obj([mf.sha256_file(Path(neurons_file)), mf.sha256_file(Path(edges_file))])


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a csv/csv.gz/parquet/feather table."""
    path = Path(path)
    suffixes = [s.lower() for s in path.suffixes]
    if ".parquet" in suffixes:
        return pd.read_parquet(path)
    if ".feather" in suffixes or ".arrow" in suffixes:
        return pd.read_feather(path)
    if ".csv" in suffixes or ".tsv" in suffixes:
        sep = "\t" if ".tsv" in suffixes else ","
        return pd.read_csv(path, sep=sep, low_memory=False)
    raise ExtractionError(f"unsupported table format: {path.name}")


def _column_map(section: Mapping[str, Any]) -> dict[str, str]:
    """source column -> canonical name, skipping entries set to null."""
    return {str(src): canon for canon, src in section.items() if src is not None}


def canonicalize_side(value: Any, side_values: Mapping[str, Sequence[str]]) -> str:
    """Map a release's side label onto left/right/center, else "unknown"."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return SIDE_UNKNOWN
    text = str(value).strip()
    for canon, aliases in (side_values or {}).items():
        if text == canon or text.lower() == str(canon).lower():
            return str(canon)
        for alias in aliases or ():
            if text.lower() == str(alias).lower():
                return str(canon)
    return SIDE_UNKNOWN


def canonicalize_tables(
    neurons_raw: pd.DataFrame,
    edges_raw: pd.DataFrame,
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rename release-specific columns to the canonical ones and normalise side."""
    input_section = config.get("input") or {}
    columns = input_section.get("columns") or {}
    neuron_map = _column_map(columns.get("neurons") or {})
    edge_map = _column_map(columns.get("edges") or {})

    missing_n = [src for src in neuron_map if src not in neurons_raw.columns]
    missing_e = [src for src in edge_map if src not in edges_raw.columns]
    if missing_n:
        raise ExtractionError(f"neuron table has no column(s) {missing_n}; got {list(neurons_raw.columns)}")
    if missing_e:
        raise ExtractionError(f"edge table has no column(s) {missing_e}; got {list(edges_raw.columns)}")

    neurons = neurons_raw.rename(columns=neuron_map).copy()
    edges = edges_raw.rename(columns=edge_map).copy()

    for required, table, name in (
        (("neuron_id", "cell_type"), neurons, "neurons"),
        (("pre_id", "post_id", "synapse_count"), edges, "edges"),
    ):
        absent = [c for c in required if c not in table.columns]
        if absent:
            raise ExtractionError(f"canonical {name} table is missing {absent}")

    neurons["neuron_id"] = neurons["neuron_id"].astype(str)
    neurons["cell_type"] = neurons["cell_type"].astype(str)
    # ch.2 requires the release provenance on every row; it comes from the
    # config, never from a guess.
    for column, key in (("dataset", "dataset"), ("release", "release"),
                        ("annotation_source", "annotation_source")):
        if column not in neurons.columns:
            neurons[column] = input_section.get(key, UNKNOWN)
    side_values = input_section.get("side_values") or {}
    if "side" not in neurons.columns:
        neurons["side"] = SIDE_UNKNOWN
    neurons["side"] = [canonicalize_side(v, side_values) for v in neurons["side"]]
    if "nt_type" not in neurons.columns:
        neurons["nt_type"] = None
    if "nt_confidence" not in neurons.columns:
        neurons["nt_confidence"] = None

    edges["pre_id"] = edges["pre_id"].astype(str)
    edges["post_id"] = edges["post_id"].astype(str)
    return neurons, edges


# --------------------------------------------------------------------------- #
# validation and aggregation  (the invariants T01 checks)
# --------------------------------------------------------------------------- #
def validate_and_aggregate(
    neurons: pd.DataFrame,
    edges: pd.DataFrame,
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, ValidationReport]:
    """Drop unusable rows, collapse duplicate pairs, and report what happened.

    Guarantees on the returned edge table:
      * no negative or zero synapse counts
      * no edge referencing a neuron that is absent from the neuron table
      * one row per (pre_id, post_id) pair
    """
    agg = config.get("aggregation") or {}
    report = ValidationReport(n_raw_edge_rows=int(len(edges)))

    edges = edges.copy()
    edges["synapse_count"] = pd.to_numeric(edges["synapse_count"], errors="coerce")
    if edges["synapse_count"].isna().any():
        n = int(edges["synapse_count"].isna().sum())
        raise ExtractionError(f"{n} edge row(s) have a non-numeric synapse count")

    negative = edges["synapse_count"] < 0
    report.n_negative_syn_rows = int(negative.sum())
    if report.n_negative_syn_rows:
        # a negative count is a corrupt input, not something to silently fix
        raise ExtractionError(
            f"{report.n_negative_syn_rows} edge row(s) have a negative synapse count"
        )

    zero = edges["synapse_count"] == 0
    report.n_zero_syn_rows_dropped = int(zero.sum())
    edges = edges.loc[~zero]

    known = set(neurons["neuron_id"])
    dangling = ~(edges["pre_id"].isin(known) & edges["post_id"].isin(known))
    report.n_dangling_edges_dropped = int(dangling.sum())
    if report.n_dangling_edges_dropped:
        if agg.get("strict_dangling_edges", False):
            raise ExtractionError(
                f"{report.n_dangling_edges_dropped} edge(s) reference neurons absent "
                "from the neuron table (aggregation.strict_dangling_edges is on)"
            )
        report.notes.append(
            f"dropped {report.n_dangling_edges_dropped} edge(s) with an endpoint "
            "missing from the neuron table"
        )
    edges = edges.loc[~dangling]

    self_edges = edges["pre_id"] == edges["post_id"]
    report.n_self_connections = int(self_edges.sum())
    if report.n_self_connections and agg.get("drop_self_connections", True):
        report.n_self_connections_dropped = report.n_self_connections
        report.notes.append(f"dropped {report.n_self_connections} self-connection(s)")
        edges = edges.loc[~self_edges]

    how = str(agg.get("merge_duplicate_pairs", "sum")).lower()
    if how not in {"sum", "max", "first"}:
        raise ExtractionError(f"aggregation.merge_duplicate_pairs must be sum|max|first, got {how!r}")
    n_pairs = int(len(edges.groupby(["pre_id", "post_id"], sort=False, observed=True).size()))
    report.n_duplicate_pairs_merged = int(len(edges)) - n_pairs
    grouped = edges.groupby(["pre_id", "post_id"], as_index=False, sort=False, observed=True)
    merged = grouped.agg(synapse_count=("synapse_count", how), n_rows_merged=("synapse_count", "size"))
    merged["synapse_count"] = merged["synapse_count"].astype("int64")
    merged["is_self"] = merged["pre_id"] == merged["post_id"]
    return merged.reset_index(drop=True), report


# --------------------------------------------------------------------------- #
# sign from the neurotransmitter prediction
# --------------------------------------------------------------------------- #
def assign_signs(neurons: pd.DataFrame, config: Mapping[str, Any]) -> pd.DataFrame:
    """Add `sign` and `sign_basis` to the neuron table.

    The sign of a connection is a property of the presynaptic neuron, so it is
    assigned per neuron here and copied onto its outgoing edges later. Anything
    the mapping does not cover - or that falls below `sign.min_confidence` -
    becomes "unknown", never a guess.
    """
    sign_cfg = config.get("sign") or {}
    mapping = {str(k): str(v) for k, v in (sign_cfg.get("mapping") or {}).items()}
    rule_id = str(sign_cfg.get("rule_id", "nt_map"))
    default = str(sign_cfg.get("default", UNKNOWN))
    min_conf = sign_cfg.get("min_confidence")

    signs: list[str] = []
    bases: list[str] = []
    for nt, conf in zip(neurons.get("nt_type", []), neurons.get("nt_confidence", [])):
        nt_text = None if nt is None or (isinstance(nt, float) and pd.isna(nt)) else str(nt).strip()
        if not nt_text:
            signs.append(default)
            bases.append(f"{rule_id}: no nt prediction in annotation -> {default}")
            continue
        mapped = mapping.get(nt_text)
        if mapped is None:
            signs.append(default)
            bases.append(f"{rule_id}: nt={nt_text} not in mapping -> {default}")
            continue
        conf_text = ""
        if conf is not None and not (isinstance(conf, float) and pd.isna(conf)):
            conf_text = f", confidence={float(conf):.3g}"
            if min_conf is not None and float(conf) < float(min_conf):
                signs.append(default)
                bases.append(
                    f"{rule_id}: nt={nt_text}{conf_text} below min_confidence="
                    f"{min_conf} -> {default}"
                )
                continue
        signs.append(mapped)
        bases.append(f"{rule_id}: nt prediction {nt_text}{conf_text} -> {mapped}")

    out = neurons.copy()
    out["sign"] = signs
    out["sign_basis"] = bases
    return out


# --------------------------------------------------------------------------- #
# graph construction
# --------------------------------------------------------------------------- #
def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def candidate_entries(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """cell_type -> the curated entry (role, reference, doi) that admitted it."""
    out: dict[str, dict[str, Any]] = {}
    for entry in (config.get("extended") or {}).get("candidates") or []:
        if isinstance(entry, Mapping) and entry.get("cell_type"):
            out[str(entry["cell_type"])] = dict(entry)
        elif isinstance(entry, str):
            out[entry] = {"cell_type": entry}
    return out


def candidate_cell_types(config: Mapping[str, Any]) -> list[str]:
    """Cell types a human listed in `extended.candidates`, in order."""
    out: list[str] = []
    for entry in (config.get("extended") or {}).get("candidates") or []:
        if isinstance(entry, Mapping) and entry.get("cell_type"):
            out.append(str(entry["cell_type"]))
        elif isinstance(entry, str):
            out.append(entry)
    return out


#: Rules that may pick the output set from the release itself (D114).
OUTPUT_SELECTION_RULES: tuple[str, ...] = ("descending_from_seeds_v1",)


@dataclass
class OutputSelection:
    """The output neurons a rule picked out of the release, and how.

    Nothing here is a setting: `neuron_ids`, `cell_types` and the counts are
    extraction results, so a cell type list never has to be written down
    (CLAUDE.md rule 2).
    """

    rule_id: str
    class_column: str
    class_contains: str
    min_synapses: int
    neuron_ids: list[str]
    cell_types: dict[str, int]
    n_class_in_release: int
    n_pairs_before_threshold: int
    n_pairs_kept: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "class_column": self.class_column,
            "class_contains": self.class_contains,
            "min_synapses": int(self.min_synapses),
            "n_output_neurons": len(self.neuron_ids),
            "n_output_cell_types": len(self.cell_types),
            "cell_types": dict(self.cell_types),
            "neuron_ids": list(self.neuron_ids),
            "n_class_in_release": int(self.n_class_in_release),
            "n_pairs_before_threshold": int(self.n_pairs_before_threshold),
            "n_pairs_kept": int(self.n_pairs_kept),
        }


def select_output_ids(
    neurons: pd.DataFrame,
    edges: pd.DataFrame,
    config: Mapping[str, Any],
) -> OutputSelection | None:
    """Pick the output neurons from the data, per `targets.output_selection`.

    `descending_from_seeds_v1`: a neuron whose `class_column` contains
    `class_contains` (case-insensitive) and that receives at least
    `min_synapses_from_seed_pair` synapses from one seed neuron, counted on the
    aggregated pair table - the rule and threshold F-2 used (D61).

    Returns None when the config states no rule, so the v0.2.0 path (an
    explicit `output_cell_types` list) keeps working unchanged.
    """
    targets = config.get("targets") or {}
    rule_cfg = targets.get("output_selection")
    if not rule_cfg:
        return None
    if _as_list(targets.get("output_cell_types")):
        raise ExtractionError(
            "targets.output_cell_types and targets.output_selection are both set; "
            "the output set has to come from one place only"
        )

    rule_id = str(rule_cfg.get("rule_id", UNKNOWN))
    if rule_id not in OUTPUT_SELECTION_RULES:
        raise ExtractionError(
            f"unknown targets.output_selection.rule_id {rule_id!r}; "
            f"known rules: {list(OUTPUT_SELECTION_RULES)}"
        )
    column = str(rule_cfg.get("class_column", "super_class"))
    if column not in neurons.columns:
        raise ExtractionError(
            f"neuron table has no column {column!r} for the output selection rule; "
            f"map it in input.columns.neurons (got {list(neurons.columns)})"
        )
    contains = str(rule_cfg.get("class_contains", "descending"))
    stated = rule_cfg.get("min_synapses_from_seed_pair")
    min_syn = int(stated) if stated is not None else int(
        config.get("primary_threshold") or min(config.get("thresholds") or [1])
    )

    seeds = set(_as_list(targets.get("seed_cell_types")))
    seed_ids = set(neurons.loc[neurons["cell_type"].isin(seeds), "neuron_id"])
    in_class = neurons[column].astype(str).str.contains(contains, case=False, na=False)
    class_ids = set(neurons.loc[in_class, "neuron_id"])

    pairs = edges.loc[edges["pre_id"].isin(seed_ids) & edges["post_id"].isin(class_ids)]
    kept = pairs.loc[pairs["synapse_count"] >= min_syn]
    ids = sorted(set(kept["post_id"]))

    by_type = (
        neurons.loc[neurons["neuron_id"].isin(ids)]
        .groupby("cell_type", observed=True)["neuron_id"]
        .nunique()
        .sort_index()
    )
    return OutputSelection(
        rule_id=rule_id,
        class_column=column,
        class_contains=contains,
        min_synapses=min_syn,
        neuron_ids=[str(i) for i in ids],
        cell_types={str(k): int(v) for k, v in by_type.items()},
        n_class_in_release=len(class_ids),
        n_pairs_before_threshold=int(len(pairs)),
        n_pairs_kept=int(len(kept)),
    )


def assign_roles(
    neurons: pd.DataFrame,
    config: Mapping[str, Any],
    output_ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Tag every neuron as seed / output / extended, or leave it out.

    With `output_ids` (from `select_output_ids`) the output role is decided per
    neuron id instead of per cell type, so the DN set stays a measurement.
    """
    targets = config.get("targets") or {}
    seeds = set(_as_list(targets.get("seed_cell_types")))
    output_types = set(_as_list(targets.get("output_cell_types")))
    picked = {str(i) for i in output_ids} if output_ids is not None else None
    extended = set(candidate_cell_types(config)) - seeds - output_types

    roles: list[str | None] = []
    for neuron_id, cell_type in zip(neurons["neuron_id"], neurons["cell_type"]):
        if picked is not None and str(neuron_id) in picked:
            roles.append(ROLE_OUTPUT)
        elif picked is None and cell_type in output_types:
            roles.append(ROLE_OUTPUT)
        elif cell_type in seeds:
            roles.append(ROLE_SEED)
        elif cell_type in extended:
            roles.append(ROLE_EXTENDED)
        else:
            roles.append(None)
    out = neurons.copy()
    out["role"] = roles
    return out


def build_graph(
    neurons: pd.DataFrame,
    edges: pd.DataFrame,
    config: Mapping[str, Any],
    kind: str,
    threshold: int,
) -> GraphResult:
    """Build the direct or extended graph at one synapse threshold."""
    if kind not in {"direct", "extended"}:
        raise ExtractionError(f"graph kind must be direct|extended, got {kind!r}")

    roles_wanted = {ROLE_SEED, ROLE_OUTPUT} if kind == "direct" else {ROLE_SEED, ROLE_OUTPUT, ROLE_EXTENDED}
    nodes = neurons.loc[neurons["role"].isin(roles_wanted)].copy()
    node_ids = set(nodes["neuron_id"])

    kept = edges.loc[
        edges["pre_id"].isin(node_ids)
        & edges["post_id"].isin(node_ids)
        & (edges["synapse_count"] >= int(threshold))
    ].copy()

    role_by_id = dict(zip(nodes["neuron_id"], nodes["role"]))
    if kind == "direct":
        # only seed -> output edges; no seed-seed or output-output traffic
        keep = [
            role_by_id.get(a) == ROLE_SEED and role_by_id.get(b) == ROLE_OUTPUT
            for a, b in zip(kept["pre_id"], kept["post_id"])
        ]
        kept = kept.loc[pd.Series(keep, index=kept.index)] if len(kept) else kept
    elif not (config.get("aggregation") or {}).get("include_intra_set_edges", False):
        # ch.2: the extended graph may only add literature-backed paths, so an
        # edge has to touch a curated candidate (or be a direct seed->output
        # edge). Intra-set traffic without a basis stays out unless the config
        # explicitly asks for it.
        keep = [
            (role_by_id.get(a) == ROLE_SEED and role_by_id.get(b) == ROLE_OUTPUT)
            or role_by_id.get(a) == ROLE_EXTENDED
            or role_by_id.get(b) == ROLE_EXTENDED
            for a, b in zip(kept["pre_id"], kept["post_id"])
        ]
        kept = kept.loc[pd.Series(keep, index=kept.index)] if len(kept) else kept

    meta = nodes.set_index("neuron_id")
    for prefix, column in (("pre", "pre_id"), ("post", "post_id")):
        kept[f"{prefix}_type"] = [meta["cell_type"].get(i, UNKNOWN) for i in kept[column]]
        kept[f"{prefix}_side"] = [meta["side"].get(i, SIDE_UNKNOWN) for i in kept[column]]
    kept["sign"] = [meta["sign"].get(i, UNKNOWN) for i in kept["pre_id"]]
    kept["sign_basis"] = [meta["sign_basis"].get(i, f"unknown presynaptic neuron -> {UNKNOWN}") for i in kept["pre_id"]]
    kept["graph"] = kind
    kept["threshold"] = int(threshold)

    # ch.2 requires a stated reason for every edge in the output
    candidates = candidate_entries(config)
    reasons = []
    for pre, post in zip(kept["pre_id"], kept["post_id"]):
        pre_role, post_role = role_by_id.get(pre), role_by_id.get(post)
        pre_type = meta["cell_type"].get(pre, UNKNOWN)
        post_type = meta["cell_type"].get(post, UNKNOWN)
        if pre_role == ROLE_SEED and post_role == ROLE_OUTPUT:
            reasons.append(f"direct_path: {pre_type} -> {post_type}")
        elif pre_role == ROLE_EXTENDED or post_role == ROLE_EXTENDED:
            cell_type = pre_type if pre_role == ROLE_EXTENDED else post_type
            entry = candidates.get(cell_type, {})
            reasons.append(
                f"extended_candidate: {cell_type} "
                f"({entry.get('role', UNKNOWN)}; {entry.get('reference', UNKNOWN)})"
            )
        else:
            # both endpoints are already in the graph for another reason; the
            # edge is kept but it is not itself a curated inclusion
            reasons.append(f"within_included_nodes: {pre_type} -> {post_type}")
    kept["inclusion_reason"] = reasons

    # per-node degree inside this graph
    in_deg = kept.groupby("post_id", observed=True)["synapse_count"].agg(["count", "sum"]) if len(kept) else None
    out_deg = kept.groupby("pre_id", observed=True)["synapse_count"].agg(["count", "sum"]) if len(kept) else None
    nodes["n_in_edges"] = [int(in_deg["count"].get(i, 0)) if in_deg is not None else 0 for i in nodes["neuron_id"]]
    nodes["syn_in"] = [int(in_deg["sum"].get(i, 0)) if in_deg is not None else 0 for i in nodes["neuron_id"]]
    nodes["n_out_edges"] = [int(out_deg["count"].get(i, 0)) if out_deg is not None else 0 for i in nodes["neuron_id"]]
    nodes["syn_out"] = [int(out_deg["sum"].get(i, 0)) if out_deg is not None else 0 for i in nodes["neuron_id"]]
    nodes["in_direct"] = nodes["role"].isin({ROLE_SEED, ROLE_OUTPUT})
    nodes["in_extended"] = True
    nodes["threshold"] = int(threshold)
    nodes["graph"] = kind

    stats = graph_stats(nodes, kept, edges, kind, threshold)
    return GraphResult(kind=kind, threshold=int(threshold), neurons=nodes.reset_index(drop=True),
                       edges=kept.reset_index(drop=True), stats=stats)


def graph_stats(
    nodes: pd.DataFrame,
    kept_edges: pd.DataFrame,
    all_edges: pd.DataFrame,
    kind: str,
    threshold: int,
) -> dict[str, Any]:
    """Counts for one graph, including how much input the threshold cut away.

    retained_input_fraction = synapses on the kept edges, divided by all
    synapses onto the same postsynaptic neurons in the aggregated raw table
    (from any presynaptic partner). 1 - fraction is the truncated input.
    """
    post_ids = set(nodes.loc[nodes["role"] == ROLE_OUTPUT, "neuron_id"])
    graph_post_ids = set(nodes["neuron_id"])
    total_onto_graph = float(all_edges.loc[all_edges["post_id"].isin(graph_post_ids), "synapse_count"].sum())
    kept_syn = float(kept_edges["synapse_count"].sum()) if len(kept_edges) else 0.0
    retained = (kept_syn / total_onto_graph) if total_onto_graph > 0 else float("nan")

    total_onto_outputs = float(all_edges.loc[all_edges["post_id"].isin(post_ids), "synapse_count"].sum())
    kept_onto_outputs = (
        float(kept_edges.loc[kept_edges["post_id"].isin(post_ids), "synapse_count"].sum()) if len(kept_edges) else 0.0
    )
    retained_outputs = (kept_onto_outputs / total_onto_outputs) if total_onto_outputs > 0 else float("nan")

    isolated_outputs = sorted(
        nodes.loc[(nodes["role"] == ROLE_OUTPUT) & (nodes["n_in_edges"] == 0), "neuron_id"]
    )
    return {
        "graph": kind,
        "threshold": int(threshold),
        "n_neurons": int(len(nodes)),
        "n_edges": int(len(kept_edges)),
        "total_synapses": int(kept_syn),
        "retained_input_fraction": retained,
        "retained_input_fraction_outputs": retained_outputs,
        "n_seed_neurons": int((nodes["role"] == ROLE_SEED).sum()),
        "n_output_neurons": int((nodes["role"] == ROLE_OUTPUT).sum()),
        "n_extended_neurons": int((nodes["role"] == ROLE_EXTENDED).sum()),
        "n_self_connections": int(kept_edges["is_self"].sum()) if len(kept_edges) else 0,
        "n_isolated_output_nodes": len(isolated_outputs),
        "isolated_output_nodes": isolated_outputs,
        "n_sign_unknown_edges": int((kept_edges["sign"] == UNKNOWN).sum()) if len(kept_edges) else 0,
    }


def sensitivity_table(
    neurons: pd.DataFrame,
    edges: pd.DataFrame,
    config: Mapping[str, Any],
    thresholds: Iterable[int] | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, int], GraphResult]]:
    """Neuron/edge counts and retained input per graph per threshold."""
    thresholds = list(thresholds if thresholds is not None else config.get("thresholds") or [1])
    rows: list[dict[str, Any]] = []
    graphs: dict[tuple[str, int], GraphResult] = {}
    for kind in ("direct", "extended"):
        for threshold in thresholds:
            result = build_graph(neurons, edges, config, kind, int(threshold))
            graphs[(kind, int(threshold))] = result
            row = dict(result.stats)
            row.pop("isolated_output_nodes", None)
            rows.append(row)
    return pd.DataFrame(rows), graphs


def side_counts(neurons: pd.DataFrame, cell_types: Sequence[str] | None = None) -> pd.DataFrame:
    """Neuron counts per cell type and side - the ch.2 left/right table."""
    table = neurons if cell_types is None else neurons.loc[neurons["cell_type"].isin(list(cell_types))]
    counts = (
        table.groupby(["cell_type", "side"], as_index=False, observed=True)
        .agg(n=("neuron_id", "nunique"))
        .sort_values(["cell_type", "side"])
    )
    return counts.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# fidelity ledger (ch.2: component / evidence_level / source / assumed_value /
# uncertainty) and the separate threshold sweep
# --------------------------------------------------------------------------- #
def fidelity_table(
    config: Mapping[str, Any],
    report: "ValidationReport",
    graphs: Mapping[tuple[str, int], "GraphResult"],
    primary: int,
    selection: "OutputSelection | None" = None,
) -> pd.DataFrame:
    """One row per component whose evidence a reader has to be able to judge."""
    input_section = config.get("input") or {}
    aggregation = config.get("aggregation") or {}
    sign_cfg = config.get("sign") or {}
    rows: list[dict[str, Any]] = []

    def add(component, evidence_level, source, assumed_value, uncertainty=""):
        rows.append(
            {
                "component": component,
                "evidence_level": evidence_level,
                "source": source,
                "assumed_value": assumed_value,
                "uncertainty": uncertainty,
            }
        )

    add("dataset", "[확실]", "config input.dataset", input_section.get("dataset", UNKNOWN), "")
    add("release", "[확실]", "config input.release", input_section.get("release", UNKNOWN), "")
    add("annotation_source", "[확실]", "config input.annotation_source",
        input_section.get("annotation_source", UNKNOWN), "")
    add("seed_cell_types", "[확실]", "config targets.seed_cell_types",
        ", ".join(_as_list((config.get("targets") or {}).get("seed_cell_types"))),
        "세포 유형 명칭은 주석 파일 기준")
    add("output_cell_types", "[불확실]", "config targets.output_cell_types",
        ", ".join(_as_list((config.get("targets") or {}).get("output_cell_types"))),
        "GF의 주석 표기는 주석 파일에서 확인해야 한다 (spec ch.2)")
    if selection is not None:
        # D114: the output set is selected from the release, so the rule is the
        # setting and the ids/types/counts below are extraction results.
        add("output_selection_rule", "[확실]", "config targets.output_selection",
            f"{selection.rule_id}: {selection.class_column} ~ "
            f"'{selection.class_contains}', 씨앗 쌍 {selection.min_synapses}시냅스 이상",
            f"데이터셋의 {selection.class_contains} 뉴런 "
            f"{selection.n_class_in_release}개 중에서 고름")
        add("output_cell_types:derived", "[확실]", "select_output_ids (추출 결과)",
            ", ".join(f"{k} {v}" for k, v in selection.cell_types.items()),
            f"세포 {len(selection.neuron_ids)}개 / 유형 {len(selection.cell_types)}개. "
            "설정에 적은 목록이 아니라 추출 결과다")

    for entry in (config.get("extended") or {}).get("candidates") or []:
        if not isinstance(entry, Mapping):
            continue
        add(f"extended_candidate:{entry.get('cell_type', UNKNOWN)}", "[추정]",
            f"{entry.get('reference', UNKNOWN)} ({entry.get('doi', UNKNOWN)})",
            entry.get("role", UNKNOWN),
            "사람이 적은 목록에만 의존, 자동 확장 없음")

    add("edge_threshold", "[추정]", "config primary_threshold / thresholds", primary,
        "임계값별 뉴런·간선 수는 threshold_sensitivity.csv")
    add("duplicate_pair_rule", "[추정]", "config aggregation.merge_duplicate_pairs",
        aggregation.get("merge_duplicate_pairs", UNKNOWN),
        f"{report.n_duplicate_pairs_merged}개 행이 합쳐짐")
    add("self_connections", "[확실]", "validate_and_aggregate",
        report.n_self_connections,
        f"{report.n_self_connections_dropped}개 제거"
        if aggregation.get("drop_self_connections", True) else "유지")
    add("dangling_edges", "[확실]", "validate_and_aggregate",
        report.n_dangling_edges_dropped, "뉴런 표에 없는 끝점을 가진 간선은 제외")
    add("sign_rule", "[불확실]", f"config sign.{sign_cfg.get('rule_id', UNKNOWN)}",
        sign_cfg.get("mapping", {}),
        "전달물질 예측 기반. 수용체 맥락 미반영 (spec ch.2)")

    for kind in ("direct", "extended"):
        graph = graphs.get((kind, primary))
        if graph is None:
            continue
        stats = graph.stats
        add(f"retained_input_fraction:{kind}", "[확실]", "graph_stats",
            stats["retained_input_fraction"],
            f"1 - 값 만큼의 입력이 임계값 {primary}에서 잘림")
        add(f"outside_graph_input:{kind}", "[확실]", "graph_stats",
            1.0 - float(stats["retained_input_fraction_outputs"]),
            "출력 뉴런(DN)이 받는 전체 시냅스 중 **그래프 밖**에서 오는 비율. "
            "모형의 DN은 LC4·LPLC2 입력만 받으므로 이 비율만큼의 입력이 없다 (한계)")
        add(f"n_neurons:{kind}", "[확실]", "graph_stats", stats["n_neurons"], "")
        add(f"n_edges:{kind}", "[확실]", "graph_stats", stats["n_edges"], "")
        add(f"isolated_output_nodes:{kind}", "[확실]", "graph_stats",
            stats["n_isolated_output_nodes"],
            ", ".join(stats["isolated_output_nodes"]) or "없음")
        add(f"unknown_sign_edges:{kind}", "[불확실]", "graph_stats",
            stats["n_sign_unknown_edges"], "부호 미확정 간선")

    for note in config.get("fidelity_notes") or []:
        if isinstance(note, Mapping):
            add(note.get("component", UNKNOWN), note.get("evidence_level", "[모름]"),
                note.get("source", UNKNOWN), note.get("assumed_value", UNKNOWN),
                note.get("uncertainty", ""))

    table = pd.DataFrame(rows, columns=list(REQUIRED_FIDELITY_COLUMNS))
    return table


def removed_nodes(
    neurons: pd.DataFrame,
    graph: "GraphResult",
    baseline: "GraphResult | None" = None,
) -> list[dict[str, Any]]:
    """Role-tagged neurons that carry no edge in the written graph.

    With `baseline` (the same graph at the lowest threshold) the reason
    separates "no connection in this release at all" from "below the primary
    threshold", so a reader can tell a data fact from a parameter choice.
    """
    connected_at_baseline: set[str] = set()
    if baseline is not None and len(baseline.edges):
        connected_at_baseline = set(baseline.edges["pre_id"]) | set(baseline.edges["post_id"])

    out: list[dict[str, Any]] = []
    for _, row in graph.neurons.iterrows():
        if int(row.get("n_in_edges", 0)) or int(row.get("n_out_edges", 0)):
            continue
        neuron_id = row["neuron_id"]
        if baseline is None:
            reason = f"no edge at threshold {graph.threshold}"
        elif neuron_id in connected_at_baseline:
            reason = (f"below primary threshold {graph.threshold} "
                      f"(connected at threshold {baseline.threshold})")
        else:
            reason = f"no qualifying connection in this release (threshold {baseline.threshold})"
        out.append(
            {
                "neuron_id": neuron_id,
                "cell_type": row["cell_type"],
                "side": row.get("side", SIDE_UNKNOWN),
                "role": row.get("role", UNKNOWN),
                "status": row.get("status", UNKNOWN),
                "reason": reason,
            }
        )
    return out


# --------------------------------------------------------------------------- #
# required-column check
# --------------------------------------------------------------------------- #
def required_columns(config: Mapping[str, Any], table: str) -> tuple[str, ...]:
    """Required output columns, from the config if it states them."""
    stated = ((config.get("schema") or {}).get("required") or {}).get(table)
    if stated:
        return tuple(str(c) for c in stated)
    return REQUIRED_NEURON_COLUMNS if table == "neurons" else REQUIRED_EDGE_COLUMNS


def check_required_columns(df: pd.DataFrame, config: Mapping[str, Any], table: str) -> None:
    missing = [c for c in required_columns(config, table) if c not in df.columns]
    if missing:
        raise ExtractionError(f"{table}.parquet would be missing required column(s) {missing}")


# --------------------------------------------------------------------------- #
# end to end
# --------------------------------------------------------------------------- #
def extract(
    config_path: str | Path,
    *,
    raw_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the whole extraction and write the four output files."""
    config_path = Path(config_path)
    cfg = dict(config) if config is not None else mf.load_config(config_path)  # TBD gate

    input_section = cfg.get("input") or {}
    raw_root = Path(raw_dir) if raw_dir is not None else PROJECT_ROOT / "data" / "raw"
    neurons_path = _resolve(input_section.get("neurons_file"), raw_root)
    edges_path = _resolve(input_section.get("edges_file"), raw_root)
    for path in (neurons_path, edges_path):
        if not path.is_file():
            raise ExtractionError(f"input table not found: {path}")

    neurons_raw, edges_raw = read_table(neurons_path), read_table(edges_path)
    neurons, edges = canonicalize_tables(neurons_raw, edges_raw, cfg)
    edges, report = validate_and_aggregate(neurons, edges, cfg)
    neurons = assign_signs(neurons, cfg)
    selection = select_output_ids(neurons, edges, cfg)      # D114: rule, not a list
    neurons = assign_roles(
        neurons, cfg, output_ids=None if selection is None else selection.neuron_ids
    )

    sensitivity, graphs = sensitivity_table(neurons, edges, cfg)

    out_section = cfg.get("output") or {}
    version = str(out_section.get("version", "v0"))
    out_root = Path(out_dir) if out_dir is not None else _resolve(out_section.get("dir", "data/derived"), PROJECT_ROOT)
    out_root = out_root / version
    out_root.mkdir(parents=True, exist_ok=True)

    primary = int(cfg.get("primary_threshold") or min(cfg.get("thresholds") or [1]))
    if ("extended", primary) not in graphs:
        raise ExtractionError(f"primary_threshold {primary} is not in thresholds {cfg.get('thresholds')}")
    primary_graph = graphs[("extended", primary)]
    primary_direct = graphs[("direct", primary)]

    node_out = primary_graph.neurons.copy()
    node_out["in_direct"] = node_out["neuron_id"].isin(set(primary_direct.neurons["neuron_id"]))

    # one row per edge: the extended graph is the superset, and membership of
    # the direct graph is a flag rather than a second copy of the same edge
    direct_pairs = set(zip(primary_direct.edges["pre_id"], primary_direct.edges["post_id"]))
    edge_out = primary_graph.edges.copy()
    edge_out["in_direct"] = [
        (a, b) in direct_pairs for a, b in zip(edge_out["pre_id"], edge_out["post_id"])
    ]
    edge_out["graph"] = ["direct+extended" if flag else "extended" for flag in edge_out["in_direct"]]

    check_required_columns(node_out, cfg, "neurons")
    check_required_columns(edge_out, cfg, "edges")
    node_out = _ordered(node_out, required_columns(cfg, "neurons"))
    edge_out = _ordered(edge_out, required_columns(cfg, "edges"))

    lowest = min(int(x) for x in (cfg.get("thresholds") or [primary]))
    removed = removed_nodes(neurons, primary_graph, graphs.get(("extended", lowest)))
    fidelity = fidelity_table(cfg, report, graphs, primary, selection=selection)
    missing_fidelity = [c for c in REQUIRED_FIDELITY_COLUMNS if c not in fidelity.columns]
    if missing_fidelity:
        raise ExtractionError(f"fidelity.csv would be missing {missing_fidelity}")

    ids_file = out_root / str(out_section.get("neuron_ids", "neuron_ids.csv"))
    removed_file = out_root / str(out_section.get("removed_nodes", "removed_nodes.csv"))
    neurons_file = out_root / str(out_section.get("neurons", "neurons.parquet"))
    edges_file = out_root / str(out_section.get("edges", "edges.parquet"))
    fidelity_file = out_root / str(out_section.get("fidelity", "fidelity.csv"))
    sensitivity_file = out_root / str(out_section.get("threshold_sensitivity", "threshold_sensitivity.csv"))
    manifest_file = out_root / str(out_section.get("manifest", "graph_manifest.json"))

    node_out.to_parquet(neurons_file, index=False)
    # the verified id list that ch.11 `neuron_ids_file` points at
    node_out[["neuron_id", "cell_type", "side", "role"]].to_csv(ids_file, index=False)
    edge_out.to_parquet(edges_file, index=False)
    fidelity.to_csv(fidelity_file, index=False)
    pd.DataFrame(removed, columns=["neuron_id", "cell_type", "side", "role", "status", "reason"]
                 ).to_csv(removed_file, index=False)
    sensitivity.to_csv(sensitivity_file, index=False)

    base = mf.build_manifest(
        cfg,
        dataset_release=(cfg.get("input") or {}).get("release"),
        inputs={"neurons": neurons_path, "edges": edges_path, "config": config_path},
        repo=PROJECT_ROOT,
        check_tbd=False,
    ).to_dict()

    graph_manifest = {
        # the five keys implementation_spec.md ch.2 requires, at the top level
        "selection_rule": {
            "direct": "seed cell types -> output cell types only",
            "extended": "direct graph plus the hand-written extended.candidates list; never auto-expanded",
            "seed_cell_types": _as_list((cfg.get("targets") or {}).get("seed_cell_types")),
            "output_cell_types": _as_list((cfg.get("targets") or {}).get("output_cell_types")),
            "output_selection": None if selection is None else selection.to_dict(),
            "extended_candidates": (cfg.get("extended") or {}).get("candidates", []),
            "aggregation": cfg.get("aggregation", {}),
            "sign_rule": cfg.get("sign", {}),
        },
        "edge_threshold": {"primary": primary, "sweep": list(cfg.get("thresholds") or [])},
        "hashes": {
            "config": mf.sha256_file(config_path) if Path(config_path).is_file() else UNKNOWN,
            "inputs": base["provenance"]["sha256"],
            "neurons_parquet": mf.sha256_file(neurons_file),
            "edges_parquet": mf.sha256_file(edges_file),
            "fidelity_csv": mf.sha256_file(fidelity_file),
            "threshold_sensitivity_csv": mf.sha256_file(sensitivity_file),
            "manifest_body": base["manifest_sha256"],
            # the single value configs reference as connectome.graph_hash
            "graph": graph_hash(neurons_file, edges_file),
        },
        "removed_nodes": removed,
        "retained_input_fraction": {
            kind: graphs[(kind, primary)].stats["retained_input_fraction"]
            for kind in ("direct", "extended")
        },
        # D114: how much of the output neurons' input the graph actually holds.
        # 1 - value is what they receive from outside the graph (a limitation).
        "retained_input_fraction_outputs": {
            **{
                kind: graphs[(kind, primary)].stats["retained_input_fraction_outputs"]
                for kind in ("direct", "extended")
            },
            "note": "출력 뉴런에 들어오는 전체 시냅스 중 그래프에 남은 비율. "
                    "1 - 값은 그래프 밖 입력이며 모형에는 없다",
        },
        # everything else keeps the ch.1 manifest blocks
        **base,
        "extraction": {
            "schema_version": cfg.get("schema_version", UNKNOWN),
            "doc_reference": cfg.get("doc_reference", UNKNOWN),
            "output_version": version,
            "required_columns": {
                "neurons": list(required_columns(cfg, "neurons")),
                "edges": list(required_columns(cfg, "edges")),
                "fidelity": list(REQUIRED_FIDELITY_COLUMNS),
            },
            "targets": cfg.get("targets", {}),
            "extended_candidates_are_manual": True,
            "validation": report.to_dict(),
            "graphs": [g.stats for g in graphs.values()],
            "side_counts": side_counts(neurons.loc[neurons["role"].notna()]).to_dict(orient="records"),
            "outputs": {
                "neuron_ids": str(ids_file),
                "removed_nodes": str(removed_file),
                "neurons": str(neurons_file),
                "edges": str(edges_file),
                "fidelity": str(fidelity_file),
                "threshold_sensitivity": str(sensitivity_file),
            },
        },
    }
    missing_keys = [k for k in REQUIRED_MANIFEST_KEYS if k not in graph_manifest]
    if missing_keys:
        raise ExtractionError(f"graph_manifest.json would be missing {missing_keys}")

    manifest_file.write_text(
        json.dumps(graph_manifest, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    return {
        "neurons": node_out,
        "edges": edge_out,
        "fidelity": fidelity,
        "threshold_sensitivity": sensitivity,
        "graphs": graphs,
        "report": report,
        "manifest": graph_manifest,
        "paths": {
            "neuron_ids": ids_file,
            "removed_nodes": removed_file,
            "neurons": neurons_file,
            "edges": edges_file,
            "fidelity": fidelity_file,
            "threshold_sensitivity": sensitivity_file,
            "manifest": manifest_file,
        },
    }


def _ordered(df: pd.DataFrame, first: Sequence[str]) -> pd.DataFrame:
    """Put the required columns first, keep the rest in place."""
    head = [c for c in first if c in df.columns]
    tail = [c for c in df.columns if c not in head]
    return df[head + tail]


def _resolve(path: Any, root: Path) -> Path:
    p = Path(str(path))
    return p if p.is_absolute() else root / p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="extract the LC4/LPLC2 -> GF graphs")
    parser.add_argument("--config", default="configs/graph_extraction.yaml")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)

    try:
        result = extract(args.config, raw_dir=args.raw_dir, out_dir=args.out_dir)
    except mf.TBDValueError as exc:
        print(f"[extract] config is not runnable yet:\n{exc}", file=sys.stderr)
        return 2
    except ExtractionError as exc:
        print(f"[extract] {exc}", file=sys.stderr)
        return 4

    print(result["threshold_sensitivity"].to_string(index=False))
    for name, path in result["paths"].items():
        print(f"[extract] {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
