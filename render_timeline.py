#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone renderer for the Living Timeline of Communication Neuroprostheses.

Reads `studies.yaml` (and auto-syncs `studies.json`), validates all 6 visual-
encoding dimensions and the 4-item `metrics` schema (`vocab_size`, `sentences`,
`wer`, `speed`), lays out cards via a two-pass measured-text solver with
automatic collision avoidance, verifies zero text/legend bounding-box overlaps,
and outputs both raster (`.png`, 200 DPI) and vector (`.pdf`, TrueType Type-42
embedded) figures.

Usage:
    python render_timeline.py
    python render_timeline.py --yaml studies.yaml --out communication_neuroprostheses_timeline --check-overlaps
"""
import argparse
import datetime as dt
import itertools
import json
import math
import os
import re
import sys
from typing import Any, Optional

os.environ.setdefault("SOURCE_DATE_EPOCH", "946684800")  # deterministic PDF

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
try:
    import yaml
except ImportError:
    yaml = None

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "pdf.fonttype": 42,
})

LANE_SPEECH, LANE_TYPE, LANE_HAND = "speech", "typing", "handwriting"

# Study-card & legend typography (pt). CARD_FS* also feed the interactive
# HTML card renderer via __CARD_FS*__ template placeholders. FS2 (the metric
# lines) sets the card width, so its ceiling is set by row capacity on the
# 31.0 x 22.5 in canvas with the stretched rows (speech 7+6, handwriting
# 2+1) and the metric text split over two lines (perf / vocab+cohort). All
# canvas annotation fonts below scale with the figure width so the
# fit-to-width HTML keeps its perceived size.
CARD_FS1 = 13.0     # card line 1: citation + task-instruction glyph (bold)
CARD_FS2 = 10.4     # card metric lines: descriptor + glyph + speed/WER, then vocab + cohort
LEG_FS = 11.0       # seven legend boxes: entry labels
LEG_TITLE_FS = 11.5 # seven legend boxes: box titles
# Timeline-canvas annotation sizes (pt), shared by the static figure and the
# interactive HTML exporter. Scale these together with the figure width.
YEAR_FS = 11.5      # year tick labels on the time axis
LANE_FS = 13.2      # bold lane names left of each track
LANE_TOTAL_FS = 11.5  # bold blue "n = ... unique participants" per lane
LANE_TOTAL_DY = 0.52  # its top edge sits this far below the lane track, under the
                      # lane name (static: va="top"; HTML: baseline = this + ascent)
X1_MARGIN = 0.25    # right edge (x1), in years past the latest marker. Cards
                    # pack towards their date from either side, so this is a
                    # cosmetic margin rather than a packing constraint. The
                    # figure is capped at 2027 (2027+ moves to a new figure),
                    # so x1 never sits left of 2027.15 and the year axis always
                    # ends on the 2027 tick -- with the current data the
                    # light-gray runway is gone entirely (axis_end = 2027.00).
                    # Chosen 2026-12-21 (was 0.85 since 2026-12-14): verified
                    # with a real render plus ~88k in-page filter subsets,
                    # zero pack fallbacks.
# Tier-2 row choice of layout(): when no row takes a card within 0.45 yr of
# its date, the card goes to the row with the smallest
#     |shift| + PACK_ROW_PENALTY * row distance
# instead of simply the nearest row, so the latest cards stop hanging far
# from their date when an outer row fits them much closer. A card moves
# one row farther out only if that buys at least this much less shift.
# Mirrored verbatim by the HTML edition's JS computeLayout().
PACK_ROW_PENALTY = 0.10

# Legend row geometry (2026-12-16, 7 boxes). The row is RIGHT-ALIGNED to
# LEG_ROW_END: the 7th box is nudged until its measured right edge sits there,
# then the equal-gap redistribution spreads the rest, so the fonts and label
# lengths decide the inter-legend gaps (today ~122 px at 200 DPI). This is
# decoupled from the top-row reservation: only the two TALL boxes (data
# availability, bottom 29.70 data units; electrode type, 30.07) can reach a
# top-row card (text tops ~29.86), and together they end at <= ~0.31 of the
# axes width for any LEG_ROW_END <= ~0.95, so the reservation below is a
# fixed, generous cover of them. Boxes 3-7 hang >= ~1 unit above the card
# tops and may overhang a top-row card freely.
LEG_ROW_END = 0.84
LEG_X_END_FRAC = 0.455
# Provisional anchor of the 7th legend box; once its width has been measured
# it is re-anchored so the row ends at LEG_ROW_END.
LEG7_ANCHOR = 0.519

# Only few-shot transfer for continuous decoding earns a cohort underline
# at the end of line B, keyed by the seventh legend box. The rule sits
# XSUB_GAP_PX below the two-line metric block; a card hanging above its track
# has its leader stop XSUB_STEM_GAP short of the card row so it clears the
# rule. The HTML edition reads the same values from GEOM.xsub.
XSUB_LW = 2.0         # rule thickness, pt
XSUB_GAP_PX = 7.0     # rule distance below the metric block, px at 200 DPI
XSUB_STEM_GAP = 0.10  # leader clearance above the rule, data units
XSUB_C = "#1a1a1a"
XSUB_LABEL = "underlined = Few-shot cross-subject generalization for continuous decoding"

# Starred-study criterion (2026-12-16 round; printed in-figure since
# 2026-11-13): \u2605 prefixes the citation of every study satisfying ALL of
# online (closed-loop) decoding, vocabulary > 71.4k word forms, decoding
# speed > 10 wpm, and WER < 12.8% -- currently Fan et al., 2023 (T5), Card et
# al., 2024 (T15), Jude et al., 2026a (T17/T18), Card et al., 2026 (T15),
# Pouratian et al., 2026 (V1/V2/V3), and Fogg et al., 2026 (T12/T15/T16/T17/
# T21/T22; speed = the 48-64 wpm closed-loop aggregates of its Table S1).
# The figures of merit are per participant in the sources, so the set is
# applied as-is: Jude et al., 2026a qualifies via both participants (T17
# 12.5%, T18 3.4%). Willett et al., 2021 misses on WER (25.1%), Nason-
# Tomaszewski et al., 2026 on WER (35.2%), Wairagkar et al., 2026 on speed
# (n/r).
STAR_IDS = {"fan2023", "card2024", "jude2026a", "card2026", "pouratian2026", "fogg2026"}
# Criterion key, shown as its own framed legend box on a second legend row
# (below the data-availability box, left-aligned with it) in both editions;
# the bottom-left footer note was retired into this box on 2026-12-17.
STAR_CRITERION = "Online, Vocab > 71.4k, Speed > 10 wpm, WER < 12.8%"

# Interactive-edition header (2026-11-16): this exact phrase of
# metadata.title gets a <u> underline in the HTML <h1> (the browser-tab
# <title> stays plain text). Update together with studies.yaml metadata.title.
TITLE_UNDERLINE = "Data Openness"

OPEN_C = {
    2: "#00A087",    # open data (NPG teal)
    1: "#c07f00",    # data on request (amber)
    0: "#cc3324",    # closed data (red)
    "P": "#7F7F7F",  # preprint (neutral gray)
    "R": "#7B3294",  # reanalysis on open data (purple)
}

ELECTRODE_MAP = {
    "ecog": "o",
    "utah": "s",
    "thin_film": "h",
    "microwire": "v",
}

AVAILABILITY_MAP = {
    "open": "open",
    "on_request": "partial",
    "partial": "partial",
    "closed": "closed",
    "preprint": "unknown",
    "unknown": "unknown",
    "reanalysis": "reanalysis",
}

TASK_GLYPH = {
    "inner": "\u25c6",          # ◆
    "intended": "\u25c7",       # ◇
    "both": "\u25c6/\u25c7",    # ◆/◇
}

OUTPUT_GLYPH = {
    "voice": "\u2b1f",          # ⬟
    "text": "\u2b20",           # ⬠
    "both": "\u2b1f/\u2b20",    # ⬟/⬠
}

# Evidence tiers (2026-11-30, synced from the sister review repo's Table 1
# grouping ruling): every studies.yaml entry carries an `evidence_tier` stating
# how the study's venue is citable. Peer-reviewed conference proceedings
# (NeurIPS, Interspeech, ICLR, UAI) count as peer-reviewed papers; only
# meeting abstracts go to the abstract tier; non-paper company /
# institutional releases go to the news tier. Strongest first.
EVIDENCE_TIERS = ("peer", "preprint", "abstract", "news")
TIER_HEADERS = {
    "peer": "Peer-reviewed papers",
    "preprint": "Preprints",
    "abstract": "Conference abstracts",
    "news": "News reports",
}


def date_to_year_fraction(date_str: str) -> float:
    """Convert an ISO calendar date string into a decimal year fraction.

    Parameters
    ----------
    date_str : str
        Calendar date formatted as ``YYYY-MM-DD``.

    Returns
    -------
    float
        Decimal year rounded to two decimal places (e.g., ``2021.36``).
    """
    d = dt.date.fromisoformat(str(date_str))
    doy = d.timetuple().tm_yday
    days_in_year = 366 if (d.year % 4 == 0 and (d.year % 100 != 0 or d.year % 400 == 0)) else 365
    return round(d.year + doy / days_in_year, 2)


def normalize_participant_id(token: str, aliases: dict[str, str]) -> str:
    """Strip speech-ability suffixes and resolve re-implant participant aliases.

    Parameters
    ----------
    token : str
        Raw participant token ending with ``▲`` (natural speech intact) or
        ``△`` (vocal paralysis), such as ``"T15△"`` or ``"B1r△"``.
    aliases : dict of str to str
        Mapping from re-implant participant IDs to canonical individual IDs
        (e.g., ``{"B1r": "B1"}``).

    Returns
    -------
    str
        Canonical participant identifier used for unique cohort deduplication.
    """
    raw = token.replace("\u25b2", "").replace("\u25b3", "").strip()
    return aliases.get(raw, raw)


def _load_yaml_or_json(path: str, sync_json: bool = True) -> dict:
    """Load a YAML primary file with auto-synced JSON mirror, or the JSON alone.

    Mirrors the historical studies.yaml/studies.json contract: when PyYAML is
    available and the ``.yaml``/``.yml`` primary exists, re-write the sibling
    ``.json`` after every load; otherwise read the ``.json`` directly.
    """
    if yaml is not None and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            doc = yaml.safe_load(f)
        if sync_json and path.endswith((".yaml", ".yml")):
            json_path = os.path.splitext(path)[0] + ".json"
            with open(json_path, "w", encoding="utf-8", newline="\n") as jf:
                json.dump(doc, jf, ensure_ascii=False, indent=2)
                jf.write("\n")
    else:
        json_path = (os.path.splitext(path)[0] + ".json"
                     if path.endswith((".yaml", ".yml")) else path)
        with open(json_path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    return doc


def load_participants(
    participants_path: str,
    study_records: list[dict[str, Any]],
    aliases: dict[str, str],
    lane_of_study: dict[str, str],
) -> list[dict[str, Any]]:
    """Load ``participants.yaml`` (or ``participants.json`` fallback) and validate
    it against the studies.yaml cohort facts.

    The file is the single source of truth for the Table 1 participant cohort
    (both the interactive HTML edition here and the sister review repo's
    thin-wrapper LaTeX emitter). Validation gates (fail fast on first error):

    1. Every pid is unique and every required field is present.
    2. ``speech`` is ``natural`` or ``paralysis`` and agrees with the ▲/△
       triangle suffix the pid carries in studies.yaml (after alias
       resolution). A pid never seen in studies.yaml, or seen with
       conflicting suffixes, is an error.
    3. The pid set is exactly the studies.yaml participant set (after alias
       resolution) -- a new study without a Table 1 row (or vice versa)
       fails the render.
    4. ``modality`` covers exactly the distinct lanes where the pid appears
       in studies.yaml (multiplicity and order are display choices tied to
       the implant lines; B1 carries ``[speech, speech]`` for two implants).
    5. ``home_use`` is either a single mapping (one spanning cell line) or a
       list of mappings, one per modality line (length must equal ``modality``);
       each entry's ``status`` is one of ``n_a``/``n_r``/``not_yet``/
       ``promising``/``hours`` and ``ref`` names an existing studies.yaml
       study id (``n_r`` = home-use status not reported -> italic n/r + cite).

    Each returned row also carries a derived ``tier``: the strongest
    ``evidence_tier`` among the studies.yaml studies reporting the
    participant (peer > preprint > abstract > news) -- the same rule as the
    sister review repo's Table 1 four-group grouping.
    """
    doc = _load_yaml_or_json(participants_path)
    rows = doc.get("participants")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{participants_path}: missing non-empty 'participants' list")

    pid_suffix: dict[str, str] = {}
    pid_lane_order: dict[str, list[str]] = {}
    pid_tier_rank: dict[str, int] = {}
    for rec in study_records:
        tier_rank = EVIDENCE_TIERS.index(rec["evidence_tier"])
        for raw in rec["participants"]:
            uid = normalize_participant_id(raw, aliases)
            suffix = raw[-1]
            if pid_suffix.setdefault(uid, suffix) != suffix:
                raise ValueError(
                    f"{uid}: conflicting speech-ability suffixes in studies.yaml"
                )
            if rec["lane"] not in pid_lane_order.setdefault(uid, []):
                pid_lane_order[uid].append(rec["lane"])
            if tier_rank < pid_tier_rank.get(uid, len(EVIDENCE_TIERS)):
                pid_tier_rank[uid] = tier_rank

    known_study_ids = {rec["id"] for rec in study_records}
    seen = set()
    out = []
    for row in rows:
        pid = str(row.get("pid", "")).strip()
        if not pid:
            raise ValueError("participants.yaml: row without 'pid'")
        if pid in seen:
            raise ValueError(f"participants.yaml: duplicate pid {pid!r}")
        seen.add(pid)
        missing = [k for k in ("speech", "institute", "etiology", "electrode_display",
                                "ch_impl", "ch_dec", "side", "modality", "interval",
                                "implanted", "home_use") if k not in row]
        if missing:
            raise ValueError(f"participants.yaml {pid}: missing fields {missing}")

        speech = row["speech"]
        if speech not in ("natural", "paralysis"):
            raise ValueError(f"participants.yaml {pid}: invalid speech {speech!r}")

        expected_suffix = "\u25b2" if speech == "natural" else "\u25b3"
        if pid not in pid_suffix:
            raise ValueError(
                f"participants.yaml {pid}: not found among studies.yaml participants"
            )
        if pid_suffix[pid] != expected_suffix:
            raise ValueError(
                f"participants.yaml {pid}: speech {speech!r} contradicts the "
                f"{pid_suffix[pid]!r} suffix in studies.yaml"
            )

        modality = row["modality"]
        if not isinstance(modality, list) or not modality:
            raise ValueError(f"participants.yaml {pid}: 'modality' must be a non-empty list")
        if set(modality) != set(pid_lane_order.get(pid, [])):
            raise ValueError(
                f"participants.yaml {pid}: modality lanes {sorted(set(modality))} != "
                f"studies.yaml lane usage {sorted(set(pid_lane_order.get(pid, [])))} "
                f"(multiplicity is a display choice tied to the ch_impl lines)"
            )

        home = row["home_use"]
        homes = home if isinstance(home, list) else [home]
        for h in homes:
            if not isinstance(h, dict) or "status" not in h:
                raise ValueError(f"participants.yaml {pid}: each home_use entry needs 'status'")
            if h["status"] not in ("n_a", "n_r", "not_yet", "promising", "hours"):
                raise ValueError(f"participants.yaml {pid}: invalid home_use.status {h['status']!r}")
            ref = h.get("ref")
            if ref is not None and ref not in known_study_ids:
                raise ValueError(f"participants.yaml {pid}: home_use.ref {ref!r} is not a studies.yaml id")
        if isinstance(home, list) and len(home) != len(modality):
            raise ValueError(
                f"participants.yaml {pid}: home_use list ({len(home)} lines) must "
                f"match the modality lines ({len(modality)}); use the single-map "
                f"form for one spanning line"
            )

        out.append({
            "pid": pid,
            "tier": EVIDENCE_TIERS[pid_tier_rank[pid]],
            "coined": bool(row.get("coined", False)),
            "speech": speech,
            "speech_note": str(row["speech_note"]) if row.get("speech_note") else "",
            "institute": str(row["institute"]),
            "etiology": str(row["etiology"]),
            "electrode_display": str(row["electrode_display"]),
            "ch_impl": row["ch_impl"],
            "ch_dec": row["ch_dec"],
            "side": str(row["side"]),
            "modality": list(modality),
            "interval": row["interval"],
            "implanted": row["implanted"],
            "home_use": [{"status": h["status"], "ref": h.get("ref"),
                          "text": str(h.get("text", ""))} for h in homes],
        })

    missing_rows = sorted(set(pid_suffix) - seen)
    if missing_rows:
        raise ValueError(
            f"participants.yaml is missing Table 1 rows for studies.yaml "
            f"participants: {missing_rows}"
        )
    return out


def load_studies(
    yaml_path: str, sync_json: bool = True
) -> tuple[list[tuple[str, float, str, str, str, str, str]], dict[str, Any]]:
    """Parse ``studies.yaml`` (or fallback ``studies.json``) and compute cohort totals.

    Parameters
    ----------
    yaml_path : str
        Path to the primary ``studies.yaml`` dataset (or ``studies.json`` fallback).
    sync_json : bool, default=True
        If ``True`` and PyYAML is available, automatically write a synchronized
        ``studies.json`` mirror alongside ``yaml_path``.

    Returns
    -------
    items : list of tuple
        Seven-tuples ``(name_line, xm, shape, opn, metric_line, lane, mode)``
        consumed by the two-pass layout solver.
    counts_summary : dict of str to Any
        Cohort summary and structured study records containing ``lane_totals``,
        ``total_unique``, ``study_records``, and ``metadata``.

    Raises
    ------
    ValueError
        If any entry violates the six orthogonal visual-encoding enums, participant
        triangle suffix convention, the ``cross_subject`` rule, or the required
        four-item ``metrics`` schema.
    """
    if yaml is not None and os.path.exists(yaml_path):
        doc = _load_yaml_or_json(yaml_path, sync_json)
    else:
        json_path = (os.path.splitext(yaml_path)[0] + ".json"
                     if yaml_path.endswith((".yaml", ".yml")) else yaml_path)
        with open(json_path, "r", encoding="utf-8") as f:
            doc = json.load(f)

    meta = doc.get("metadata", {})
    # participant_aliases is a participant-domain fact. Since 2026-11-27 it
    # lives in participants.yaml; studies.yaml metadata keeps working during
    # (and after) the migration.
    participants_meta = {}
    participants_yaml_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)),
                                          "participants.yaml")
    if yaml is not None and os.path.exists(participants_yaml_path):
        participants_meta = _load_yaml_or_json(participants_yaml_path, sync_json).get("metadata", {})
    elif os.path.exists(os.path.splitext(participants_yaml_path)[0] + ".json"):
        with open(os.path.splitext(participants_yaml_path)[0] + ".json", "r", encoding="utf-8") as f:
            participants_meta = json.load(f).get("metadata", {})
    aliases = {**meta.get("participant_aliases", {}), **participants_meta.get("participant_aliases", {})}
    if not aliases:
        aliases = {"B1r": "B1"}

    items = []
    study_records = []
    lane_sets = {LANE_SPEECH: set(), LANE_TYPE: set(), LANE_HAND: set()}
    all_participants = set()

    required_metric_keys = ("vocab_size", "sentences", "wer", "speed")

    for idx, entry in enumerate(doc["studies"]):
        cit = entry["citation"].strip()
        task_k = entry["task_instruction"]
        if task_k not in TASK_GLYPH:
            raise ValueError(f"{entry['id']}: invalid task_instruction {task_k!r}")
        name_line = f"{cit} {TASK_GLYPH[task_k]}"
        if entry["id"] in STAR_IDS:
            name_line = "\u2605 " + name_line

        xm = float(entry.get("year_fraction") or date_to_year_fraction(entry["date"]))
        elec_k = entry["electrode"]
        if elec_k not in ELECTRODE_MAP:
            raise ValueError(f"{entry['id']}: invalid electrode {elec_k!r}")
        shape = ELECTRODE_MAP[elec_k]

        avail_k = entry["data_availability"]
        if avail_k not in AVAILABILITY_MAP:
            raise ValueError(f"{entry['id']}: invalid data_availability {avail_k!r}")
        opn = AVAILABILITY_MAP[avail_k]

        out_k = entry["decoded_output"]
        if out_k not in OUTPUT_GLYPH:
            raise ValueError(f"{entry['id']}: invalid decoded_output {out_k!r}")
        out_glyph = OUTPUT_GLYPH[out_k]

        parts = entry["participants"]
        for p in parts:
            if not (p.endswith("\u25b2") or p.endswith("\u25b3")):
                raise ValueError(
                    f"{entry['id']}: participant {p!r} must end with ▲ (natural speech) or △ (vocal paralysis)"
                )
        n_count = entry.get("n_override", len(parts))
        part_str = "/".join(parts)
        sep = entry.get("sep_after_output", ", ")
        desc = entry["descriptor"].strip()

        # Model scope: one model shared by at least two listed participants.
        cross = entry.get("cross_subject", False)
        if not isinstance(cross, bool):
            raise ValueError(
                f"{entry['id']}: cross_subject must be true or false, got {cross!r}"
            )
        if cross and len(parts) < 2:
            raise ValueError(
                f"{entry['id']}: cross_subject needs at least two participants"
            )

        few_shot = entry.get("few_shot_cross_subject", False)
        if not isinstance(few_shot, bool) or (few_shot and not cross):
            raise ValueError(
                f"{entry['id']}: few_shot_cross_subject must be boolean and requires cross_subject when true"
            )

        # Open-data table (interactive HTML): public deposit size, decimal GB.
        data_gb = entry.get("data_gb")
        if data_gb is not None:
            data_gb = float(data_gb)

        m_obj = entry["metrics"]
        if isinstance(m_obj, dict):
            missing = [k for k in required_metric_keys if k not in m_obj]
            if missing:
                raise ValueError(f"{entry['id']}: metrics missing keys {missing}")
            vocab_s = str(m_obj["vocab_size"]).strip()
            wer_s = str(m_obj["wer"]).strip()
            speed_s = str(m_obj["speed"]).strip()
            perf_fields = ([speed_s] if speed_s.lower() != "n/r" else []) + [wer_s]
            metric_line = (
                f"{desc} {out_glyph}{sep}{', '.join(perf_fields)}\n"
                f"{vocab_s} (n={n_count}, {part_str})"
            )
        else:
            metrics_str = str(m_obj).strip()
            metric_line = f"{desc} {out_glyph}{sep}{metrics_str} (n={n_count}, {part_str})"

        lane = entry["lane"]
        if lane not in lane_sets:
            raise ValueError(f"{entry['id']}: invalid lane {lane!r}")
        mode = entry["decoding_mode"]
        if mode not in ("online", "offline"):
            raise ValueError(f"{entry['id']}: invalid decoding_mode {mode!r}")

        tier_k = entry.get("evidence_tier")
        if tier_k not in EVIDENCE_TIERS:
            raise ValueError(
                f"{entry['id']}: invalid evidence_tier {tier_k!r} "
                f"(expected one of {', '.join(EVIDENCE_TIERS)})"
            )

        unique_pids = []
        for p in parts:
            uid = normalize_participant_id(p, aliases)
            lane_sets[lane].add(uid)
            all_participants.add(uid)
            if uid not in unique_pids:
                unique_pids.append(uid)

        speech_abilities = []
        if any(p.endswith("\u25b2") for p in parts):
            speech_abilities.append("intact")
        if any(p.endswith("\u25b3") for p in parts):
            speech_abilities.append("paralysis")

        items.append((name_line, xm, shape, opn, metric_line, lane, mode))
        study_records.append({
            "idx": idx,
            "id": entry["id"],
            "citation": cit,
            "date": str(entry["date"]),
            "xm": xm,
            "evidence_tier": tier_k,
            "name_line": name_line,
            "metric_line": metric_line,
            "descriptor": desc,
            "lane": lane,
            "electrode": elec_k,
            "shape": shape,
            "data_availability": avail_k,
            "opn": opn,
            "decoding_mode": mode,
            "task_instruction": task_k,
            "decoded_output": out_k,
            "cross_subject": cross,
            "few_shot_cross_subject": few_shot,
            "speech_abilities": speech_abilities,
            "participants": list(parts),
            "unique_pids": unique_pids,
            "n_count": n_count,
            "metrics": dict(m_obj) if isinstance(m_obj, dict) else {"raw": str(m_obj)},
            "doi": str(entry.get("doi", "")).strip(),
            "data_doi": str(entry.get("data_doi", "")).strip(),
            "data_url": str(entry.get("data_url", "")).strip(),
            "url": str(entry.get("url", "")).strip(),
            "data_gb": data_gb,
        })

    # "Open Data" table rows beyond Fig. 1 (interactive HTML): open releases
    # outside the timeline that still benefit communication neuroprostheses.
    # Mirrors the studies.yaml `open_datasets` section; validated fail-fast.
    open_datasets = []
    for row in doc.get("open_datasets") or []:
        rid = str(row.get("id") or row.get("citation") or "<unnamed>")
        required = ("group", "citation", "modality", "etiology", "pids", "n",
                    "speed", "wer", "vocab", "gb", "link_label", "link")
        missing = [k for k in required if k not in row]
        if missing:
            raise ValueError(f"open_datasets {rid}: missing keys {missing}")
        if row["group"] not in ("bg", "xsubj"):
            raise ValueError(
                f"open_datasets {rid}: invalid group {row['group']!r} (expected bg | xsubj)")
        if row["gb"] is not None:
            row = {**row, "gb": float(row["gb"])}
        open_datasets.append(row)

    # Table 2 (interactive HTML, directly below Figure 2): lexical coverage,
    # decoding graph units (T, L, G), word lengths, and sentence sources across
    # the 8 large-vocabulary or open-ended open-data studies (11 splits).
    study_ids = {r["id"] for r in study_records}
    lexical_coverage = []
    for row in doc.get("lexical_coverage") or []:
        rid = f"{row.get('study_id', '<unnamed>')}/{row.get('pid', '?')}"
        required = ("study_id", "citation", "pid", "token_t", "released_words",
                    "released_unique", "public_lexicon", "phonemes_per_word",
                    "chars_per_word", "sentence_sources")
        missing = [k for k in required if k not in row]
        if missing:
            raise ValueError(f"lexical_coverage {rid}: missing keys {missing}")
        if row["study_id"] not in study_ids:
            raise ValueError(
                f"lexical_coverage {rid}: unknown study_id {row['study_id']!r}")
        lexical_coverage.append(dict(row))

    counts_summary = {
        "lane_totals": {
            lane: f"n = {len(lane_sets[lane])} unique participants"
            for lane in (LANE_SPEECH, LANE_TYPE, LANE_HAND)
        },
        "total_unique": len(all_participants),
        "aliases": aliases,
        "study_records": study_records,
        "open_datasets": open_datasets,
        "lexical_coverage": lexical_coverage,
        "metadata": meta,
    }
    return items, counts_summary

def check_figure_overlaps(fig: Figure) -> list[tuple[str, str, float]]:
    """Inspect all text and legend artists in ``fig`` for bounding-box collisions.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Rendered Matplotlib figure whose text and legend patches will be checked
        in display pixel coordinates.

    Returns
    -------
    list of tuple of (str, str, float)
        List of colliding pairs ``(label_1, label_2, overlap_percent_of_smaller)``
        whose pixel bounding boxes intersect by more than 1 px in both x and y.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = []
    for ax in fig.axes:
        for t in ax.texts:
            if t.get_text().strip():
                texts.append(t)
        if ax.axison:
            for t in ax.get_xticklabels() + ax.get_yticklabels():
                if t.get_text().strip():
                    texts.append(t)
        # every legend on the axes, including the ones pinned with add_artist()
        # (ax.get_legend() only returns the last one created)
        for leg in (a for a in ax.artists if isinstance(a, Legend)):
            for t in leg.get_texts():
                if t.get_text().strip():
                    texts.append(t)
            for p in leg.get_patches():
                texts.append(p)
    bad = []
    for t1, t2 in itertools.combinations(texts, 2):
        try:
            b1, b2 = t1.get_window_extent(r), t2.get_window_extent(r)
        except Exception:
            continue
        if b1.overlaps(b2):
            ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ix > 1 and iy > 1:
                area = ix * iy
                small = min(b1.width * b1.height, b2.width * b2.height)
                s1 = getattr(t1, "get_text", lambda: "<patch>")()[:26].replace("\n", "/")
                s2 = getattr(t2, "get_text", lambda: "<patch>")()[:26].replace("\n", "/")
                bad.append((s1, s2, round(100 * area / max(small, 1), 1)))
    return bad


def render_timeline(
    yaml_path: str = "studies.yaml",
    out_stem: str = "communication_neuroprostheses_timeline",
    verify_overlaps: bool = True,
) -> tuple[int, dict[str, Any]]:
    """Render the static PNG/PDF timeline figures and the interactive HTML edition.

    Enforces all five verification gates (output-glyph/listener consistency,
    task-instruction diamond presence, green-on-track placement and marker spacing,
    equalized seven-legend row gaps, and zero pairwise bounding-box overlaps) before
    writing ``<out_stem>.png``, ``<out_stem>.pdf``, and ``<out_stem>.html``.

    Parameters
    ----------
    yaml_path : str, default="studies.yaml"
        Path to the input YAML or JSON dataset.
    out_stem : str, default="communication_neuroprostheses_timeline"
        Output path stem (without extension) for generated ``.png``, ``.pdf``,
        and ``.html`` artifacts.
    verify_overlaps : bool, default=True
        Whether to run the pairwise pixel bounding-box overlap gate before saving.

    Returns
    -------
    n_cards : int
        Total number of study cards rendered.
    counts_summary : dict of str to Any
        Cohort accounting summary dictionary returned by :func:`load_studies`.

    Raises
    ------
    AssertionError
        If any visual invariant gate or card-packing constraint fails.
    RuntimeError
        If ``verify_overlaps`` is ``True`` and any two text/legend bounding boxes
        overlap by more than 1 px.
    """
    items, counts_summary = load_studies(yaml_path)

    # Participant-domain single source (Table 1): load + cross-validate
    # participants.yaml against the studies cohort facts, then expose the
    # rows for the interactive HTML edition.
    participants_path = os.path.join(
        os.path.dirname(os.path.abspath(yaml_path)), "participants.yaml"
    )
    study_records = counts_summary["study_records"]
    lane_of_study = {rec["id"]: rec["lane"] for rec in study_records}
    cohort_rows = load_participants(
        participants_path,
        study_records,
        counts_summary["aliases"],
        lane_of_study,
    )
    counts_summary["cohort_rows"] = cohort_rows

    # Gate 1: every card carries a pentagon on the metric block and none on line 1;
    # every "listener" card is voice-marked.
    _metrics = [it[4] for it in items]
    assert all(("\u2b1f" in t) or ("\u2b20" in t) for t in _metrics)
    assert not any(("\u2b1f" in it[0]) or ("\u2b20" in it[0]) for it in items)
    _voice = {it[0] for it in items if "\u2b1f" in it[4]}
    _listeners = {it[0] for it in items if "listener" in it[4]}
    assert _listeners <= _voice, (_listeners, _voice)

    # Gate 2: every citation carries a task-instruction diamond.
    _cites = [it[0] for it in items]
    assert all(("\u25c6" in t) or ("\u25c7" in t) for it in items for t in (it[0],))

    oc = {
        "open": OPEN_C[2],
        "partial": OPEN_C[1],
        "closed": OPEN_C[0],
        "unknown": OPEN_C["P"],
        "reanalysis": OPEN_C["R"],
    }

    # Vertical layout is stretched (fig height 22.5 in for a 37.10-unit y-span)
    # so the speech lane keeps its 7-above/6-below row pitch while every card
    # carries a two-line metric block; the typing and handwriting tracks sit
    # 0.45/0.53 units lower than the pre-split layout so the three lanes'
    # label bands clear each other, and the year axis drops below the
    # handwriting cards. x1 sits X1_MARGIN past the last marker: cards pack
    # towards their date from either side, so the right edge follows the
    # latest paper instead of stretching with a rightward shift buffer.
    Y0, Y1 = -5.00, 32.10
    fig, ax = plt.subplots(figsize=(31.0, 22.5))
    max_xm = max(it[1] for it in items)
    max_yr_tick = max(2028, int(max_xm) + 2)
    vis_end = max(2027.10, (max_yr_tick - 1) + 0.10)
    x0 = 2020.85
    # The drawn time axis -- year axis, lane tracks, footer note -- starts
    # exactly on the 2021 tick; x0 only reserves the strip left of it that
    # holds the lane names.
    axis_x0 = 2021.0
    # Cap the drawn axis and lane tracks at the 2027 tick (2027+ moves to a
    # new figure); x1 only adds the 0.15 right xlim padding past axis_end.
    axis_end = max(float(int(vis_end)), max_xm)
    x1 = axis_end + 0.15
    # Top-row speech cards keep left of this: it covers the tall legend boxes
    # (see LEG_X_END_FRAC above); the legend ROW itself ends far right of it.
    LEG_X_END = x0 + LEG_X_END_FRAC * (x1 - x0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(Y0, Y1)
    ax.axis("off")

    yax = -3.50
    # Year axis: starts exactly on the 2021 tick and ends on the 2027 tick
    # (axis_end == axis_dark_end == 2027.0 for all 2021-2026 studies).
    axis_dark_end = min(float(int(vis_end)), axis_end)
    ax.plot([axis_x0, axis_dark_end], [yax, yax], color="#3a3a3a", lw=1.2, zorder=3)
    if axis_end > axis_dark_end + 1e-9:
        ax.plot([axis_dark_end, axis_end], [yax, yax],
                color="#b8b8b8", lw=1.2, zorder=3)
    for yr in range(int(axis_x0), int(axis_end) + 1):
        c = "#3a3a3a" if yr <= axis_dark_end else "#9aa3af"
        ax.plot([yr, yr], [yax, yax - 0.15], color=c, lw=1.2, zorder=3)
        ax.text(yr, -4.13, str(yr), ha="center", va="center",
                fontsize=YEAR_FS, color=c)

    TRACKS = {LANE_SPEECH: 18.28, LANE_TYPE: 5.75, LANE_HAND: -0.85}
    for lane, ty in TRACKS.items():
        # tracks end on the 2027 tick together with the year axis
        # (2026-12-21): x1 is now only the xlim right edge
        ax.hlines(ty, axis_x0, axis_end, color="#d3d3d3", lw=1.3, zorder=1)
        ax.text(x0 - 0.18, ty, lane.capitalize(), ha="right", va="center",
                fontsize=LANE_FS, fontweight="bold", color="#404040")

    ROWS = {
        LANE_SPEECH: {"above": [19.83, 21.33, 22.83, 24.33, 25.83, 27.33, 28.83],
                      "below": [16.87, 15.42, 13.97, 12.52, 11.07, 9.62]},
        LANE_TYPE:   {"above": [7.15],       "below": [4.35]},
        LANE_HAND:   {"above": [0.29, 1.82], "below": [-1.99]},
    }
    # Packing span matches the drawn span exactly: PADX_L sits on the 2021
    # tick, PADX_R on the 2027 tick (axis_end), so no card ink passes either
    # end of the drawn axis.
    GAP, PADX_L, PADX_R, MAXSHIFT = 0.13, x0 + 0.15, axis_end, 2.05

    SIDE, MARK = {}, {}
    counts = {lane: 0 for lane in ROWS}
    for lane in (LANE_HAND, LANE_TYPE, LANE_SPEECH):
        idxs = sorted((i for i, it in enumerate(items) if it[5] == lane),
                      key=lambda i: items[i][1])
        for i in idxs:
            if lane == LANE_SPEECH:
                side = "below" if counts[lane] % 2 == 0 else "above"
            elif lane == LANE_HAND and counts[lane] >= 2:
                side = "above" if counts[lane] % 2 == 0 else "below"
            else:
                side = "below"
            counts[lane] += 1
            SIDE[i] = side

    def resolve_marks(
        out: list[tuple[int, str, float, float, float, str, str, str, str]]
    ) -> dict[int, tuple[float, float]]:
        """Assign vertical track coordinates to every study marker and enforce Gate 3.

        Parameters
        ----------
        out : list of tuple
            Packed card tuples ``(i, name, xm, cx, y, s, shape, opn, metric)``.

        Returns
        -------
        dict of int to tuple of (float, float)
            Mapping from study index ``i`` to marker data coordinates ``(xm, my)``.
        """
        MARK.clear()
        for (i, name, xm, cx, y, s, shape, opn, metric) in out:
            lane = items[i][5]
            ty = TRACKS[lane]
            if opn == "open":
                MARK[i] = (xm, ty)
            else:
                lvl, sgn = 0.52, (1.0 if s == "above" else -1.0)
                while any(abs(xm - mx) < 0.045 and
                          abs(ty + sgn * lvl - my) < 1e-9
                          for (mx, my) in MARK.values()):
                    lvl += 0.52
                MARK[i] = (xm, ty + sgn * lvl)
        for i, it in enumerate(items):
            on_track = abs(MARK[i][1] - TRACKS[it[5]]) < 1e-9
            assert (it[3] == "open") == on_track, it[0]
        for lane in TRACKS:
            per_level: dict[float, list[tuple[float, float]]] = {}
            for i, it in enumerate(items):
                if it[5] != lane:
                    continue
                level = round(MARK[i][1], 6)
                for (mx, _my) in per_level.setdefault(level, []):
                    assert abs(mx - MARK[i][0]) >= 0.045, (it[0], lane)
                per_level[level].append(MARK[i])
        return MARK

    def pack(
        placed: list[tuple[float, float]], xm: float, hw: float, cap: float,
        left: bool = False,
    ) -> Optional[float]:
        """Find a collision-free horizontal center ``cx`` for a card on a single row.

        The card starts centred on its date and slides away from it -- rightwards,
        or leftwards with ``left=True`` -- jumping over every placed card that
        overlaps it and landing ``GAP`` clear of the one it last jumped.

        Parameters
        ----------
        placed : list of tuple of (float, float)
            Already-placed ``(center_x, half_width)`` intervals on the candidate row.
        xm : float
            Study anchor time in decimal year units.
        hw : float
            Half-width of the candidate card in decimal year units.
        cap : float
            Maximum allowed shift ``abs(cx - xm)`` in decimal year units.
        left : bool, default=False
            Slide towards earlier years instead of later ones.

        Returns
        -------
        float or None
            Packed horizontal center ``cx`` if feasible, otherwise ``None``.
        """
        cx = min(xm, PADX_R - hw) if left else max(xm, PADX_L + hw)
        for pcx, phw in sorted(placed, reverse=left):
            if left:
                clash = (pcx + phw > cx - hw - 1e-9
                         and cx + hw > pcx - phw - GAP)
            else:
                clash = (pcx - phw < cx + hw + 1e-9
                         and cx - hw < pcx + phw + GAP)
            if clash:
                cx = pcx - phw - hw - GAP if left else pcx + phw + hw + GAP
        if abs(cx - xm) > cap:
            return None
        if left:
            return None if cx - hw < PADX_L else cx
        return None if cx + hw > PADX_R else cx

    def layout(
        hws: list[float],
    ) -> list[tuple[int, str, float, float, float, str, str, str, str]]:
        """Pack all study cards into ``ROWS`` without horizontal overlap.

        Parameters
        ----------
        hws : list of float
            Card half-widths in decimal year units for each study in ``items``.

        Returns
        -------
        list of tuple
            Packed card descriptors ``(i, name, xm, cx, y, side, shape, opn, metric)``,
            in ``items`` order.
        """
        out = []
        placed = {lane: {y: [] for ys in ROWS[lane].values() for y in ys}
                  for lane in ROWS}
        TOP_ROW = ROWS[LANE_SPEECH]["above"][-1]
        placed[LANE_SPEECH][TOP_ROW].append(
            (0.5 * (x0 + LEG_X_END - GAP), 0.5 * (LEG_X_END - GAP - x0)))
        # Newest cards first (ties keep list order): the crowded recent end
        # claims the rows nearest the track and the sparse older cards fill
        # in around them.
        for i in sorted(range(len(items)), key=lambda j: -items[j][1]):
            name, xm, shape, opn, metric, lane, _mode = items[i]
            got = None
            sides = ((SIDE[i],) if lane == LANE_SPEECH
                     else (SIDE[i], "above" if SIDE[i] == "below" else "below"))
            # Each tier tries every row of a side rightwards before any row
            # leftwards, so a card hangs left of its date only when no row
            # takes it on the right.
            # Tier 1: the nearest row that takes the card within 0.45 yr of
            # its date (preferred side first, then the opposite side).
            for s in sides:
                for left in (False, True):
                    for y in ROWS[lane][s]:
                        cx = pack(placed[lane][y], xm, hws[i], 0.45, left)
                        if cx is not None and not (
                                y == TOP_ROW and cx - hws[i] < LEG_X_END - 1e-9):
                            got = (cx, y, s)
                            break
                    if got:
                        break
                if got:
                    break
            # Tier 2: no such row -> on the first side and direction that
            # still fits the card at all, the row with the smallest cost
            # (ties: nearest row).
            if got is None:
                for s in sides:
                    for left in (False, True):
                        best = None
                        for row_i, y in enumerate(ROWS[lane][s]):
                            cx = pack(placed[lane][y], xm, hws[i], MAXSHIFT, left)
                            if cx is None or (
                                    y == TOP_ROW and cx - hws[i] < LEG_X_END - 1e-9):
                                continue
                            cost = abs(cx - xm) + PACK_ROW_PENALTY * row_i
                            if best is None or cost < best[0] - 1e-9:
                                best = (cost, cx, y)
                        if best is not None:
                            got = (best[1], best[2], s)
                            break
                    if got:
                        break
            assert got is not None, (
                f"Could not pack card {name!r}; increase x1 or add a label row in ROWS."
            )
            cx, y, s = got
            placed[lane][y].append((cx, hws[i]))
            out.append((i, name, xm, cx, y, s, shape, opn, metric))
        # Pass 2 pairs the measured widths with cards by position, so hand the
        # cards back in ``items`` order even though they were packed newest-first.
        out.sort(key=lambda entry: entry[0])
        return out

    # Cards that carry the cross-subject rule under their cohort text.
    XSUB_IDX = {rec["idx"] for rec in study_records if rec.get("few_shot_cross_subject")}

    def draw(
        out: list[tuple[int, str, float, float, float, str, str, str, str]]
    ) -> tuple[list[Any], list[Any]]:
        """Render orthogonal leader lines and two-line study text cards onto ``ax``.

        Parameters
        ----------
        out : list of tuple
            Packed card descriptors produced by ``layout()``.

        Returns
        -------
        leads : list of matplotlib.lines.Line2D
            Leader-line artists added to ``ax``.
        texts : list of matplotlib.text.Text
            Two-line card text artists added to ``ax``.
        """
        leads, texts = [], []
        stem_x = {}
        by_lane_side = {}
        for entry in out:
            i, _n, xm, _cx, _y, side, *_ = entry
            by_lane_side.setdefault((items[i][5], side), []).append((xm, i))
        for (_lane, _side), lst in by_lane_side.items():
            lst.sort()
            k = 0
            while k < len(lst):
                grp = [lst[k]]
                while k + 1 < len(lst) and abs(lst[k + 1][0] - lst[k][0]) < 0.045:
                    k += 1
                    grp.append(lst[k])
                if len(grp) == 1:
                    stem_x[grp[0][1]] = grp[0][0]
                else:
                    n_g = len(grp)
                    for idx_g, (xm_g, i_g) in enumerate(grp):
                        off = (idx_g - 0.5 * (n_g - 1)) * 0.022
                        stem_x[i_g] = xm_g + off
                k += 1

        row_rails = {}
        for i, name, xm, cx, y, side, shape, opn, metric in out:
            lane = items[i][5]
            my = MARK[i][1]
            sgn = 1.0 if side == "above" else -1.0
            xs = stem_x.get(i, xm)
            y_start = my + sgn * 0.17
            # The leader rises to the card row -- except under a cross-subject
            # card hanging above its track, where it stops short of the rule.
            y_end = y - (XSUB_STEM_GAP if (i in XSUB_IDX and side == "above") else 0.0)
            if abs(cx - xs) > 0.02:
                x_lo, x_hi = min(xs, cx), max(xs, cx)
                prev_rails = row_rails.setdefault((lane, side, y), [])
                used_lvls = {lvl for (plo, phi, lvl) in prev_rails
                             if not (x_hi < plo - 0.04 or x_lo > phi + 0.04)}
                # A cross-subject card hanging above its track carries the rule
                # 0.05 units below its row: start its rail one level lower so
                # the horizontal line skims past the rule, not through it.
                rail_lvl = 1 if (i in XSUB_IDX and side == "above") else 0
                while rail_lvl in used_lvls:
                    rail_lvl += 1
                prev_rails.append((x_lo, x_hi, rail_lvl))
                y_rail = y - sgn * (0.22 * rail_lvl)
                if abs(xs - xm) > 1e-4:
                    leads.append(ax.plot([xm, xs, xs], [y_start, y_start + sgn * 0.10, y_rail],
                                         color="#b8b8b8", lw=0.8, zorder=2)[0])
                else:
                    leads.append(ax.plot([xs, xs], [y_start, y_rail],
                                         color="#b8b8b8", lw=0.8, zorder=2)[0])
                leads.append(ax.plot([xs, cx], [y_rail, y_rail],
                                     color="#b8b8b8", lw=0.8, zorder=2)[0])
                if rail_lvl > 0:
                    leads.append(ax.plot([cx, cx], [y_rail, y_end],
                                         color="#b8b8b8", lw=0.8, zorder=2)[0])
            else:
                leads.append(ax.plot([xm, cx], [y_start, y_end],
                                     color="#b8b8b8", lw=0.8, zorder=2)[0])
            name_dy, met_dy = ((0.88, 0.30) if side == "above"
                               else (-0.30, -0.88))
            texts.append(ax.text(cx, y + name_dy, name, ha="center",
                                 va="center", fontsize=CARD_FS1,
                                 fontweight="bold", color="#1a1a1a", zorder=5))
            texts.append(ax.text(cx, y + met_dy, metric, ha="center",
                                 va="center", fontsize=CARD_FS2, color="#555555",
                                 zorder=5))
        return leads, texts

    # Pass 1: estimated widths -> Pass 2: measured renderer widths. The
    # estimate keys off the longest single line (name, metric line A or B):
    # about 11.2 px per character plus 2 x 43 px of padding at 200 DPI,
    # converted to years with the pass-1 axes scale (before tight_layout).
    px_per_year = ax.get_window_extent().width / (x1 - x0)
    hws = [(0.5 * 11.2 * max([len(n)] + [len(p) for p in m.split("\n")]) + 43.0)
           / px_per_year
           for (n, _, _, _, m, _, _) in items]
    out1 = layout(hws)
    resolve_marks(out1)
    leads, texts = draw(out1)
    fig.canvas.draw()
    inv = ax.transData.inverted()
    renderer = fig.canvas.get_renderer()
    h_true = list(hws)
    for i in range(len(items)):
        wpx = max(texts[2 * i].get_window_extent(renderer).width,
                  texts[2 * i + 1].get_window_extent(renderer).width)
        p0 = inv.transform((0, 0))
        p1 = inv.transform((wpx, 0))
        # Rounded to the 5-decimal value shipped to the HTML edition
        # (``rec["hw"]``) so the JS packer and this layout see identical widths.
        h_true[i] = round(abs(p1[0] - p0[0]) / 2.0 + 0.06, 5)
    for a in leads + texts:
        a.remove()
    out = layout(h_true)
    resolve_marks(out)

    for i, (_, xm, shape, opn, _, lane, mode) in enumerate(items):
        if mode == "online":
            ax.plot([MARK[i][0]], [MARK[i][1]], marker=shape, ms=11.5,
                    markerfacecolor=oc[opn], markeredgecolor="white",
                    markeredgewidth=1.2, zorder=4, linestyle="")
        else:
            ax.plot([MARK[i][0]], [MARK[i][1]], marker=shape, ms=8.3,
                    markerfacecolor="white", markeredgecolor=oc[opn],
                    markeredgewidth=2.0, zorder=4, linestyle="")

    # The card texts are kept: the cross-subject rules are placed against their
    # measured extents once the axes has its final size (after tight_layout).
    _, texts = draw(out)

    h1 = [Line2D([], [], marker="o", ls="", color=oc[k],
                 markeredgecolor="white", markersize=10, label=lab)
          for k, lab in [("open", "open data"),
                         ("partial", "data on request"),
                         ("closed", "closed data"),
                         ("unknown", "preprint"),
                         ("reanalysis", "reanalysis on open data")]]
    h2 = [Line2D([], [], marker="o", ls="", markerfacecolor="#7F7F7F",
                 markeredgecolor="white", markeredgewidth=1.0,
                 markersize=10, label="online"),
          Line2D([], [], marker="o", ls="", markerfacecolor="white",
                 markeredgecolor="#7F7F7F", markeredgewidth=1.8,
                 markersize=7.2, label="offline")]
    h3 = [Line2D([], [], marker=m, ls="", color="#7F7F7F",
                 markeredgecolor="white", markersize=10, label=lab)
          for m, lab in [("o", "ECoG"), ("s", "Utah array"),
                         ("h", "flexible polymer intracortical probe"),
                         ("v", "microwire array")]]
    leg1 = ax.legend(handles=h1, loc="upper left", bbox_to_anchor=(0.002, 1.0),
                     title="data availability", fontsize=LEG_FS, title_fontsize=LEG_TITLE_FS,
                     frameon=True, framealpha=0.95, edgecolor="#cccccc",
                     borderpad=0.5, labelspacing=0.45)
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=h2, loc="upper left", bbox_to_anchor=(0.080, 1.0),
                     title="decoding mode", fontsize=LEG_FS,
                     title_fontsize=LEG_TITLE_FS, frameon=True, framealpha=0.95,
                     edgecolor="#cccccc", borderpad=0.5, labelspacing=0.45)
    ax.add_artist(leg2)
    leg3 = ax.legend(handles=h3, loc="upper left", bbox_to_anchor=(0.155, 1.0),
                     title="electrode type", fontsize=LEG_FS,
                     title_fontsize=LEG_TITLE_FS, frameon=True, framealpha=0.95,
                     edgecolor="#cccccc", borderpad=0.5, labelspacing=0.45)
    ax.add_artist(leg3)
    h4 = [Line2D([], [], marker="^", ls="", markerfacecolor="#1a1a1a",
                 markeredgecolor="white", markersize=8,
                 label="participants who can speak naturally"),
          Line2D([], [], marker="^", ls="", markerfacecolor="white",
                 markeredgecolor="#7F7F7F", markeredgewidth=0.7,
                 markersize=6.0,
                 label="participants who have vocal paralysis")]
    leg4 = ax.legend(handles=h4, loc="upper left", bbox_to_anchor=(0.231, 1.0),
                     title="speech ability", fontsize=LEG_FS, title_fontsize=LEG_TITLE_FS,
                     frameon=True, framealpha=0.95, edgecolor="#cccccc",
                     borderpad=0.5, labelspacing=0.45)
    ax.add_artist(leg4)
    h5 = [Line2D([], [], marker="D", ls="", markerfacecolor="#1a1a1a",
                 markeredgecolor="#1a1a1a", markersize=3.65,
                 markeredgewidth=0.72,
                 label="inner speech"),
          Line2D([], [], marker="D", ls="", markerfacecolor="white",
                 markeredgecolor="#1a1a1a", markersize=3.65,
                 markeredgewidth=0.72,
                 label="overt/mouthing/intended")]
    leg5 = ax.legend(handles=h5, loc="upper left", bbox_to_anchor=(0.338, 1.0),
                     title="task instruction", fontsize=LEG_FS, title_fontsize=LEG_TITLE_FS,
                     frameon=True, framealpha=0.95, edgecolor="#cccccc",
                     borderpad=0.5, labelspacing=0.45)
    ax.add_artist(leg5)
    h6 = [Line2D([], [], marker="p", ls="", markerfacecolor="#1a1a1a",
                 markeredgecolor="#1a1a1a", markersize=5.25,
                 markeredgewidth=0.72,
                 label="brain-to-voice"),
          Line2D([], [], marker="p", ls="", markerfacecolor="white",
                 markeredgecolor="#1a1a1a", markersize=5.25,
                 markeredgewidth=0.72,
                 label="brain-to-text")]
    leg6 = ax.legend(handles=h6, loc="upper left", bbox_to_anchor=(0.460, 1.0),
                     title="decoded output", fontsize=LEG_FS,
                     title_fontsize=LEG_TITLE_FS, frameon=True, framealpha=0.95,
                     edgecolor="#cccccc", borderpad=0.5, labelspacing=0.45)
    ax.add_artist(leg6)
    h7 = [Line2D([], [], marker="_", ls="", color=XSUB_C, markersize=15,
                 markeredgewidth=XSUB_LW, label=XSUB_LABEL)]
    leg7 = ax.legend(handles=h7, loc="upper left", bbox_to_anchor=(LEG7_ANCHOR, 1.0),
                     title="Cross-Subject", fontsize=LEG_FS,
                     title_fontsize=LEG_TITLE_FS, frameon=True, framealpha=0.95,
                     edgecolor="#cccccc", borderpad=0.5, labelspacing=0.45)

    ax.add_artist(leg7)
    # The pinned-study key: an 8th, display-only legend box on a second legend
    # row (re-anchored below the data-availability box after layout).
    h8 = [Line2D([], [], marker="*", ls="", color="#1a1a1a", markersize=13,
                 markeredgewidth=0.0, label=STAR_CRITERION)]
    leg8 = ax.legend(handles=h8, loc="upper left", bbox_to_anchor=(0.002, 0.93),
                     title="above eye-typing benchmark", fontsize=LEG_FS,
                     title_fontsize=LEG_TITLE_FS, frameon=True, framealpha=0.95,
                     edgecolor="#cccccc", borderpad=0.5, labelspacing=0.45)

    LANE_TOTALS = counts_summary["lane_totals"]
    # Per-lane totals sit under the lane name at the left edge (moved from the
    # track's right end so the tracks no longer need label overhang there).
    for lane, ty in TRACKS.items():
        ax.text(x0 - 0.18, ty - LANE_TOTAL_DY, LANE_TOTALS[lane], ha="right",
                va="top", fontsize=LANE_TOTAL_FS, fontweight="bold",
                color="#3C5488", zorder=5)

    fig.tight_layout()

    # Equal-gap redistribution across the 7 legend boxes. The row is
    # right-aligned to LEG_ROW_END: first nudge the 7th box until its measured
    # right edge sits on the row end (the anchor maps through the legend's own
    # axes pad, so correct from the measured side), then spread all 7 boxes
    # with equal gaps across the row -- the redistribution preserves the span.
    fig.canvas.draw()
    legs = [leg1, leg2, leg3, leg4, leg5, leg6, leg7]
    ax_bb = ax.get_window_extent()
    ax_w = ax_bb.width
    leg7_x = LEG7_ANCHOR
    for _ in range(4):
        dx = ax_bb.x0 + LEG_ROW_END * ax_w - leg7.get_window_extent().x1
        if abs(dx) <= 0.5:
            break
        leg7_x += dx / ax_w
        leg7.set_bbox_to_anchor((leg7_x, 1.0))
        fig.canvas.draw()
    bbs = [lg.get_window_extent() for lg in legs]
    row_start = (bbs[0].x0 - ax_bb.x0) / ax_w
    row_end = (bbs[-1].x1 - ax_bb.x0) / ax_w
    w_frac = [bb.width / ax_w for bb in bbs]
    gap = (row_end - row_start - sum(w_frac)) / (len(legs) - 1)
    assert gap > 0, (row_start, row_end, w_frac)
    xs, cur = [], row_start
    for w in w_frac:
        xs.append(cur)
        cur += w + gap
    # set_bbox_to_anchor feeds the anchor through the legend's borderaxespad,
    # so subtract the (shared) pad offset measured on the 7th box: anchored at
    # x - pad/ax_w, a box's measured left edge lands exactly on x.
    pad = bbs[6].x0 - ax_bb.x0 - leg7_x * ax_w
    for lg, x in zip(legs, xs):
        lg.set_bbox_to_anchor((x - pad / ax_w, 1.0))
    fig.canvas.draw()
    bbs = [lg.get_window_extent() for lg in legs]
    gaps_px = [bbs[i + 1].x0 - bbs[i].x1 for i in range(len(legs) - 1)]
    assert max(gaps_px) - min(gaps_px) <= 0.5, gaps_px
    span_px = bbs[-1].x1 - bbs[0].x0
    assert abs(span_px - (row_end - row_start) * ax_w) <= 0.5, span_px
    assert bbs[-1].x1 <= ax_bb.x0 + LEG_ROW_END * ax_w + 0.5, bbs[-1].x1

    # The pinned-study box hangs as a second legend row below the tall
    # data-availability box, left-aligned with it (it is not part of the
    # equal-gap row); 0.16 data units of air beneath that box's bottom.
    units_per_px = (Y1 - Y0) / ax_bb.height
    leg8_top = Y1 - bbs[0].height * units_per_px - 0.16
    leg8.set_bbox_to_anchor((0.002, (leg8_top - Y0) / (Y1 - Y0)))
    fig.canvas.draw()
    bb8 = leg8.get_window_extent()

    # Cross-subject cards: a rule under the cohort text "(n=..., T12\u25b3)"
    # that ends line B of the card. A Text artist only exposes the extent of
    # its whole block, so the two widths are taken from temporary single-line
    # texts (removed again) and the rule spans back from line B's right edge.
    # The axes is at its final size here, so these are the saved positions.
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()

    def metric_width_px(s: str, cx: float, y: float) -> float:
        t = ax.text(cx, y, s, ha="center", va="center", fontsize=CARD_FS2,
                    color="#555555", zorder=5)
        w = t.get_window_extent(renderer).width
        t.remove()
        return w

    pitch_px = 1.2 * CARD_FS2 * fig.dpi / 72.0   # line A -> line B of a card
    xsub_dys = []
    for i, _n, _xm, cx, y, side, _shape, _opn, metric in out:
        if i not in XSUB_IDX:
            continue
        line_b = metric.split("\n")[-1]
        k = line_b.rfind("(n=")
        assert k >= 0, (i, line_b)
        x_right = (ax.transData.transform((cx, 0.0))[0]
                   + 0.5 * metric_width_px(line_b, cx, y))
        x_left = x_right - metric_width_px(line_b[k:], cx, y)
        y_block = texts[2 * i + 1].get_window_extent(renderer).y0
        (xa, _), (xb, _), (_, y_rule) = to_data.transform(
            [(x_left, 0.0), (x_right, 0.0), (0.0, y_block - XSUB_GAP_PX)])
        ax.plot([xa, xb], [y_rule, y_rule], color=XSUB_C, lw=XSUB_LW,
                zorder=5, solid_capstyle="butt")
        # Offset from the centre of line B (how the page addresses the line).
        met_dy = 0.30 if side == "above" else -0.88
        line_b_px = ax.transData.transform((cx, y + met_dy))[1] - 0.5 * pitch_px
        xsub_dys.append(0.5 * (line_b_px - (y_block - XSUB_GAP_PX)))

    # Card backdrops: an opaque white block under each card's texts (and the
    # cross-subject rule) so a leader line passing a neighbouring card reads
    # as running behind it instead of striking through its glyphs. A hairline
    # #e2e2e2 edge makes the block's extent visible, so the break in such a
    # leader reads as "behind the card" rather than vanishing mid-air
    # (2026-12-21). Zorder 3 slots the blocks between the stems (2) and the
    # markers (4); card text and rules stay on top (5).
    # check_figure_overlaps() only inspects ax.texts, tick labels and legend
    # artists, so the patches stay out of the overlap gate; rows are >= 1.45
    # units apart, so blocks never overlap each other or a marker. The HTML
    # edition mirrors this with a <rect> (same stroke) sized from t1/t2
    # getBBox() as gCard's first child.
    from matplotlib.patches import Rectangle
    for i, _n, _xm, _cx, _y, _side, _shape, _opn, _metric in out:
        bb1 = texts[2 * i].get_window_extent(renderer)
        bb2 = texts[2 * i + 1].get_window_extent(renderer)
        px_lo = min(bb1.x0, bb2.x0) - 4.0
        px_hi = max(bb1.x1, bb2.x1) + 4.0
        px_top = max(bb1.y1, bb2.y1) + 3.0
        px_bot = min(bb1.y0, bb2.y0) - 3.0
        if i in XSUB_IDX:
            px_bot = min(px_bot, bb2.y0 - XSUB_GAP_PX - 2.0)
        (xd_lo, y_top), (xd_hi, y_bot) = to_data.transform(
            [(px_lo, px_top), (px_hi, px_bot)])
        ax.add_patch(Rectangle((xd_lo, y_bot), xd_hi - xd_lo, y_top - y_bot,
                               facecolor="white", edgecolor="#e2e2e2",
                               linewidth=0.5, zorder=3))

    if verify_overlaps:
        bad = check_figure_overlaps(fig)
        if bad:
            plt.close(fig)
            msg = "\n".join(f"  {pct:5.1f}%: {a!r} <-> {b!r}" for a, b, pct in bad)
            raise RuntimeError(f"Overlap check failed:\n{msg}")

    # Capture exact geometry for the interactive HTML/SVG before closing `fig`
    fig_w_px, fig_h_px = fig.canvas.get_width_height()
    p_x0_y0 = ax.transData.transform((x0, Y0))
    p_x1_y1 = ax.transData.transform((x1, Y1))
    svg_geom = {
        "fig_w": round(fig_w_px * 0.5, 2),
        "fig_h": round(fig_h_px * 0.5, 2),
        "sx0": round(p_x0_y0[0] * 0.5, 3),
        "sy1": round((fig_h_px - p_x0_y0[1]) * 0.5, 3),
        "sx1": round(p_x1_y1[0] * 0.5, 3),
        "sy0": round((fig_h_px - p_x1_y1[1]) * 0.5, 3),
        "x0": x0,
        "x1": x1,
        "y0": Y0,
        "y1": Y1,
        "yax": yax,
        "vis_end": vis_end,
        "axis_x0": axis_x0,
        "axis_dark_end": axis_dark_end,
        "axis_end": axis_end,
        "max_yr_tick": max_yr_tick,
        "tracks": TRACKS,
        "rows": ROWS,
        "gap": GAP,
        "padx_l": PADX_L,
        "padx_r": PADX_R,
        "maxshift": MAXSHIFT,
        "leg_x_end": LEG_X_END,
        # cross-subject rule: thickness (pt), distance below the centre of the
        # card's line B (svg units, 0.5 scale), and the leader clearance (yr)
        "xsub": {
            "lw": XSUB_LW,
            "dy": round(sum(xsub_dys) / len(xsub_dys), 3) if xsub_dys else 0.0,
            "stem_gap": XSUB_STEM_GAP,
        },
        "legend_boxes": [
            {
                "x": round(bb.x0 * 0.5, 2),
                "y": round((fig_h_px - bb.y1) * 0.5, 2),
                "w": round(bb.width * 0.5, 2),
                "h": round(bb.height * 0.5, 2),
            }
            for bb in bbs
        ] + [
            {
                "x": round(bb8.x0 * 0.5, 2),
                "y": round((fig_h_px - bb8.y1) * 0.5, 2),
                "w": round(bb8.width * 0.5, 2),
                "h": round(bb8.height * 0.5, 2),
            }
        ],
    }

    out_by_idx = {entry[0]: entry for entry in out}
    study_records = counts_summary.get("study_records", [])
    for rec in study_records:
        idx = rec["idx"]
        _, _, _, cx, y, side, _, _, _ = out_by_idx[idx]
        rec["hw"] = round(float(h_true[idx]), 5)
        rec["static_cx"] = round(float(cx), 5)
        rec["static_y"] = round(float(y), 5)
        rec["static_side"] = side
        rec["static_mark_x"] = round(float(MARK[idx][0]), 5)
        rec["static_mark_y"] = round(float(MARK[idx][1]), 5)

    fig.savefig(out_stem + ".png", bbox_inches="tight")
    fig.savefig(out_stem + ".pdf", bbox_inches="tight")
    plt.close(fig)

    export_interactive_html(
        out_html=out_stem + ".html",
        studies=study_records,
        geom=svg_geom,
        counts_summary=counts_summary,
        verify_overlaps=verify_overlaps,
    )
    return len(items), counts_summary


# Figure 2 data helpers:
#   - Panel (a) (vocabulary funnel) is derived directly from `studies.yaml`
#     via `_build_fig2_panel_a(studies)` so new studies appear automatically.
#   - Panels (b)-(g) (open-dataset size, online WER/speed, and original-paper
#     pre-LM vs. post-LM phase diagrams) are loaded from the sibling
#     `fig2_data.json` file (exported by the review repo's
#     `scripts/export_fig2_to_timeline.py`), keeping `render_timeline.py`
#     strictly self-contained.
_FIG2_OPENNESS_CODE: dict[str, Any] = {
    "open": 2,
    "on_request": 1,
    "closed": 0,
    "preprint": "P",
    "reanalysis": "R",
}
_FIG2_NON_ENGLISH_PIDS = {"Z1", "F1"}
_FIG2_DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fig2_data.json"
)


def _parse_fig2_vocab(vocab_str: str) -> tuple[int, str, bool] | None:
    """Parse metrics.vocab_size into (vocab_num, vocab_display, is_open_vocab)."""
    s = (vocab_str or "").strip()
    if s.lower() == "open vocab":
        return 300000, "open", True
    if not s.lower().startswith("vocab "):
        return None
    val = s[6:].strip()
    if val in ("n/r", "") or not re.match(r"^\d", val):
        return None
    m_range = re.match(r"^(\d+)[-\u2013](\d+)$", val)
    if m_range:
        lo, hi = m_range.group(1), m_range.group(2)
        return int(hi), f"{lo}\u2013{hi}", False
    m_k = re.match(r"^(\d+)k$", val, re.IGNORECASE)
    if m_k:
        return int(m_k.group(1)) * 1000, f"{m_k.group(1)}k", False
    num = int(val.replace(",", ""))
    return num, f"{num:,}", False


def _format_fig2a_label(citation: str, pid_str: str) -> str:
    """Format a Panel (a) x-tick label with a clean wrap for long entries."""
    full = f"{citation} ({pid_str})"
    if len(full) <= 29:
        return full
    if citation.startswith("Nason-Tomaszewski "):
        return citation.replace("Nason-Tomaszewski ", "Nason-Tomaszewski\n", 1) + f" ({pid_str})"
    return f"{citation}\n({pid_str})"


def _build_fig2_panel_a(studies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive Figure 2 Panel (a) vocabulary-funnel rows from studies.yaml."""
    rows: list[dict[str, Any]] = []
    for s in studies:
        if s.get("tier") == "news" or s.get("evidence_tier") == "news":
            continue
        pids = [p.rstrip("\u25b2\u25b3") for p in s.get("participants", [])]
        if any(pid in _FIG2_NON_ENGLISH_PIDS for pid in pids):
            continue
        vocab_raw = (s.get("metrics") or {}).get("vocab_size", "")
        parsed = _parse_fig2_vocab(vocab_raw)
        if parsed is None:
            continue
        vocab_num, vocab_display, is_open = parsed
        pid_str = "/".join(pids)
        avail = s.get("open") or s.get("data_availability")
        rows.append({
            "id": s["id"],
            "label": _format_fig2a_label(s["citation"], pid_str),
            "vocab_num": vocab_num,
            "vocab_display": vocab_display,
            "study_key": s["citation"],
            "is_open_vocab": is_open,
            "openness_code": _FIG2_OPENNESS_CODE[avail],
        })
    rows.sort(key=lambda r: r["vocab_num"])
    return rows


def _load_fig2_data() -> dict[str, Any]:
    """Load Panels (b)-(g) data from fig2_data.json next to this script."""
    if not os.path.exists(_FIG2_DATA_PATH):
        raise FileNotFoundError(
            f"Missing {_FIG2_DATA_PATH}; export it from the review repo via "
            "scripts/export_fig2_to_timeline.py"
        )
    with open(_FIG2_DATA_PATH, encoding="utf-8") as fh:
        return json.load(fh)


# 2026-12-22: The interactive edition's "Open Data" table draws all of its
# data from studies.yaml (single source of truth, auto-mirrored to
# studies.json): per-study `data_gb` deposit sizes on the open study cards
# power the Fig. 1 group block, and the top-level `open_datasets` section
# supplies the BrainGate companion and cross-user reference blocks. Size
# provenance is documented in the studies.yaml section comments.


def _build_fig2_upper_svg(
    studies: list[dict[str, Any]], verify_overlaps: bool = True
) -> tuple[str, int, int, int]:
    """Render Figure 2 (Panels a-g + two green funnel braces) as interactive SVG.

    Constructs the exact Matplotlib layout for Panels (a)-(g), runs the pairwise
    text bounding-box overlap check when ``verify_overlaps`` is True, and emits
    semantic, clickable SVG markup linked to each study's timeline ``id``.

    Parameters
    ----------
    studies : list of dict of str to Any
        Loaded study records used to validate every bar's ``id``.
    verify_overlaps : bool, default=True
        Whether to run the bounding-box collision check on the Matplotlib figure.

    Returns
    -------
    svg_inner : str
        Inner SVG markup for ``<svg id="f2-svg">``.
    vw : int
        SVG viewBox width.
    vh : int
        SVG viewBox height.
    n_panel_a : int
        Number of studies plotted in Panel (a).
    """
    import html as html_lib
    import matplotlib.patches as mpatches
    from matplotlib.colors import to_rgb
    from matplotlib.path import Path as MplPath
    from matplotlib.text import Text

    fig2_data = _load_fig2_data()
    orig_phase = fig2_data["orig_phase"]
    valid_ids = {rec["id"] for rec in studies}
    rows_a = _build_fig2_panel_a(studies)
    rows_b = fig2_data["panel_b_dataset_size"]
    rows_cd = fig2_data["panel_cd_online_wer_speed"]
    for grp in (rows_a, rows_b, rows_cd):
        for r in grp:
            assert r["id"] in valid_ids, f"Unknown study id {r['id']!r} in fig2_data.json"
    for mod in ("speech", "character"):
        for r in orig_phase[mod].values():
            assert r["id"] in valid_ids, f"Unknown study id {r['id']!r} in fig2_data.json orig_phase"

    open_how = {
        "Willett et al., 2021": "brain-to-text\nwithout\nlanguage model",
        "Wairagkar et al., 2025": "brain-to-voice",
        "Levin et al., 2026": "brain-to-text\nwithout\nlanguage model",
        "Wairagkar et al., 2026": "brain-to-voice",
    }

    # 3-row layout: Row 1 (a) vocab funnel, Row 2 (b-d) 8 open-data studies,
    # Row 3 (e-g) original-paper PER/CER vs. WER phase diagrams (1:1 square).
    fig_w = 22.4
    row12_span = 10.18
    top_margin = 0.92
    row2_to_row3 = 2.65
    row3_h = 6.00
    bot_margin = 0.80
    fig_h = top_margin + row12_span + row2_to_row3 + row3_h + bot_margin
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200)
    outer = fig.add_gridspec(
        3, 1, height_ratios=(1.02, 0.08, 0.96), hspace=0.830447,
        left=0.045, right=0.985,
        top=1.0 - top_margin / fig_h,
        bottom=(bot_margin + row3_h + row2_to_row3) / fig_h,
    )

    ax1 = fig.add_subplot(outer[0])
    for x, r in enumerate(rows_a):
        v = r["vocab_num"]
        end = r["vocab_display"]
        is_open = r["is_open_vocab"]
        state_c = OPEN_C[r["openness_code"]]
        if is_open:
            ax1.bar(x, v, width=0.76, color=(*to_rgb(state_c), 0.18),
                    edgecolor=state_c, linewidth=0.8, linestyle=(0, (3, 2)))
        else:
            ax1.bar(x, v, width=0.76, color=(*to_rgb(state_c), 0.35),
                    edgecolor=state_c, linewidth=0.8)
        ax1.text(x, v * 1.15, end, ha="center", va="bottom", fontsize=7.6)
        how = open_how.get(r["study_key"]) if is_open else None
        if how is not None:
            ax1.text(x, v * 0.85, how, ha="center", va="top",
                     fontsize=4.6, color="#555555", zorder=3)
    for anchor_v, anchor_lab, above in (
            (11100, "11,100 word families", False),
            (42000, "42,000 lemmas", False),
            (71400, "71,400 word forms", True)):
        ax1.axhline(anchor_v, color="#7F7F7F", linewidth=0.9, linestyle=(0, (4, 2)))
        if above:
            ax1.text(-0.55, anchor_v * 1.12, anchor_lab + " (Brysbaert et al., 2016)",
                     ha="left", va="bottom", fontsize=7.0, color="#555555")
        else:
            ax1.text(-0.55, anchor_v * 0.72, anchor_lab + " (Brysbaert et al., 2016)",
                     ha="left", va="top", fontsize=7.0, color="#555555")
    ax1.set_yscale("log")
    ax1.set_ylim(2.5, 1.5e6)
    ax1.set_yticks([10 ** k for k in range(0, 7)])
    ax1.set_yticklabels(["1", "10", "100", "1,000", "10,000", "100,000", "1,000,000"])
    ax1.yaxis.set_minor_locator(
        matplotlib.ticker.FixedLocator(
            [m * 10 ** k for k in range(0, 6) for m in range(2, 10) if m * 10 ** k >= 2.5]
        )
    )
    ax1.set_xticks(range(len(rows_a)))
    ax1.set_xticklabels([r["label"] for r in rows_a], fontsize=6.7, rotation=75,
                        ha="right", rotation_mode="anchor")
    ax1.set_xlim(-0.7, len(rows_a) - 0.3)
    ax1.set_ylabel("vocabulary size")
    ax1.set_title(
        f"(a) Maximum vocabulary size used in the {len(rows_a)} English communication-neuroprostheses studies",
        fontsize=10, fontweight="bold"
    )

    gs_r2 = outer[2].subgridspec(1, 5, width_ratios=(1.176, 0.12, 1.176, 0.12, 1.176), wspace=0.0)
    ax_b = fig.add_subplot(gs_r2[0, 0])
    ax2 = fig.add_subplot(gs_r2[0, 2])
    ax3 = fig.add_subplot(gs_r2[0, 4])

    for x, r in enumerate(rows_b):
        n_sent = r["released_sentences"]
        state_c = OPEN_C[r["openness_code"]]
        ax_b.bar(x, n_sent, width=0.76, color=(*to_rgb(state_c), 0.35),
                 edgecolor=state_c, linewidth=0.8)
        ax_b.text(x, n_sent + 220, r["sentences_display"], ha="center", va="bottom", fontsize=7.3)
        ax_b.text(x, n_sent + 1150, r["span_note"], ha="center", va="bottom",
                  fontsize=4.6, color="#555555", linespacing="normal")
    ax_b.set_ylim(0, 14500)
    ax_b.set_yticks(range(0, 12001, 2000))
    ax_b.set_yticklabels([f"{v:,}" for v in range(0, 12001, 2000)])
    ax_b.set_xticks(range(len(rows_b)))
    ax_b.set_xticklabels([("\u2605 " + r["label"]) if r["id"] in STAR_IDS else r["label"] for r in rows_b],
                         fontsize=6.4, rotation=75, ha="right", rotation_mode="anchor")
    ax_b.set_xlim(-0.75, len(rows_b) - 0.25)
    ax_b.set_ylabel("released sentences")
    ax_b.set_title("(b) Open-sourced dataset size\n", fontsize=9.8, fontweight="bold")

    c_badges = []
    for x, r in enumerate(rows_cd):
        wmean = r["wer_mean"]
        wsd = r["wer_sd"]
        state_c = OPEN_C[r["openness_code"]]
        ax2.bar(x, wmean, width=0.76, color=(*to_rgb(state_c), 0.35),
                edgecolor=state_c, linewidth=0.8)
        top = wmean + wsd if wsd is not None else wmean
        if wsd is not None:
            ax2.errorbar(x, wmean, yerr=wsd, color="#333333", capsize=2.0,
                         elinewidth=1.0, capthick=1.0, zorder=4)
        note = f"{wmean:.1f}\u00b1{wsd:.1f}" if wsd is not None else f"{wmean:.1f}"
        ax2.text(x, top + 1.6, note, ha="center", va="bottom", fontsize=6.6)
        ax2.text(x, top + 7.0, f"vocab {r['vocab_tag']}\n{r['wer_caliber']}",
                 ha="center", va="bottom", fontsize=4.6, color="#555555", linespacing="normal")
        if r["id"] in STAR_IDS:
            ax2.text(x, top + 18.8, "\u2605", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for asr_v in (2.5, 5.8, 12.8):
        ax2.axhline(asr_v, color="#7F7F7F", linewidth=0.9, linestyle=(0, (4, 2)))
    for asr_v, asr_lab, ly, lx_lead in (
            (2.5, "2.5% LibriSpeech (Radford et al., 2022)", 62.6, 4.55),
            (5.8, "5.8% Switchboard (Xiong et al., 2017)", 68.1, 3.44),
            (12.8, "12.8% 14-dataset average (Radford et al., 2022)", 73.6, 2.50)):
        ax2.plot([lx_lead, lx_lead], [asr_v, ly - 0.2], color="#999999", lw=0.55, zorder=2)
        t_obj = ax2.text(5.50, ly, asr_lab, ha="right", va="bottom", fontsize=5.6,
                         color="#666666", zorder=3,
                         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))
        c_badges.append((asr_v, asr_lab, ly, lx_lead, t_obj))
    ax2.set_ylim(0, 125)
    ax2.set_yticks(range(0, 101, 25))
    ax2.set_xticks(range(len(rows_cd)))
    ax2.set_xticklabels([("\u2605 " + r["label"]) if r["id"] in STAR_IDS else r["label"] for r in rows_cd],
                        fontsize=6.4, rotation=75, ha="right", rotation_mode="anchor")
    ax2.set_xlim(-0.75, len(rows_cd) - 0.25)
    ax2.set_ylabel("word error rate (%)")
    ax2.set_title(
        "(c) Word error rate (online)\n"
        f"\u2605 {len(STAR_IDS)} studies satisfy: {STAR_CRITERION}",
        fontsize=9.8, fontweight="bold"
    )
    dagger_note = (
        "(c, d) equal-day mean \u00b1 sample SD recomputed from released daily\n"
        "decode outputs & trial timing; single days have no SD; * listener median"
    )
    ax2.text(0.98, 0.985, dagger_note, transform=ax2.transAxes, ha="right", va="top",
             fontsize=6.0, color="#555555", linespacing="normal")

    d_badges = []
    for x, r in enumerate(rows_cd):
        spd = r["speed_wpm_mean"]
        spdsd = r["speed_wpm_sd"]
        state_c = OPEN_C[r["openness_code"]]
        if spd is None:
            ax3.text(x, 1.75, "n/r", ha="center", va="bottom", fontsize=5.6, color="#777777")
            continue
        ax3.bar(x, spd, width=0.76, color=(*to_rgb(state_c), 0.35),
                edgecolor=state_c, linewidth=0.8)
        top = spd + spdsd if spdsd is not None else spd
        if spdsd is not None:
            ax3.errorbar(x, spd, yerr=spdsd, color="#333333", capsize=2.0,
                         elinewidth=1.0, capthick=1.0, zorder=4)
        note = f"{spd:.1f}\u00b1{spdsd:.1f}" if spdsd is not None else f"{spd:.1f}"
        ax3.text(x, top * 1.07, note, ha="center", va="bottom", fontsize=6.8)
        ax3.text(x, top * 1.32,
                 f"vocab {r['vocab_tag']}\n{r['speed_caliber']}",
                 ha="center", va="bottom", fontsize=4.6, color="#555555", linespacing="normal")
    LX = 10.45
    for spd_v, spd_lab, ly, lx_lead in (
            (160, "160 wpm natural conversation (Card et al., 2024)", 172.0, None),
            (51.6, "51.6 wpm keyboard typing (Dhakal et al., 2018)", 142.0, 5.50),
            (36.2, "36.2 wpm smartphone typing (Palin et al., 2019)", 120.0, 6.50),
            (25.1, "25.1 wpm handwriting (Kaifosh et al., 2025)", 101.0, 7.50),
            (10, "5\u201310 wpm eye typing (Hamid & Kristensson, 2024)", 85.0, 8.50),
            (8, "8 wpm point-and-click BCI (Willett et al., 2021)", 72.0, 9.50)):
        ax3.axhline(spd_v, color="#7F7F7F", linewidth=0.9, linestyle=(0, (4, 2)))
        if lx_lead is not None:
            ax3.plot([lx_lead, lx_lead], [spd_v, ly * 0.99], color="#999999", lw=0.55, zorder=2)
        t_obj = ax3.text(LX, ly, spd_lab, ha="right",
                         va="bottom", fontsize=5.6,
                         color="#666666", zorder=3,
                         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))
        d_badges.append((spd_v, spd_lab, ly, lx_lead, t_obj))
    ax3.set_yscale("log")
    ax3.set_ylim(1.5, 420)
    ax3.set_yticks([2, 5, 10, 20, 50, 100, 200])
    ax3.set_yticklabels(["2", "5", "10", "20", "50", "100", "200"])
    ax3.yaxis.set_minor_locator(
        matplotlib.ticker.FixedLocator(
            [3, 4, 6, 7, 8, 9, 30, 40, 60, 70, 80, 90, 300, 400]
        )
    )
    ax3.set_xticks(range(len(rows_cd)))
    ax3.set_xticklabels([("\u2605 " + r["label"]) if r["id"] in STAR_IDS else r["label"] for r in rows_cd],
                        fontsize=6.4, rotation=75, ha="right", rotation_mode="anchor")
    ax3.set_xlim(-0.75, len(rows_cd) - 0.25)
    ax3.set_ylabel("words per minute")
    ax3.set_title("(d) Communication speed (online)\nn/r: speed not reported",
                  fontsize=9.8, fontweight="bold")
    ax3.text(0.98, 0.985, dagger_note, transform=ax3.transAxes, ha="right", va="top",
             fontsize=6.0, color="#555555", linespacing="normal")

    # ---- Row 3: Panels (e), (f), (g) — original-paper day-level phase diagrams ----
    ax_l_in = 0.045 * fig_w
    ax_w_tot = (0.985 - 0.045) * fig_w
    gap3 = (ax_w_tot - 3.0 * row3_h) / 2.0
    ax_e = fig.add_axes([ax_l_in / fig_w, bot_margin / fig_h, row3_h / fig_w, row3_h / fig_h])
    ax_f = fig.add_axes([(ax_l_in + row3_h + gap3) / fig_w, bot_margin / fig_h, row3_h / fig_w, row3_h / fig_h])
    ax_g = fig.add_axes([(ax_l_in + 2.0 * (row3_h + gap3)) / fig_w, bot_margin / fig_h, row3_h / fig_w, row3_h / fig_h])

    c_guide = "#888888"
    c_diag = "#999999"
    c_open = OPEN_C[2]
    per_sess = orig_phase["speech"]
    cer_sess = orig_phase["character"]
    ppw = orig_phase["_meta"]["phonemes_per_word_pooled"]
    cpw_f = orig_phase["_meta"]["chars_per_word_typing"]
    cpw_g = orig_phase["_meta"]["chars_per_word_handwriting"]

    phase_specs = [
        (
            ax_e, per_sess,
            [
                ("Willett 2023 (T12)", "o", "Willett '23 (T12)"),
                ("Card 2024 (T15)", "s", "Card '24 (T15)"),
                ("Jude 2026b (T17)", "D", "Jude '26b (T17)"),
            ],
            "per", 75.0, 100.0, ppw, [0, 20, 40, 60, 80, 100],
            "lower right", None,
            (5.0, 95.0, f"no-LM:\n1\u2212(1\u2212PER)^{ppw:.1f}"),
            (64.0, 58.0, "WER = PER"),
            "raw PER per day (%)", "WER after LM (%)",
            "(e) 3 speech studies",
        ),
        (
            ax_f, cer_sess,
            [
                ("Jude 2026a (T17)", "D", "Jude '26a (T17)"),
                ("Jude 2026a (T18)", "^", "Jude '26a (T18)"),
            ],
            "cer", 100.0 * (1.0 - 0.60 ** (1.0 / cpw_f)), 40.0, cpw_f,
            [0, 10, 20, 30, 40], "upper left", (0.24, 0.99),
            (9.5, 28.8, f"no-LM:\n1\u2212(1\u2212CER)^{cpw_f:.1f}"),
            (23.5, 21.0, "WER = CER"),
            "raw CER per day (%)", "WER after LM (%)",
            "(f) 1 typing study",
        ),
        (
            ax_g, cer_sess,
            [
                ("Willett 2021 (T5)", "o", "Willett '21 (T5)"),
                ("Fan 2023 (T5)", "s", "Fan '23 (T5)"),
            ],
            "cer", 100.0 * (1.0 - 0.60 ** (1.0 / cpw_g)), 40.0, cpw_g,
            [0, 10, 20, 30, 40], "upper left", (0.24, 0.99),
            (8.5, 28.8, f"no-LM:\n1\u2212(1\u2212CER)^{cpw_g:.1f}"),
            (23.5, 21.0, "WER = CER"),
            "raw CER per day (%)", "WER after LM (%)",
            "(g) 2 handwriting studies",
        ),
    ]

    for (ax_p, pdata, series, xkey, curve_x_max, lim, exp_v, ticks_p,
         leg_loc, leg_anchor, nolm_spec, diag_spec, xlab_p, ylab_p, title_p) in phase_specs:
        x_curve = [curve_x_max * k / 199.0 for k in range(200)]
        y_curve = [100.0 * (1.0 - (1.0 - xc / 100.0) ** exp_v) for xc in x_curve]
        ax_p.plot(x_curve, y_curve, ls="-.", lw=1.1, color=c_guide, zorder=1.2)
        ax_p.plot([0.0, lim], [0.0, lim], ls="--", lw=1.1, color=c_diag, zorder=1)
        handles_p = []
        for name_p, m_p, lab_base in series:
            v_p = pdata[name_p]
            n_days = len(v_p["sessions"])
            ax_p.scatter([d[xkey] for d in v_p["sessions"]],
                         [d["wer"] for d in v_p["sessions"]],
                         s=36, marker=m_p, facecolor="none", edgecolor=c_open,
                         lw=1.1, alpha=0.45, zorder=3)
            ax_p.scatter([v_p["pooled"][xkey]], [v_p["pooled"]["wer"]],
                         s=130, marker=m_p, facecolor="none", edgecolor=c_open,
                         lw=2.1, alpha=1.0, zorder=4)
            handles_p.append(
                Line2D([0], [0], ls="none", marker=m_p, markersize=6.0,
                       markerfacecolor="none", markeredgecolor=c_open,
                       markeredgewidth=1.3,
                       label=f"{lab_base}, {n_days} days")
            )
        lkw: dict[str, Any] = {} if leg_anchor is None else {"bbox_to_anchor": leg_anchor}
        ax_p.legend(handles=handles_p, frameon=True, facecolor="white",
                    edgecolor="none", framealpha=0.88, fontsize=7.6,
                    title="Small = day, Large = pooled", title_fontsize=7.6,
                    loc=leg_loc, borderaxespad=0.25, labelspacing=0.28,
                    handlelength=1.1, handletextpad=0.4, **lkw)
        ax_p.text(nolm_spec[0], nolm_spec[1], nolm_spec[2],
                  fontsize=8.2, color="#666666", ha="left", va="top",
                  linespacing=1.2)
        ax_p.text(diag_spec[0], diag_spec[1], diag_spec[2],
                  fontsize=8.2, color="#777777", ha="left", va="top",
                  rotation=45, rotation_mode="anchor")
        ax_p.set_xlim(0, lim)
        ax_p.set_ylim(0, lim)
        ax_p.set_xticks(ticks_p)
        ax_p.set_yticks(ticks_p)
        ax_p.set_aspect("equal", adjustable="box")
        ax_p.set_xlabel(xlab_p, fontsize=9.0)
        ax_p.set_ylabel(ylab_p, fontsize=9.0)
        ax_p.set_title(title_p, fontsize=9.8, fontweight="bold")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_fig = fig.transFigure.inverted()
    selected_idx = [
        i for i, r in enumerate(rows_a)
        if r["vocab_num"] > 71400 and r["openness_code"] == 2
    ]
    xtick_objs = ax1.get_xticklabels()
    drop_points = []
    min_lbl_y0 = 1.0
    for i, lbl in enumerate(xtick_objs):
        bb = inv_fig.transform_bbox(lbl.get_window_extent(renderer))
        if bb.y0 < min_lbl_y0:
            min_lbl_y0 = bb.y0
        if i in selected_idx:
            x_anchor = 0.5 * (bb.x0 + bb.x1)
            bar_x = inv_fig.transform(ax1.transData.transform((i, 2.5)))[0]
            x_pt = 0.65 * bar_x + 0.35 * x_anchor
            drop_points.append((rows_a[i]["id"], x_pt, bb.y0 - 0.0045))

    title_y1 = max(
        inv_fig.transform_bbox(ax.title.get_window_extent(renderer)).y1
        for ax in (ax_b, ax2, ax3)
    )
    brace_x0 = ax_b.get_position().x0
    brace_x1 = ax3.get_position().x1
    brace_xm = 0.5 * (brace_x0 + brace_x1)

    corridor = min_lbl_y0 - title_y1
    y_bus = min_lbl_y0 - 0.28 * corridor
    y_apex = title_y1 + 0.42 * corridor
    y_arm = title_y1 + 0.22 * corridor
    y_tip = title_y1 + 0.06 * corridor
    guide_c = OPEN_C[2]
    fig.text(
        brace_xm - 0.008, 0.5 * (y_bus + y_arm) + 0.001,
        "Filtered to 8 open-data studies exceeding native-speaker vocabulary (>71,400 word forms)",
        ha="right", va="center", fontsize=7.4, fontweight="bold", color=guide_c
    )

    if verify_overlaps:
        fig.canvas.draw()
        r_chk = fig.canvas.get_renderer()
        for ax in fig.axes:
            items_t = []
            for t in ax.findobj(Text):
                if not t.get_visible() or not t.get_text().strip():
                    continue
                bb = t.get_window_extent(r_chk)
                if bb.width <= 1 or bb.height <= 1:
                    continue
                items_t.append((t.get_text().strip().replace("\n", " | "), bb))
            for i in range(len(items_t)):
                s1, b1 = items_t[i]
                for j in range(i + 1, len(items_t)):
                    s2, b2 = items_t[j]
                    dx = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
                    dy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
                    if dx > 1.0 and dy > 1.0:
                        plt.close(fig)
                        raise RuntimeError(f"Figure 2 upper-half overlap: {s1!r} <-> {s2!r}")

    # Convert Matplotlib pixel coordinates to 0.5-scale SVG coordinates (100 units/in)
    w_px, h_px = fig.canvas.get_width_height()
    vw, vh = int(round(w_px * 0.5)), int(round(h_px * 0.5))
    PT = 1.3889
    SW = lambda pt: round(pt * PT, 2)
    SX = lambda px: px * 0.5
    SY = lambda py: (h_px - py) * 0.5
    esc = html_lib.escape

    def d2svg(ax, dx, dy):
        px, py = ax.transData.transform((dx, dy))
        return SX(px), SY(py)

    def f2svg(fx, fy):
        px, py = fig.transFigure.transform((fx, fy))
        return SX(px), SY(py)

    def multiline_svg(
        sx: float, sy: float, text: str, fs_pt: float, color: str,
        anchor: str = "middle", va: str = "bottom", weight: str = "normal",
        cls: str = ""
    ) -> str:
        lines = text.split("\n")
        fs = fs_pt * PT
        lh = fs * 1.20
        cls_attr = f' class="{cls}"' if cls else ""
        w_attr = f' font-weight="{weight}"' if weight != "normal" else ""
        if len(lines) == 1:
            if va == "bottom":
                yy = sy - 0.12 * fs
                dom = "alphabetic"
            elif va == "top":
                yy = sy + 0.82 * fs
                dom = "alphabetic"
            else:
                yy = sy
                dom = "central"
            return (f'<text{cls_attr} x="{sx:.1f}" y="{yy:.1f}" font-size="{fs:.2f}" '
                    f'fill="{color}"{w_attr} text-anchor="{anchor}" '
                    f'dominant-baseline="{dom}">{esc(lines[0])}</text>')
        out_t = [f'<text{cls_attr} x="{sx:.1f}" font-size="{fs:.2f}" fill="{color}"'
                 f'{w_attr} text-anchor="{anchor}">']
        n_l = len(lines)
        for k, line in enumerate(lines):
            if va == "bottom":
                yy = sy - (n_l - 1 - k) * lh - 0.14 * fs
            elif va == "top":
                yy = sy + k * lh + 0.82 * fs
            else:
                yy = sy + (k - 0.5 * (n_l - 1)) * lh + 0.32 * fs
            out_t.append(f'<tspan x="{sx:.1f}" y="{yy:.1f}">{esc(line)}</tspan>')
        out_t.append("</text>")
        return "".join(out_t)

    def rot_xtick_svg(tx: float, ty: float, label: str, fs_pt: float,
                      bold: bool = False, color: str = "#1f2937") -> str:
        lines = label.split("\n")
        fs = fs_pt * PT
        lh = fs * 1.15
        w_attr = ' font-weight="bold"' if bold else ""
        if len(lines) == 1:
            return (f'<g transform="translate({tx:.1f},{ty:.1f}) rotate(-75)">'
                    f'<text class="f2-lbl" x="0" y="{0.34 * fs:.1f}" font-size="{fs:.2f}" '
                    f'fill="{color}"{w_attr} text-anchor="end">{esc(lines[0])}</text></g>')
        spans = []
        for k, line in enumerate(lines):
            yy = (k - 0.35 * (len(lines) - 1)) * lh + 0.34 * fs
            spans.append(f'<tspan x="0" y="{yy:.1f}">{esc(line)}</tspan>')
        return (f'<g transform="translate({tx:.1f},{ty:.1f}) rotate(-75)">'
                f'<text class="f2-lbl" font-size="{fs:.2f}" fill="{color}"{w_attr} '
                f'text-anchor="end">{"".join(spans)}</text></g>')

    def draw_axes_chrome(ax, yticks, yticklabels, ylabel_str, title_str,
                         title_fs=9.8, minor_yticks=None, sub_fs=None, sub_color="#111827"):
        bb = ax.get_window_extent(renderer)
        ax_x0, ax_x1 = SX(bb.x0), SX(bb.x1)
        ax_y0, ax_y1 = SY(bb.y1), SY(bb.y0)  # ax_y0 is top, ax_y1 is bottom
        c = [
            f'<line x1="{ax_x0:.1f}" y1="{ax_y0:.1f}" x2="{ax_x0:.1f}" y2="{ax_y1:.1f}" '
            f'stroke="#1f2937" stroke-width="{SW(0.8)}"/>',
            f'<line x1="{ax_x0:.1f}" y1="{ax_y1:.1f}" x2="{ax_x1:.1f}" y2="{ax_y1:.1f}" '
            f'stroke="#1f2937" stroke-width="{SW(0.8)}"/>',
        ]
        for yv, ylab in zip(yticks, yticklabels):
            _, sy = d2svg(ax, 0, yv)
            c.append(f'<line x1="{ax_x0 - 3.5:.1f}" y1="{sy:.1f}" x2="{ax_x0:.1f}" y2="{sy:.1f}" '
                     f'stroke="#1f2937" stroke-width="{SW(0.8)}"/>')
            c.append(f'<text x="{ax_x0 - 6.0:.1f}" y="{sy:.1f}" font-size="{9.0 * PT:.2f}" '
                     f'fill="#1f2937" text-anchor="end" dominant-baseline="central">{esc(ylab)}</text>')
        if minor_yticks:
            for yv in minor_yticks:
                _, sy = d2svg(ax, 0, yv)
                c.append(f'<line x1="{ax_x0 - 2.0:.1f}" y1="{sy:.1f}" x2="{ax_x0:.1f}" y2="{sy:.1f}" '
                         f'stroke="#1f2937" stroke-width="{SW(0.6)}"/>')
        yl_bb = ax.yaxis.label.get_window_extent(renderer)
        yl_x = SX(0.5 * (yl_bb.x0 + yl_bb.x1))
        yl_y = 0.5 * (ax_y0 + ax_y1)
        c.append(f'<text x="{yl_x:.1f}" y="{yl_y:.1f}" font-size="{9.0 * PT:.2f}" fill="#1f2937" '
                 f'text-anchor="middle" dominant-baseline="central" '
                 f'transform="rotate(-90 {yl_x:.1f} {yl_y:.1f})">{esc(ylabel_str)}</text>')
        t_lines = [ln for ln in title_str.split("\n") if ln != ""]
        t_cx = 0.5 * (ax_x0 + ax_x1)
        t_fs = title_fs * PT
        t_lh = t_fs * 1.22
        # Anchor top of title block consistently above ax_y0
        t_top_y = ax_y0 - 24.5 if len(title_str.split("\n")) > 1 else ax_y0 - 11.5
        for k, ln in enumerate(t_lines):
            cur_fs = (sub_fs * PT) if (k > 0 and sub_fs is not None) else t_fs
            cur_col = sub_color if k > 0 else "#111827"
            c.append(f'<text x="{t_cx:.1f}" y="{t_top_y + k * t_lh:.1f}" font-size="{cur_fs:.2f}" '
                     f'font-weight="bold" fill="{cur_col}" text-anchor="middle">{esc(ln)}</text>')
        return "\n".join(c), ax_x0, ax_x1, ax_y0, ax_y1

    s = [f'<rect x="0" y="0" width="{vw}" height="{vh}" fill="#ffffff"/>']

    # Top clickable data-availability legend (synced with `.lg-row` filter toggles)
    leg_items = [
        ("open", OPEN_C[2], "open data"),
        ("partial", OPEN_C[1], "data on request"),
        ("closed", OPEN_C[0], "closed data"),
        ("unknown", OPEN_C["P"], "preprint"),
        ("reanalysis", OPEN_C["R"], "reanalysis on open data"),
    ]
    leg_y = 18.0
    leg_xs = [760.0, 895.0, 1065.0, 1205.0, 1325.0]
    for (val, col, lab), lx in zip(leg_items, leg_xs):
        s.append(f'<g class="lg-row" data-dim="data_availability" data-val="{val}" style="cursor:pointer">')
        s.append(f'<rect x="{lx:.1f}" y="{leg_y - 5.5:.1f}" width="17" height="10" '
                 f'fill="{col}" fill-opacity="0.35" stroke="{col}" stroke-width="{SW(0.8)}"/>')
        s.append(f'<text x="{lx + 23:.1f}" y="{leg_y:.1f}" font-size="{8.4 * PT:.2f}" '
                 f'fill="#1f2937" dominant-baseline="central">{esc(lab)}</text>')
        s.append("</g>")

    # ---- Panel (a) ----
    minor_locs = [m * 10 ** k for k in range(0, 6) for m in range(2, 10) if m * 10 ** k >= 2.5]
    ch_a, a_x0, a_x1, a_y0, a_y1 = draw_axes_chrome(
        ax1,
        [10 ** k for k in range(0, 7)],
        ["1", "10", "100", "1,000", "10,000", "100,000", "1,000,000"],
        "vocabulary size",
        f"(a) Maximum vocabulary size used in the {len(rows_a)} English communication-neuroprostheses studies",
        title_fs=10.0,
        minor_yticks=minor_locs,
    )
    s.append(ch_a)

    for anchor_v, anchor_lab, above in (
            (11100, "11,100 word families", False),
            (42000, "42,000 lemmas", False),
            (71400, "71,400 word forms", True)):
        _, sy_line = d2svg(ax1, 0, anchor_v)
        s.append(f'<line x1="{a_x0:.1f}" y1="{sy_line:.1f}" x2="{a_x1:.1f}" y2="{sy_line:.1f}" '
                 f'stroke="#7F7F7F" stroke-width="{SW(0.9)}" stroke-dasharray="5.5,2.8"/>')
        lx, ly = d2svg(ax1, -0.55, anchor_v * (1.12 if above else 0.72))
        s.append(multiline_svg(
            lx, ly, anchor_lab + " (Brysbaert et al., 2016)",
            7.0, "#555555", anchor="start", va="bottom" if above else "top"
        ))

    for x, r in enumerate(rows_a):
        v = r["vocab_num"]
        is_open = r["is_open_vocab"]
        col = OPEN_C[r["openness_code"]]
        bx0, by0 = d2svg(ax1, x - 0.38, v)
        bx1, by1 = d2svg(ax1, x + 0.38, 2.5)
        bw, bh = bx1 - bx0, by1 - by0
        cx = 0.5 * (bx0 + bx1)
        dash = ' stroke-dasharray="4.2,2.8"' if is_open else ""
        fop = "0.18" if is_open else "0.35"
        lbl_clean = r["label"].replace("\n", " ")
        s.append(f'<g class="f2-slot" data-id="{r["id"]}">')
        s.append(f'<title>{esc(lbl_clean)} \u2014 vocabulary: {esc(r["vocab_display"])} (click to inspect study)</title>')
        s.append(f'<rect class="f2-hit" x="{bx0 - 3:.1f}" y="{a_y0:.1f}" width="{bw + 6:.1f}" height="{a_y1 - a_y0 + 135:.1f}"/>')
        s.append(f'<rect class="f2-bar" x="{bx0:.1f}" y="{by0:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                 f'fill="{col}" fill-opacity="{fop}" stroke="{col}" stroke-width="{SW(0.8)}"{dash}/>')
        _, vy = d2svg(ax1, x, v * 1.15)
        s.append(multiline_svg(cx, vy, r["vocab_display"], 7.6, "#1f2937", anchor="middle", va="bottom", cls="f2-val"))
        how = open_how.get(r["study_key"]) if is_open else None
        if how is not None:
            _, hy = d2svg(ax1, x, v * 0.85)
            s.append(multiline_svg(cx, hy, how, 4.6, "#555555", anchor="middle", va="top"))
        s.append(f'<line x1="{cx:.1f}" y1="{a_y1:.1f}" x2="{cx:.1f}" y2="{a_y1 + 3.5:.1f}" '
                 f'stroke="#1f2937" stroke-width="{SW(0.8)}"/>')
        s.append(rot_xtick_svg(cx, a_y1 + 6.0, r["label"], 6.7))
        s.append("</g>")

    # ---- Green Funnel (Panel a -> Panels b-d) ----
    _, sy_bus = f2svg(0, y_bus)
    _, sy_apex = f2svg(0, y_apex)
    _, sy_arm = f2svg(0, y_arm)
    _, sy_tip = f2svg(0, y_tip)
    sx_b0, _ = f2svg(brace_x0, 0)
    sx_b1, _ = f2svg(brace_x1, 0)
    sx_bm, _ = f2svg(brace_xm, 0)

    for sid, x_pt, y_top in drop_points:
        sx_pt, sy_top = f2svg(x_pt, y_top)
        s.append(f'<g class="f2-drop" data-id="{sid}">')
        s.append(f'<line x1="{sx_pt:.1f}" y1="{sy_top:.1f}" x2="{sx_pt:.1f}" y2="{sy_bus:.1f}" '
                 f'stroke="{guide_c}" stroke-width="{SW(1.15)}" stroke-linecap="round" opacity="0.85"/>')
        s.append(f'<circle cx="{sx_pt:.1f}" cy="{sy_top:.1f}" r="2.4" fill="{guide_c}" opacity="0.9"/>')
        s.append("</g>")

    sx_first, _ = f2svg(drop_points[0][1], 0)
    sx_last, _ = f2svg(drop_points[-1][1], 0)
    s.append(f'<line x1="{sx_first:.1f}" y1="{sy_bus:.1f}" x2="{sx_last:.1f}" y2="{sy_bus:.1f}" '
             f'stroke="{guide_c}" stroke-width="{SW(1.25)}" stroke-linecap="round" opacity="0.88"/>')
    s.append(f'<line x1="{sx_bm:.1f}" y1="{sy_bus:.1f}" x2="{sx_bm:.1f}" y2="{sy_apex:.1f}" '
             f'stroke="{guide_c}" stroke-width="{SW(1.4)}" stroke-linecap="round" opacity="0.92"/>')

    dx_c = 0.016 * vw
    brace_d = (
        f"M {sx_b0:.1f} {sy_tip:.1f} "
        f"C {sx_b0:.1f} {sy_arm:.1f}, {sx_b0 + 0.35 * dx_c:.1f} {sy_arm:.1f}, {sx_b0 + dx_c:.1f} {sy_arm:.1f} "
        f"L {sx_bm - dx_c:.1f} {sy_arm:.1f} "
        f"C {sx_bm - 0.35 * dx_c:.1f} {sy_arm:.1f}, {sx_bm:.1f} {sy_arm:.1f}, {sx_bm:.1f} {sy_apex:.1f} "
        f"C {sx_bm:.1f} {sy_arm:.1f}, {sx_bm + 0.35 * dx_c:.1f} {sy_arm:.1f}, {sx_bm + dx_c:.1f} {sy_arm:.1f} "
        f"L {sx_b1 - dx_c:.1f} {sy_arm:.1f} "
        f"C {sx_b1 - 0.35 * dx_c:.1f} {sy_arm:.1f}, {sx_b1:.1f} {sy_arm:.1f}, {sx_b1:.1f} {sy_tip:.1f}"
    )
    s.append(f'<path d="{brace_d}" fill="none" stroke="{guide_c}" stroke-width="{SW(1.45)}" '
             f'stroke-linecap="round" stroke-linejoin="round" opacity="0.92"/>')
    sx_ftxt, sy_ftxt = f2svg(brace_xm - 0.008, 0.5 * (y_bus + y_arm) + 0.001)
    s.append(multiline_svg(
        sx_ftxt, sy_ftxt,
        "Filtered to 8 open-data studies exceeding native-speaker vocabulary (>71,400 word forms)",
        7.4, guide_c, anchor="end", va="center", weight="bold"
    ))

    # ---- Panel (b) ----
    ch_b, b_x0, b_x1, b_y0, b_y1 = draw_axes_chrome(
        ax_b,
        list(range(0, 12001, 2000)),
        [f"{v:,}" for v in range(0, 12001, 2000)],
        "released sentences",
        "(b) Open-sourced dataset size\n",
        title_fs=9.8,
    )
    s.append(ch_b)
    for x, r in enumerate(rows_b):
        n_sent = r["released_sentences"]
        col = OPEN_C[r["openness_code"]]
        is_star = r["id"] in STAR_IDS
        lbl_txt = ("\u2605 " + r["label"]) if is_star else r["label"]
        bx0, by0 = d2svg(ax_b, x - 0.38, n_sent)
        bx1, by1 = d2svg(ax_b, x + 0.38, 0)
        bw, bh = bx1 - bx0, by1 - by0
        cx = 0.5 * (bx0 + bx1)
        s.append(f'<g class="f2-slot" data-id="{r["id"]}">')
        s.append(f'<title>{esc(r["label"])} \u2014 {esc(r["sentences_display"])} released sentences (click to inspect study)</title>')
        s.append(f'<rect class="f2-hit" x="{bx0 - 3:.1f}" y="{b_y0:.1f}" width="{bw + 6:.1f}" height="{b_y1 - b_y0 + 125:.1f}"/>')
        s.append(f'<rect class="f2-bar" x="{bx0:.1f}" y="{by0:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                 f'fill="{col}" fill-opacity="0.35" stroke="{col}" stroke-width="{SW(0.8)}"/>')
        _, vy = d2svg(ax_b, x, n_sent + 220)
        s.append(multiline_svg(cx, vy, r["sentences_display"], 7.3, "#1f2937",
                               anchor="middle", va="bottom", cls="f2-val"))
        _, ny = d2svg(ax_b, x, n_sent + 1150)
        s.append(multiline_svg(cx, ny, r["span_note"], 4.6, "#555555", anchor="middle", va="bottom"))
        s.append(f'<line x1="{cx:.1f}" y1="{b_y1:.1f}" x2="{cx:.1f}" y2="{b_y1 + 3.5:.1f}" '
                 f'stroke="#1f2937" stroke-width="{SW(0.8)}"/>')
        s.append(rot_xtick_svg(cx, b_y1 + 6.0, lbl_txt, 6.4))
        s.append("</g>")

    # ---- Panel (c) ----
    ch_c, c_x0, c_x1, c_y0, c_y1 = draw_axes_chrome(
        ax2,
        list(range(0, 101, 25)),
        [str(v) for v in range(0, 101, 25)],
        "word error rate (%)",
        "(c) Word error rate (online)\n"
        f"\u2605 {len(STAR_IDS)} studies satisfy: {STAR_CRITERION}",
        title_fs=9.8,
    )
    s.append(ch_c)
    for asr_v in (2.5, 5.8, 12.8):
        _, sy_l = d2svg(ax2, 0, asr_v)
        s.append(f'<line x1="{c_x0:.1f}" y1="{sy_l:.1f}" x2="{c_x1:.1f}" y2="{sy_l:.1f}" '
                 f'stroke="#7F7F7F" stroke-width="{SW(0.9)}" stroke-dasharray="5.5,2.8"/>')
    for asr_v, asr_lab, ly, lx_lead, t_obj in c_badges:
        sx_ld, sy_l0 = d2svg(ax2, lx_lead, asr_v)
        _, sy_l1 = d2svg(ax2, lx_lead, ly - 0.2)
        s.append(f'<line x1="{sx_ld:.1f}" y1="{sy_l0:.1f}" x2="{sx_ld:.1f}" y2="{sy_l1:.1f}" '
                 f'stroke="#999999" stroke-width="{SW(0.55)}"/>')
        bp = t_obj.get_bbox_patch().get_window_extent(renderer)
        s.append(f'<rect x="{SX(bp.x0):.1f}" y="{SY(bp.y1):.1f}" width="{bp.width * 0.5:.1f}" '
                 f'height="{bp.height * 0.5:.1f}" rx="2.5" fill="#ffffff" fill-opacity="0.88"/>')
        tx, ty = d2svg(ax2, 5.50, ly)
        s.append(multiline_svg(tx, ty, asr_lab, 5.6, "#666666", anchor="end", va="bottom"))
    s.append(multiline_svg(
        c_x0 + 0.98 * (c_x1 - c_x0), c_y0 + 0.015 * (c_y1 - c_y0),
        dagger_note, 6.0, "#555555", anchor="end", va="top"
    ))
    for x, r in enumerate(rows_cd):
        wmean = r["wer_mean"]
        wsd = r["wer_sd"]
        col = OPEN_C[r["openness_code"]]
        is_star = r["id"] in STAR_IDS
        lbl_txt = ("\u2605 " + r["label"]) if is_star else r["label"]
        bx0, by0 = d2svg(ax2, x - 0.38, wmean)
        bx1, by1 = d2svg(ax2, x + 0.38, 0)
        bw, bh = bx1 - bx0, by1 - by0
        cx = 0.5 * (bx0 + bx1)
        top = wmean + wsd if wsd is not None else wmean
        note = f"{wmean:.1f}\u00b1{wsd:.1f}" if wsd is not None else f"{wmean:.1f}"
        s.append(f'<g class="f2-slot" data-id="{r["id"]}">')
        s.append(f'<title>{esc(r["label"])} \u2014 online WER: {esc(note)}% (click to inspect study)</title>')
        s.append(f'<rect class="f2-hit" x="{bx0 - 3:.1f}" y="{c_y0:.1f}" width="{bw + 6:.1f}" height="{c_y1 - c_y0 + 125:.1f}"/>')
        s.append(f'<rect class="f2-bar" x="{bx0:.1f}" y="{by0:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                 f'fill="{col}" fill-opacity="0.35" stroke="{col}" stroke-width="{SW(0.8)}"/>')
        if wsd is not None:
            _, ey_hi = d2svg(ax2, x, wmean + wsd)
            _, ey_lo = d2svg(ax2, x, wmean - wsd)
            s.append(f'<line x1="{cx:.1f}" y1="{ey_hi:.1f}" x2="{cx:.1f}" y2="{ey_lo:.1f}" '
                     f'stroke="#333333" stroke-width="{SW(1.0)}"/>')
            s.append(f'<line x1="{cx - 2.8:.1f}" y1="{ey_hi:.1f}" x2="{cx + 2.8:.1f}" y2="{ey_hi:.1f}" '
                     f'stroke="#333333" stroke-width="{SW(1.0)}"/>')
            s.append(f'<line x1="{cx - 2.8:.1f}" y1="{ey_lo:.1f}" x2="{cx + 2.8:.1f}" y2="{ey_lo:.1f}" '
                     f'stroke="#333333" stroke-width="{SW(1.0)}"/>')
        _, vy = d2svg(ax2, x, top + 1.6)
        s.append(multiline_svg(cx, vy, note, 6.6, "#1f2937",
                               anchor="middle", va="bottom", cls="f2-val"))
        _, ny = d2svg(ax2, x, top + 7.0)
        s.append(multiline_svg(cx, ny, f"vocab {r['vocab_tag']}\n{r['wer_caliber']}", 4.6, "#555555", anchor="middle", va="bottom"))
        if is_star:
            _, sy_st = d2svg(ax2, x, top + 18.8)
            s.append(multiline_svg(cx, sy_st, "\u2605", 7.8, "#1f2937", anchor="middle", va="bottom"))
        s.append(f'<line x1="{cx:.1f}" y1="{c_y1:.1f}" x2="{cx:.1f}" y2="{c_y1 + 3.5:.1f}" '
                 f'stroke="#1f2937" stroke-width="{SW(0.8)}"/>')
        s.append(rot_xtick_svg(cx, c_y1 + 6.0, lbl_txt, 6.4))
        s.append("</g>")

    # ---- Panel (d) ----
    ch_d, d_x0, d_x1, d_y0, d_y1 = draw_axes_chrome(
        ax3,
        [2, 5, 10, 20, 50, 100, 200],
        ["2", "5", "10", "20", "50", "100", "200"],
        "words per minute",
        "(d) Communication speed (online)\nn/r: speed not reported",
        title_fs=9.8,
        minor_yticks=[3, 4, 6, 7, 8, 9, 30, 40, 60, 70, 80, 90, 300, 400],
    )
    s.append(ch_d)
    for spd_v in (160, 51.6, 36.2, 25.1, 10, 8):
        _, sy_l = d2svg(ax3, 0, spd_v)
        s.append(f'<line x1="{d_x0:.1f}" y1="{sy_l:.1f}" x2="{d_x1:.1f}" y2="{sy_l:.1f}" '
                 f'stroke="#7F7F7F" stroke-width="{SW(0.9)}" stroke-dasharray="5.5,2.8"/>')
    for spd_v, spd_lab, ly_d, lx_lead, t_obj in d_badges:
        if lx_lead is not None:
            lx_s, y0_s = d2svg(ax3, lx_lead, spd_v)
            _, y1_s = d2svg(ax3, lx_lead, ly_d * 0.99)
            s.append(f'<line x1="{lx_s:.1f}" y1="{y0_s:.1f}" x2="{lx_s:.1f}" y2="{y1_s:.1f}" '
                     f'stroke="#999999" stroke-width="{SW(0.55)}"/>')
        bp = t_obj.get_bbox_patch().get_window_extent(renderer)
        s.append(f'<rect x="{SX(bp.x0):.1f}" y="{SY(bp.y1):.1f}" width="{bp.width * 0.5:.1f}" '
                 f'height="{bp.height * 0.5:.1f}" rx="2.5" fill="#ffffff" fill-opacity="0.88"/>')
        tx, ty = d2svg(ax3, LX, ly_d)
        s.append(multiline_svg(tx, ty, spd_lab, 5.6, "#666666", anchor="end",
                               va="bottom"))
    s.append(multiline_svg(
        d_x0 + 0.98 * (d_x1 - d_x0), d_y0 + 0.015 * (c_y1 - c_y0),
        dagger_note, 6.0, "#555555", anchor="end", va="top"
    ))
    for x, r in enumerate(rows_cd):
        spd = r["speed_wpm_mean"]
        spdsd = r["speed_wpm_sd"]
        col = OPEN_C[r["openness_code"]]
        is_star = r["id"] in STAR_IDS
        lbl_txt = ("\u2605 " + r["label"]) if is_star else r["label"]
        bx0, _ = d2svg(ax3, x - 0.38, 1.5)
        bx1, by1 = d2svg(ax3, x + 0.38, 1.5)
        bw = bx1 - bx0
        cx = 0.5 * (bx0 + bx1)
        s.append(f'<g class="f2-slot" data-id="{r["id"]}">')
        if spd is None:
            s.append(f'<title>{esc(r["label"])} \u2014 speed not reported (click to inspect study)</title>')
            s.append(f'<rect class="f2-hit" x="{bx0 - 3:.1f}" y="{d_y0:.1f}" width="{bw + 6:.1f}" height="{d_y1 - d_y0 + 125:.1f}"/>')
            _, nry = d2svg(ax3, x, 1.75)
            s.append(multiline_svg(cx, nry, "n/r", 5.6, "#777777", anchor="middle", va="bottom", cls="f2-val"))
        else:
            _, by0 = d2svg(ax3, x - 0.38, spd)
            bh = by1 - by0
            top = spd + spdsd if spdsd is not None else spd
            note = f"{spd:.1f}\u00b1{spdsd:.1f}" if spdsd is not None else f"{spd:.1f}"
            s.append(f'<title>{esc(r["label"])} \u2014 online speed: {esc(note)} wpm (click to inspect study)</title>')
            s.append(f'<rect class="f2-hit" x="{bx0 - 3:.1f}" y="{d_y0:.1f}" width="{bw + 6:.1f}" height="{d_y1 - d_y0 + 125:.1f}"/>')
            s.append(f'<rect class="f2-bar" x="{bx0:.1f}" y="{by0:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                     f'fill="{col}" fill-opacity="0.35" stroke="{col}" stroke-width="{SW(0.8)}"/>')
            if spdsd is not None:
                _, ey_hi = d2svg(ax3, x, spd + spdsd)
                _, ey_lo = d2svg(ax3, x, spd - spdsd)
                s.append(f'<line x1="{cx:.1f}" y1="{ey_hi:.1f}" x2="{cx:.1f}" y2="{ey_lo:.1f}" '
                         f'stroke="#333333" stroke-width="{SW(1.0)}"/>')
                s.append(f'<line x1="{cx - 2.8:.1f}" y1="{ey_hi:.1f}" x2="{cx + 2.8:.1f}" y2="{ey_hi:.1f}" '
                         f'stroke="#333333" stroke-width="{SW(1.0)}"/>')
                s.append(f'<line x1="{cx - 2.8:.1f}" y1="{ey_lo:.1f}" x2="{cx + 2.8:.1f}" y2="{ey_lo:.1f}" '
                         f'stroke="#333333" stroke-width="{SW(1.0)}"/>')
            _, vy = d2svg(ax3, x, top * 1.07)
            s.append(multiline_svg(cx, vy, note, 6.8, "#1f2937",
                                   anchor="middle", va="bottom", cls="f2-val"))
            _, ny = d2svg(ax3, x, top * 1.32)
            s.append(multiline_svg(cx, ny, f"vocab {r['vocab_tag']}\n{r['speed_caliber']}", 4.6, "#555555", anchor="middle", va="bottom"))
        s.append(f'<line x1="{cx:.1f}" y1="{d_y1:.1f}" x2="{cx:.1f}" y2="{d_y1 + 3.5:.1f}" '
                 f'stroke="#1f2937" stroke-width="{SW(0.8)}"/>')
        s.append(rot_xtick_svg(cx, d_y1 + 6.0, lbl_txt, 6.4))
        s.append("</g>")

    # ---- Second Green Funnel (Panel c 6 brain-to-text papers -> Row 3 Panels e-g) ----
    b2t_keys = {
        "Willett et al., 2021", "Willett et al., 2023", "Fan et al., 2023",
        "Card et al., 2024", "Jude et al., 2026a", "Jude et al., 2026b",
    }
    b2t_idx = [i for i, r in enumerate(rows_cd) if r["study_key"] in b2t_keys]
    drop_pts2 = []
    min_lbl_y0_2 = 1.0
    for i, lbl in enumerate(ax2.get_xticklabels()):
        bb_c = inv_fig.transform_bbox(lbl.get_window_extent(renderer))
        if bb_c.y0 < min_lbl_y0_2:
            min_lbl_y0_2 = bb_c.y0
        if i in b2t_idx:
            x_anchor_c = 0.5 * (bb_c.x0 + bb_c.x1)
            bar_x_c = inv_fig.transform(ax2.transData.transform((i, 0)))[0]
            x_pt_c = 0.65 * bar_x_c + 0.35 * x_anchor_c
            drop_pts2.append((rows_cd[i]["id"], x_pt_c, bb_c.y0 - 0.0035))

    title_y1_3 = max(
        inv_fig.transform_bbox(ax.title.get_window_extent(renderer)).y1
        for ax in (ax_e, ax_f, ax_g)
    )
    brace2_x0 = ax_e.get_position().x0
    brace2_x1 = ax_g.get_position().x1
    brace2_xm = 0.5 * (brace2_x0 + brace2_x1)

    # Match the second funnel's stem length, brace height, and title clearance to the first.
    y_tip2 = title_y1_3 + (y_tip - title_y1)
    y_arm2 = y_tip2 + (y_arm - y_tip)
    y_apex2 = y_arm2 + (y_apex - y_arm)
    y_bus2 = min(min_lbl_y0_2 - 0.008, y_apex2 + (y_bus - y_apex))

    _, sy_bus2 = f2svg(0, y_bus2)
    _, sy_apex2 = f2svg(0, y_apex2)
    _, sy_arm2 = f2svg(0, y_arm2)
    _, sy_tip2 = f2svg(0, y_tip2)
    sx_b20, _ = f2svg(brace2_x0, 0)
    sx_b21, _ = f2svg(brace2_x1, 0)
    sx_b2m, _ = f2svg(brace2_xm, 0)

    for sid_c, x_pt_c, y_top_c in drop_pts2:
        sx_pt_c, sy_top_c = f2svg(x_pt_c, y_top_c)
        s.append(f'<g class="f2-drop" data-id="{sid_c}">')
        s.append(f'<line x1="{sx_pt_c:.1f}" y1="{sy_top_c:.1f}" x2="{sx_pt_c:.1f}" y2="{sy_bus2:.1f}" '
                 f'stroke="{guide_c}" stroke-width="{SW(1.15)}" stroke-linecap="round" opacity="0.85"/>')
        s.append(f'<circle cx="{sx_pt_c:.1f}" cy="{sy_top_c:.1f}" r="2.4" fill="{guide_c}" opacity="0.9"/>')
        s.append("</g>")

    sx2_first, _ = f2svg(drop_pts2[0][1], 0)
    sx2_last, _ = f2svg(drop_pts2[-1][1], 0)
    s.append(f'<line x1="{sx2_first:.1f}" y1="{sy_bus2:.1f}" x2="{sx2_last:.1f}" y2="{sy_bus2:.1f}" '
             f'stroke="{guide_c}" stroke-width="{SW(1.25)}" stroke-linecap="round" opacity="0.88"/>')
    s.append(f'<line x1="{sx_b2m:.1f}" y1="{sy_bus2:.1f}" x2="{sx_b2m:.1f}" y2="{sy_apex2:.1f}" '
             f'stroke="{guide_c}" stroke-width="{SW(1.4)}" stroke-linecap="round" opacity="0.92"/>')

    brace2_d = (
        f"M {sx_b20:.1f} {sy_tip2:.1f} "
        f"C {sx_b20:.1f} {sy_arm2:.1f}, {sx_b20 + 0.35 * dx_c:.1f} {sy_arm2:.1f}, {sx_b20 + dx_c:.1f} {sy_arm2:.1f} "
        f"L {sx_b2m - dx_c:.1f} {sy_arm2:.1f} "
        f"C {sx_b2m - 0.35 * dx_c:.1f} {sy_arm2:.1f}, {sx_b2m:.1f} {sy_arm2:.1f}, {sx_b2m:.1f} {sy_apex2:.1f} "
        f"C {sx_b2m:.1f} {sy_arm2:.1f}, {sx_b2m + 0.35 * dx_c:.1f} {sy_arm2:.1f}, {sx_b2m + dx_c:.1f} {sy_arm2:.1f} "
        f"L {sx_b21 - dx_c:.1f} {sy_arm2:.1f} "
        f"C {sx_b21 - 0.35 * dx_c:.1f} {sy_arm2:.1f}, {sx_b21:.1f} {sy_arm2:.1f}, {sx_b21:.1f} {sy_tip2:.1f}"
    )
    s.append(f'<path d="{brace2_d}" fill="none" stroke="{guide_c}" stroke-width="{SW(1.45)}" '
             f'stroke-linecap="round" stroke-linejoin="round" opacity="0.92"/>')
    sx_ftxt2, sy_ftxt2 = f2svg(brace2_xm - 0.008, 0.5 * (y_bus2 + y_arm2) + 0.001)
    s.append(multiline_svg(
        sx_ftxt2, sy_ftxt2,
        "6 brain-to-text papers",
        7.4, guide_c, anchor="end", va="center", weight="bold"
    ))

    # ---- Row 3: Panels (e), (f), (g) — original-paper phase diagrams ----
    def _phase_marker_svg(marker: str, cx: float, cy: float, r: float,
                          sw: float, opacity: float, cls: str) -> str:
        op_attr = f' opacity="{opacity:.2f}"' if opacity < 0.99 else ""
        if marker == "o":
            return (f'<circle class="{cls}" cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.2f}" '
                    f'fill="none" stroke="{c_open}" stroke-width="{sw:.2f}"{op_attr}/>')
        if marker == "s":
            side = r * 1.78
            return (f'<rect class="{cls}" x="{cx - 0.5 * side:.1f}" y="{cy - 0.5 * side:.1f}" '
                    f'width="{side:.2f}" height="{side:.2f}" '
                    f'fill="none" stroke="{c_open}" stroke-width="{sw:.2f}"{op_attr}/>')
        if marker == "D":
            d = r * 1.24
            pts = f"{cx:.1f},{cy - d:.1f} {cx + d:.1f},{cy:.1f} {cx:.1f},{cy + d:.1f} {cx - d:.1f},{cy:.1f}"
            return (f'<polygon class="{cls}" points="{pts}" '
                    f'fill="none" stroke="{c_open}" stroke-width="{sw:.2f}"{op_attr}/>')
        if marker == "^":
            pts = _poly_pts(cx, cy, r * 1.26, 3, rot_deg=90.0)
            return (f'<polygon class="{cls}" points="{pts}" '
                    f'fill="none" stroke="{c_open}" stroke-width="{sw:.2f}"{op_attr}/>')
        raise ValueError(f"Unsupported phase marker {marker!r}")

    for (ax_p, pdata, series, xkey, curve_x_max, lim, exp_v, ticks_p,
         leg_loc, leg_anchor, nolm_spec, diag_spec, xlab_p, ylab_p, title_p) in phase_specs:
        ch_p, p_x0, p_x1, p_y0, p_y1 = draw_axes_chrome(
            ax_p, ticks_p, [str(v) for v in ticks_p], ylab_p, title_p, title_fs=9.8
        )
        s.append(ch_p)
        # X-axis ticks & xlabel
        for xv in ticks_p:
            sx_t, _ = d2svg(ax_p, xv, 0)
            s.append(f'<line x1="{sx_t:.1f}" y1="{p_y1:.1f}" x2="{sx_t:.1f}" y2="{p_y1 + 3.5:.1f}" '
                     f'stroke="#1f2937" stroke-width="{SW(0.8)}"/>')
            s.append(f'<text x="{sx_t:.1f}" y="{p_y1 + 14.5:.1f}" font-size="{9.0 * PT:.2f}" '
                     f'fill="#1f2937" text-anchor="middle">{xv}</text>')
        xl_bb = ax_p.xaxis.label.get_window_extent(renderer)
        xl_x = 0.5 * (p_x0 + p_x1)
        xl_y = SY(0.5 * (xl_bb.y0 + xl_bb.y1))
        s.append(f'<text x="{xl_x:.1f}" y="{xl_y:.1f}" font-size="{9.0 * PT:.2f}" fill="#1f2937" '
                 f'text-anchor="middle" dominant-baseline="central">{esc(xlab_p)}</text>')

        # Diagonal WER = PER / WER = CER
        dx0_s, dy0_s = d2svg(ax_p, 0.0, 0.0)
        dx1_s, dy1_s = d2svg(ax_p, lim, lim)
        s.append(f'<line x1="{dx0_s:.1f}" y1="{dy0_s:.1f}" x2="{dx1_s:.1f}" y2="{dy1_s:.1f}" '
                 f'stroke="{c_diag}" stroke-width="{SW(1.05)}" stroke-dasharray="5.5,3.5"/>')

        # No-LM baseline curve
        c_pts = []
        for k in range(200):
            xc = curve_x_max * k / 199.0
            yc = 100.0 * (1.0 - (1.0 - xc / 100.0) ** exp_v)
            px_s, py_s = d2svg(ax_p, xc, yc)
            c_pts.append(f"{px_s:.1f},{py_s:.1f}")
        s.append(f'<polyline points="{" ".join(c_pts)}" fill="none" stroke="{c_guide}" '
                 f'stroke-width="{SW(1.05)}" stroke-dasharray="7.0,2.8,1.8,2.8"/>')

        # Annotations: no-LM formula & rotated diagonal label
        nl_x, nl_y = d2svg(ax_p, nolm_spec[0], nolm_spec[1])
        s.append(multiline_svg(nl_x, nl_y, nolm_spec[2], 8.2, "#666666", anchor="start", va="top"))
        dg_x, dg_y = d2svg(ax_p, diag_spec[0], diag_spec[1])
        dg_fs = 8.2 * PT
        s.append(f'<g transform="translate({dg_x:.1f},{dg_y:.1f}) rotate(-45)">'
                 f'<text x="0" y="{0.82 * dg_fs:.1f}" font-size="{dg_fs:.2f}" '
                 f'fill="#777777" text-anchor="start">{esc(diag_spec[2])}</text></g>')

        # Legend box (background + title + interactive per-series rows)
        leg_obj = ax_p.get_legend()
        lbb = leg_obj.get_window_extent(renderer)
        lx0, lx1 = SX(lbb.x0), SX(lbb.x1)
        ly0, ly1 = SY(lbb.y1), SY(lbb.y0)
        s.append(f'<rect x="{lx0:.1f}" y="{ly0:.1f}" width="{lx1 - lx0:.1f}" height="{ly1 - ly0:.1f}" '
                 f'rx="4" fill="#ffffff" fill-opacity="0.90"/>')
        ltitle = leg_obj.get_title()
        lt_bb = ltitle.get_window_extent(renderer)
        s.append(f'<text x="{SX(lt_bb.x0):.1f}" y="{SY(0.5 * (lt_bb.y0 + lt_bb.y1)):.1f}" '
                 f'font-size="{7.6 * PT:.2f}" fill="#1f2937" text-anchor="start" '
                 f'dominant-baseline="central">{esc(ltitle.get_text())}</text>')

        metric_lbl = xkey.upper()
        for (name_p, m_p, lab_base), leg_txt in zip(series, leg_obj.get_texts()):
            v_p = pdata[name_p]
            sid_p = v_p["id"]
            n_days = len(v_p["sessions"])
            tbb = leg_txt.get_window_extent(renderer)
            row_y = SY(0.5 * (tbb.y0 + tbb.y1))
            row_tx = SX(tbb.x0)
            row_mx = lx0 + 14.0
            s.append(f'<g class="f2-slot" data-id="{sid_p}">')
            s.append(f'<title>{esc(lab_base)} \u2014 pooled {metric_lbl} {v_p["pooled"][xkey]:.2f}%, '
                     f'WER {v_p["pooled"]["wer"]:.2f}% ({n_days} days; click to inspect study)</title>')
            # Interactive legend row
            s.append(f'<rect class="f2-hit" x="{lx0:.1f}" y="{row_y - 9.0:.1f}" '
                     f'width="{lx1 - lx0:.1f}" height="18.0"/>')
            s.append(_phase_marker_svg(m_p, row_mx, row_y, 4.6, SW(1.2), 1.0, "f2-pt-pool"))
            s.append(f'<text class="f2-leg-lbl" x="{row_tx:.1f}" y="{row_y:.1f}" '
                     f'font-size="{7.6 * PT:.2f}" fill="#1f2937" text-anchor="start" '
                     f'dominant-baseline="central">{esc(leg_txt.get_text())}</text>')
            # Day-level scatter markers
            for d_p in v_p["sessions"]:
                px_s, py_s = d2svg(ax_p, d_p[xkey], d_p["wer"])
                s.append(f'<g><title>{esc(lab_base)} \u2014 {esc(d_p["session"])} '
                         f'(n={d_p["n"]}): raw {metric_lbl} {d_p[xkey]:.2f}%, '
                         f'WER {d_p["wer"]:.2f}%</title>')
                s.append(f'<circle class="f2-hit" cx="{px_s:.1f}" cy="{py_s:.1f}" r="8.5"/>')
                s.append(_phase_marker_svg(m_p, px_s, py_s, 4.6, SW(1.1), 0.48, "f2-pt-day"))
                s.append("</g>")
            # Pooled marker (larger, full opacity)
            px_pl, py_pl = d2svg(ax_p, v_p["pooled"][xkey], v_p["pooled"]["wer"])
            s.append(f'<g><title>{esc(lab_base)} \u2014 pooled ({n_days} days): '
                     f'raw {metric_lbl} {v_p["pooled"][xkey]:.2f}%, '
                     f'WER {v_p["pooled"]["wer"]:.2f}%</title>')
            s.append(f'<circle class="f2-hit" cx="{px_pl:.1f}" cy="{py_pl:.1f}" r="12.5"/>')
            s.append(_phase_marker_svg(m_p, px_pl, py_pl, 8.6, SW(2.0), 1.0, "f2-pt-pool"))
            s.append("</g>")
            s.append("</g>")

    plt.close(fig)
    return "\n".join(s), vw, vh, len(rows_a)


def _poly_pts(cx: float, cy: float, r: float, n: int, rot_deg: float = 90.0) -> str:
    """Build an SVG polygon ``points`` attribute for a regular n-gon.

    Parameters
    ----------
    cx, cy : float
        Center coordinates of the polygon in SVG user units.
    r : float
        Circumscribed radius of the polygon.
    n : int
        Number of polygon vertices (3 = triangle, 5 = pentagon, 6 = hexagon).
    rot_deg : float, default=90.0
        Rotation of the first vertex counter-clockwise from the +x axis, in degrees.

    Returns
    -------
    str
        Space-separated ``x,y`` vertex list suitable for a ``<polygon points>``
        attribute.
    """
    pts = []
    for i in range(n):
        a = math.radians(rot_deg + i * 360.0 / n)
        pts.append(f"{cx + r * math.cos(a):.2f},{cy - r * math.sin(a):.2f}")
    return " ".join(pts)


def _build_chrome_svg(geom: dict[str, Any]) -> str:
    """Render the static SVG chrome (axis, tracks, legends, notes) for the HTML edition.

    Parameters
    ----------
    geom : dict of str to Any
        Geometry payload captured from the Matplotlib pass, including the data
        limits (``x0``, ``x1``, ``y0``, ``y1``), SVG extents (``sx0``, ``sx1``,
        ``sy0``, ``sy1``), lane track rows, and the seven equalized legend boxes.

    Returns
    -------
    str
        Concatenated SVG markup for every non-study element of the interactive
        figure, expressed in 0.5-scale pixel coordinates.
    """
    oc = {"open": "#00A087", "partial": "#c07f00", "closed": "#cc3324",
          "unknown": "#7F7F7F", "reanalysis": "#7B3294"}
    kx = (geom["sx1"] - geom["sx0"]) / (geom["x1"] - geom["x0"])
    ky = (geom["sy0"] - geom["sy1"]) / (geom["y1"] - geom["y0"])

    def X(v):
        return geom["sx0"] + (v - geom["x0"]) * kx

    def Y(v):
        # sy1 is the SVG y of data-y0 (bottom); ky is negative so data grows upward
        return geom["sy1"] + (v - geom["y0"]) * ky

    PT = 1.3889  # svg units per pt at 200 dpi, 0.5 scale
    SW = lambda pt: round(pt * PT, 2)
    s = []

    s.append(f'<rect x="0" y="0" width="{geom["sx1"] + 8:.0f}" height="{geom["sy1"] + 8:.0f}" fill="#ffffff"/>')

    # Year axis: starts exactly on the 2021 tick; dark through the last full
    # dated year, then a light-gray runway to axis_end (skipped when the two
    # meet on the 2027 tick, the case since 2026-12-21)
    ax0, ax_dark, ax_end = geom["axis_x0"], geom["axis_dark_end"], geom["axis_end"]
    s.append(f'<line x1="{X(ax0):.1f}" y1="{Y(geom["yax"]):.1f}" '
             f'x2="{X(ax_dark):.1f}" y2="{Y(geom["yax"]):.1f}" stroke="#6b7280" stroke-width="{SW(1.2)}"/>')
    if ax_end > ax_dark + 1e-9:
        s.append(f'<line x1="{X(ax_dark):.1f}" y1="{Y(geom["yax"]):.1f}" '
                 f'x2="{X(ax_end):.1f}" y2="{Y(geom["yax"]):.1f}" stroke="#c3c9d1" stroke-width="{SW(1.2)}"/>')
    for yr in range(int(ax0), int(ax_end) + 1):
        runway = yr > ax_dark
        s.append(f'<line x1="{X(yr):.1f}" y1="{Y(geom["yax"]):.1f}" '
                 f'x2="{X(yr):.1f}" y2="{Y(geom["yax"] - 0.15):.1f}" '
                 f'stroke="{"#c3c9d1" if runway else "#6b7280"}" stroke-width="{SW(1.2)}"/>')
        s.append(f'<text x="{X(yr):.1f}" y="{Y(-4.13):.1f}" font-size="{YEAR_FS * PT:.1f}" fill="{"#9aa3af" if runway else "#6b7280"}" '
                 f'text-anchor="middle" dominant-baseline="central">{yr}</text>')

    # Lane tracks (end on the 2027 tick with the year axis, 2026-12-21)
    lane_label = {"speech": "Speech", "typing": "Typing", "handwriting": "Handwriting"}
    for lane, ty in geom["tracks"].items():
        s.append(f'<line x1="{X(geom["axis_x0"]):.1f}" y1="{Y(ty):.1f}" x2="{X(geom["axis_end"]):.1f}" '
                 f'y2="{Y(ty):.1f}" stroke="#e2e6ec" stroke-width="{SW(1.6)}"/>')
        s.append(f'<text x="{X(geom["x0"] - 0.18):.1f}" y="{Y(ty):.1f}" font-size="{LANE_FS * PT:.1f}" '
                 f'font-weight="bold" fill="#4b5563" text-anchor="end" dominant-baseline="central">'
                 f'{lane_label[lane]}</text>')

    # Legend boxes (clickable rows mirror the 7 figure legends; the decoded-output
    # and task-instruction boxes intentionally expose exactly two toggle options)
    def marker_svg(kind, color, cx, cy):
        if kind == "solid-circle":
            return (f'<circle cx="{cx}" cy="{cy}" r="5" fill="{color}" stroke="white" stroke-width="1"/>')
        if kind == "hollow-circle":
            return (f'<circle cx="{cx}" cy="{cy}" r="3.6" fill="white" stroke="{color}" stroke-width="1.8"/>')
        if kind == "solid-square":
            return (f'<rect x="{cx - 4}" y="{cy - 4}" width="8" height="8" fill="{color}" '
                    f'stroke="white" stroke-width="1"/>')
        if kind == "solid-hex":
            return f'<polygon points="{_poly_pts(cx, cy, 5, 6, 90)}" fill="{color}" stroke="white" stroke-width="1"/>'
        if kind == "solid-tri-v":
            return f'<polygon points="{_poly_pts(cx, cy, 5, 3, -90)}" fill="{color}" stroke="white" stroke-width="1"/>'
        if kind == "solid-tri-up":
            return f'<polygon points="{_poly_pts(cx, cy, 5.2, 3, 90)}" fill="{color}" stroke="white" stroke-width="1"/>'
        if kind == "hollow-tri-up":
            return (f'<polygon points="{_poly_pts(cx, cy, 4.4, 3, 90)}" fill="white" '
                    f'stroke="{color}" stroke-width="1"/>')
        if kind == "solid-diamond":
            return f'<polygon points="{_poly_pts(cx, cy, 4.6, 4, 90)}" fill="{color}" stroke="{color}" stroke-width="0.8"/>'
        if kind == "hollow-diamond":
            return (f'<polygon points="{_poly_pts(cx, cy, 4.6, 4, 90)}" fill="white" '
                    f'stroke="{color}" stroke-width="1"/>')
        if kind == "solid-pentagon":
            return f'<polygon points="{_poly_pts(cx, cy, 5, 5, 90)}" fill="{color}" stroke="{color}" stroke-width="0.8"/>'
        if kind == "hollow-pentagon":
            return (f'<polygon points="{_poly_pts(cx, cy, 5, 5, 90)}" fill="white" '
                    f'stroke="{color}" stroke-width="1"/>')
        if kind == "rule":
            # sample of the cross-subject rule: a markersize-15 "_" legend marker
            half = 0.5 * 15 * PT
            return (f'<line x1="{cx - half:.1f}" y1="{cy:.1f}" x2="{cx + half:.1f}" y2="{cy:.1f}" '
                    f'stroke="{color}" stroke-width="{SW(XSUB_LW)}"/>')
        if kind == "star":
            pts = []
            for k in range(10):
                r_k = 5.0 if k % 2 == 0 else 2.05
                ang = math.pi / 2 + k * math.pi / 5
                pts.append(f"{cx + r_k * math.cos(ang):.2f} {cy - r_k * math.sin(ang):.2f}")
            return (f'<polygon points="{" ".join(pts)}" fill="{color}" '
                    f'stroke="{color}" stroke-width="0.8"/>')
        raise ValueError(kind)

    GRAY = "#7F7F7F"
    LEG_DEFS = [
        ("data_availability", "data availability", [
            ("solid-circle", oc["open"], "open data", "open"),
            ("solid-circle", oc["partial"], "data on request", "partial"),
            ("solid-circle", oc["closed"], "closed data", "closed"),
            ("solid-circle", oc["unknown"], "preprint", "unknown"),
            ("solid-circle", oc["reanalysis"], "reanalysis on open data", "reanalysis"),
        ]),
        ("decoding_mode", "decoding mode", [
            ("solid-circle", GRAY, "online", "online"),
            ("hollow-circle", GRAY, "offline", "offline"),
        ]),
        ("electrode", "electrode type", [
            ("solid-circle", GRAY, "ECoG", "ecog"),
            ("solid-square", GRAY, "Utah array", "utah"),
            ("solid-hex", GRAY, "flexible polymer intracortical probe", "thin_film"),
            ("solid-tri-v", GRAY, "microwire array", "microwire"),
        ]),
        ("speech_ability", "speech ability", [
            ("solid-tri-up", "#1a1a1a", "participants who can speak naturally", "intact"),
            ("hollow-tri-up", GRAY, "participants who have vocal paralysis", "paralysis"),
        ]),
        ("task_instruction", "task instruction", [
            ("solid-diamond", "#1a1a1a", "inner speech", "inner"),
            ("hollow-diamond", "#1a1a1a", "overt/mouthing/intended", "intended"),
        ]),
        ("decoded_output", "decoded output", [
            ("solid-pentagon", "#1a1a1a", "brain-to-voice", "voice"),
            ("hollow-pentagon", "#1a1a1a", "brain-to-text", "text"),
        ]),
        ("model_scope", "Cross-Subject", [
            ("rule", XSUB_C, XSUB_LABEL, "few"),
        ]),
        # display-only key on the second legend row: the pinned-study
        # criterion (toggle it with the pinned-only button above the figure)
        ("pinned_study", "above eye-typing benchmark", [
            ("star", "#1a1a1a", STAR_CRITERION, None),
        ]),
    ]

    # Legend replica: boxes come from measured geometry (auto-scaled by the
    # figure fonts); text sizes and internal offsets must scale to match.
    leg_k = LEG_FS / 7.8
    t_fs, l_fs = 7.4 * leg_k * PT, LEG_FS * PT
    for (dim, title, rows), box in zip(LEG_DEFS, geom["legend_boxes"]):
        bx, by, bw, bh = box["x"], box["y"], box["w"], box["h"]
        clickable = dim != "pinned_study"
        head = (f'<g class="legend" data-dim="{dim}">' if clickable
                else '<g class="legend" style="cursor:default">')
        g = [head,
             f'<rect class="frame" x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="10" '
             f'fill="white" fill-opacity="0.97" stroke="#e2e6ec"/>',
             f'<text class="lg-title" x="{bx + 12 * leg_k:.1f}" y="{by + 15 * leg_k:.1f}" font-size="{t_fs:.1f}" '
             f'font-weight="bold" letter-spacing="0.8" fill="#8a93a0">{title.upper()}</text>']
        ry = by + 32 * leg_k
        for kind, color, label, val in rows:
            marker, text = marker_svg(kind, color, bx + 17 * leg_k, ry), (
                f'<text x="{bx + 30 * leg_k:.1f}" y="{ry:.1f}" font-size="{l_fs:.1f}" fill="#374151" '
                f'dominant-baseline="central">{label}</text>')
            if clickable:
                g.append(f'<g class="lg-row" data-dim="{dim}" data-val="{val}">')
                g.extend((marker, text))
                g.append('</g>')
            else:
                g.extend((marker, text))
            ry += 15.5 * leg_k
        g.append('</g>')
        s.extend(g)

    # Per-lane totals (JS keeps them in sync with the filter), under the lane
    # name at the left edge. SVG y is the text baseline, so add the ascent to
    # land the ink top where the static figure's va="top" anchor puts it.
    for lane, ty in geom["tracks"].items():
        lt_y = Y(ty - LANE_TOTAL_DY) + 0.76 * LANE_TOTAL_FS * PT
        s.append(f'<text id="lt-{lane}" x="{X(geom["x0"] - 0.18):.1f}" y="{lt_y:.1f}" '
                 f'font-size="{LANE_TOTAL_FS * PT:.1f}" font-weight="bold" fill="#3C5488" text-anchor="end"></text>')

    # Empty-state message (topmost)
    mid_x = 0.5 * (geom["sx0"] + geom["sx1"])
    mid_y = 0.5 * (geom["sy0"] + geom["sy1"])
    s.append(f'<g id="empty-msg" style="display:none">'
             f'<text x="{mid_x:.0f}" y="{mid_y:.0f}" font-size="16" fill="#8a93a0" '
             f'text-anchor="middle">No studies match the current filters</text></g>')
    return "\n".join(s)


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ · Interactive Edition</title>
<style>
  :root {
    --ink: #1f2937; --muted: #6b7280; --faint: #9aa3af;
    --line: #e5e7eb; --canvas: #f5f6f8; --card: #ffffff;
    --accent: #0f4c81; --accent-soft: rgba(15, 76, 129, .08);
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body { margin: 0; background: var(--canvas); color: var(--ink);
         font: 14px/1.45 "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif;
         -webkit-font-smoothing: antialiased; }
  .wrap { max-width: 1600px; margin: 0 auto; padding: 0 28px 80px; }

  /* ---------- header ---------- */
  header { position: sticky; top: 0; z-index: 50; background: rgba(245, 246, 248, .92);
           backdrop-filter: blur(6px); border-bottom: 1px solid var(--line);
           margin: 0 -28px; padding: 12px 28px; }
  .head-row { display: flex; flex-wrap: wrap; align-items: baseline; gap: 8px 18px; max-width: 1600px; margin: 0 auto; }
  h1 { font-size: 17px; font-weight: 650; margin: 0; letter-spacing: .01em; }
  .head-tools { margin-left: auto; display: flex; gap: 10px; align-items: center; }
  .stat { background: var(--card); border: 1px solid var(--line); border-radius: 999px;
          padding: 3px 12px; font-size: 12px; color: var(--muted); white-space: nowrap; }
  .stat b { color: var(--ink); font-weight: 650; }
  #search { border: 1px solid var(--line); border-radius: 999px; padding: 5px 14px;
            font-size: 12.5px; width: 230px; background: var(--card); color: var(--ink); outline: none; }
  #search:focus { border-color: var(--accent); }
  #reset { border: 1px solid var(--line); background: var(--card); border-radius: 999px;
           padding: 5px 14px; font-size: 12.5px; color: var(--muted); cursor: pointer; }
  #reset:hover { color: var(--ink); border-color: var(--faint); }

  /* ---------- filter bar ---------- */
  #panel { background: var(--card); border: 1px solid var(--line); border-radius: 14px;
           margin: 18px 0; padding: 14px 18px 10px; }
  .groups { display: flex; flex-wrap: wrap; gap: 10px 30px; }
  .fgroup { display: flex; flex-direction: column; gap: 5px; }
  .fg-title { font-size: 10.5px; font-weight: 700; letter-spacing: .08em;
              text-transform: uppercase; color: var(--faint); }
  .chips { display: flex; flex-wrap: wrap; gap: 5px; }
  .chip { display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--line);
          background: #fafbfc; color: var(--muted); border-radius: 999px;
          padding: 2.5px 11px; font-size: 12px; cursor: pointer; user-select: none;
          transition: all .12s ease; }
  .chip:hover { border-color: var(--faint); color: var(--ink); }
  .chip.on { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); font-weight: 600; }
  .chip .sw { width: 9px; height: 9px; border-radius: 50%; flex: none; }
  .chip .mg { font-size: 11px; flex: none; opacity: .85; }
  .date-range { display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--line);
                background: #fafbfc; border-radius: 999px; padding: 2px 11px; font-size: 12px;
                color: var(--muted); transition: all .12s ease; }
  .date-range:hover { border-color: var(--faint); }
  .date-range:focus-within { border-color: var(--accent); color: var(--ink); }
  .date-range.filtered { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }
  .date-range input[type="date"] { border: none; background: transparent; color: var(--ink);
                                   font: inherit; font-size: 12px; padding: 0; outline: none;
                                   cursor: pointer; }
  .date-range.filtered input[type="date"] { color: var(--accent); font-weight: 600; }
  .date-sep { color: var(--faint); user-select: none; }
  #date-clear { border: none; background: none; color: var(--muted); font-size: 14px;
                line-height: 1; padding: 0 2px; cursor: pointer; display: none; }
  #date-clear:hover { color: var(--ink); }
  .date-range.filtered #date-clear { display: inline-block; color: var(--accent); }

  /* ---------- view mode ---------- */
  .bottom-row { display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
                border-top: 1px solid var(--line); margin-top: 12px; padding-top: 10px; }
  .mode-lbl { font-size: 10.5px; font-weight: 700; letter-spacing: .08em;
              text-transform: uppercase; color: var(--faint); }
  #modebar { display: inline-flex; border: 1px solid var(--line); border-radius: 999px; overflow: hidden; }
  #modebar button { border: none; background: transparent; padding: 4px 14px; font-size: 12px;
                    color: var(--muted); cursor: pointer; }
  #modebar button + button { border-left: 1px solid var(--line); }
  #modebar button.on { background: var(--accent); color: #fff; font-weight: 600; }
  #pinned-only-btn { border: 1px solid rgba(0, 107, 89, .38); background: rgba(0, 160, 135, .08);
                     color: #005f4f; border-radius: 999px; padding: 4px 14px; font-size: 12px;
                     font-weight: 600; cursor: pointer; transition: all .12s ease; }
  #pinned-only-btn:hover { border-color: #006b59; background: rgba(0, 160, 135, .15); }
  #pinned-only-btn.on { background: #006b59; border-color: #006b59; color: #fff; }
  .ext-links { margin-left: auto; display: flex; flex-wrap: wrap; gap: 8px; }
  .nav-pill { display: inline-flex; align-items: center; gap: 4px; border: 1px solid var(--line);
              background: #fafbfc; color: var(--accent); border-radius: 999px; padding: 4px 13px;
              font-size: 12px; font-weight: 600; text-decoration: none; transition: all .12s ease; }
  .nav-pill:hover { border-color: var(--accent); background: var(--accent-soft); }

  /* ---------- figure ---------- */
  #figbox, #benchbox { position: relative; background: var(--card); border: 1px solid var(--line); border-radius: 14px;
                       padding: 10px 10px 4px; }
  #figbox:fullscreen, #figbox:-webkit-full-screen, #figbox.is-fullscreen,
  #benchbox:fullscreen, #benchbox:-webkit-full-screen, #benchbox.is-fullscreen {
    background: var(--card); border: none; border-radius: 0; padding: 14px 18px;
    display: flex; align-items: center; justify-content: center; overflow: auto;
    width: 100vw; height: 100vh;
  }
  #figbox.is-fullscreen, #benchbox.is-fullscreen { position: fixed; inset: 0; z-index: 9999; }
  #tl-svg, #f2-svg { width: 100%; height: auto; display: block; border-radius: 8px; }
  #figbox:fullscreen #tl-svg, #figbox:-webkit-full-screen #tl-svg, #figbox.is-fullscreen #tl-svg,
  #benchbox:fullscreen #f2-svg, #benchbox:-webkit-full-screen #f2-svg, #benchbox.is-fullscreen #f2-svg {
    width: 100%; height: 100%; max-width: 100%; max-height: 100%;
  }
  @media (max-width: 1100px) {
    #figbox:fullscreen, #figbox:-webkit-full-screen, #figbox.is-fullscreen { padding-top: 52px; }
  }
  #fs-btn, #f2-fs-btn { position: absolute; top: 14px; right: 16px; z-index: 10;
                        display: inline-flex; align-items: center; gap: 6px;
                        border: 1px solid var(--line); background: rgba(255, 255, 255, .92);
                        backdrop-filter: blur(4px); border-radius: 999px; padding: 5px 12px;
                        font-size: 12px; font-weight: 500; color: var(--muted); cursor: pointer;
                        box-shadow: 0 1px 4px rgba(15, 36, 64, .06); transition: all .12s ease; }
  #fs-btn:hover, #f2-fs-btn:hover { color: var(--ink); border-color: var(--faint);
                                    box-shadow: 0 2px 8px rgba(15, 36, 64, .10); }
  #fs-btn svg, #f2-fs-btn svg { width: 13px; height: 13px; stroke: currentColor; stroke-width: 1.8;
                                fill: none; stroke-linecap: round; stroke-linejoin: round; flex: none; }
  /* left-to-right build animation (first load & timeline full-screen entry);
     .pre-reveal snaps study nodes invisible, .revealing runs the staggered
     fade-in driven by per-node transition-delay set in revealTimeline(). */
  #tl-svg.pre-reveal .mark, #tl-svg.pre-reveal .stem, #tl-svg.pre-reveal .card {
    opacity: 0 !important; }
  #tl-svg.revealing .mark, #tl-svg.revealing .stem, #tl-svg.revealing .card {
    transition: opacity .45s ease; }
  @media (prefers-reduced-motion: reduce) {
    #tl-svg.revealing .mark, #tl-svg.revealing .stem, #tl-svg.revealing .card {
      transition: none; }
  }
  #tl-svg text, #f2-svg text { font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif; }
  .f2-slot { cursor: pointer; transition: opacity .15s ease; }
  .f2-slot .f2-hit { fill: transparent; }
  .f2-slot .f2-bar { transition: stroke-width .12s ease, fill-opacity .12s ease; }
  .f2-slot:hover .f2-bar, .f2-slot.hovered .f2-bar, .f2-slot.selected .f2-bar {
    stroke-width: 2.3px; fill-opacity: 0.56;
  }
  .f2-slot:hover .f2-lbl, .f2-slot.hovered .f2-lbl, .f2-slot.selected .f2-lbl,
  .f2-slot:hover .f2-val, .f2-slot.hovered .f2-val, .f2-slot.selected .f2-val,
  .f2-slot:hover .f2-leg-lbl, .f2-slot.hovered .f2-leg-lbl, .f2-slot.selected .f2-leg-lbl {
    fill: var(--accent); font-weight: 700;
  }
  .f2-slot:hover .f2-pt-pool, .f2-slot.hovered .f2-pt-pool, .f2-slot.selected .f2-pt-pool {
    stroke: var(--accent); stroke-width: 3.4px;
  }
  .f2-slot:hover .f2-pt-day, .f2-slot.hovered .f2-pt-day, .f2-slot.selected .f2-pt-day {
    stroke: var(--accent); opacity: 0.85;
  }
  .f2-drop { transition: opacity .15s ease; }
  .card { cursor: pointer; }
  .card text { paint-order: stroke; stroke: rgba(255,255,255,.94); stroke-width: 3px;
               transition: fill .12s ease; }
  .card:hover .t-name, .card.selected .t-name { fill: var(--accent); }
  .card.selected .t-name { font-weight: 700; }
  .mark { cursor: pointer; }
  .legend { cursor: pointer; }
  .legend .frame { transition: stroke .12s ease; }
  .legend:hover .frame { stroke: var(--faint); }
  .lg-row text { transition: fill .12s ease; }
  .lg-row:hover text { fill: var(--ink); }
  .lg-row.off text { fill: #c3c9d1; text-decoration: line-through; text-decoration-color: #c3c9d1; }
  .lg-row.off circle, .lg-row.off rect, .lg-row.off polygon, .lg-row.off line { opacity: .25; }

  /* ---------- section headers ---------- */
  .sec { display: flex; align-items: baseline; gap: 12px; margin: 34px 2px 14px; scroll-margin-top: 68px; }
  .sec h2 { font-size: 16px; font-weight: 650; margin: 0; letter-spacing: .01em; }
  .sec .count { color: var(--muted); font-size: 12.5px; }
  .sec .rule { flex: 1; border-top: 1px solid var(--line); transform: translateY(-4px); }
  .sec-btn { border: 1px solid var(--line); background: var(--card); border-radius: 999px;
             padding: 3px 12px; font-size: 12px; color: var(--muted); cursor: pointer; }
  .sec-btn:hover { color: var(--ink); border-color: var(--faint); }

  /* ---------- Table 1 (participant cohort) / Table 2 (lexical coverage) / Open Data ---------- */
  #cohortbox, #lexbox, #opendatabox { background: var(--card); border: 1px solid var(--line); border-radius: 14px;
               padding: 14px 18px 12px; overflow-x: auto; }
  .cohort-tbl th.num, .cohort-tbl td.num { text-align: right; font-variant-numeric: tabular-nums; }
  .cohort-tbl td.wrap { white-space: normal; min-width: 180px; }
  .cohort-sub { font-size: 12px; color: var(--muted); margin: 0 0 10px; line-height: 1.45; }
  .cohort-sub b { color: var(--ink); font-weight: 650; }
  .cohort-tbl { width: 100%; border-collapse: collapse; font-size: 12.5px; line-height: 1.35; }
  .cohort-tbl th { text-align: left; font-size: 11px; font-weight: 700; letter-spacing: .05em;
                   text-transform: uppercase; color: var(--muted); padding: 7px 10px;
                   border-top: 1.5px solid var(--ink); border-bottom: 1px solid var(--ink);
                   background: #fafbfc; white-space: nowrap; }
  .cohort-tbl td { padding: 6px 10px; border-bottom: 1px solid var(--line); vertical-align: top;
                   color: var(--ink); white-space: nowrap; }
  .cohort-tbl tbody tr:last-child td { border-bottom: 1.5px solid var(--ink); }
  .cohort-row { cursor: pointer; transition: background .12s ease, opacity .15s ease; }
  .cohort-row:hover { background: #f4f7fb; }
  .cohort-row.selected { background: var(--accent-soft); }
  .cohort-row.selected td:first-child { color: var(--accent); font-weight: 700;
                                        box-shadow: inset 3px 0 0 var(--accent); }
  .cohort-row.off { opacity: .25; }
  /* Open Data table, Fig. 1 group rows: clickable, linked to the timeline
     like cards / benchmark bars (companion groups stay static rows). */
  .open-row { cursor: pointer; transition: background .12s ease, opacity .15s ease; }
  .open-row:hover { background: #f4f7fb; }
  .open-row.selected { background: var(--accent-soft); }
  .open-row.selected td:first-child { color: var(--accent); font-weight: 700;
                                      box-shadow: inset 3px 0 0 var(--accent); }
  .open-row.off { opacity: .25; }
  /* Evidence-tier group headers (mirror the paper's Table 1 \midrule +
     \multicolumn blocks): heavier rule above each block except the first. */
  .cohort-group td { padding: 3px 10px 1px; border-bottom: none; }
  .cohort-group em { color: var(--ink); font-weight: 600; }
  .cohort-tbl tbody tr.cohort-group td { border-top: 1.5px solid var(--ink); padding-top: 8px; }
  .cohort-tbl tbody tr:first-child.cohort-group td { border-top: none; padding-top: 1px; }
  .cohort-pid { font-weight: 650; color: var(--ink); }
  .cohort-sp { font-size: 11px; color: var(--muted); margin-left: 3px; }
  .cohort-tbl a { color: var(--accent); text-decoration: none; font-weight: 600; }
  .cohort-tbl a:hover { text-decoration: underline; }
  .prom-badge { display: inline-flex; align-items: center; background: rgba(0, 160, 135, .13);
                color: #005f4f; font-size: 10.5px; font-weight: 700; letter-spacing: .04em;
                padding: 1px 7px; border-radius: 999px; white-space: nowrap; }
  .cohort-tbl .nr { color: #94a3b8; font-style: italic; }
  .nyet-badge { display: inline-flex; align-items: center; background: #eef1f4; color: #64748b;
                font-size: 10.5px; font-weight: 700; letter-spacing: .04em;
                padding: 1px 7px; border-radius: 999px; white-space: nowrap; }
  .cohort-foot { font-size: 11.5px; color: var(--muted); margin: 9px 0 0; line-height: 1.45; }
  .cohort-foot a { color: var(--accent); text-decoration: none; }
  .cohort-foot a:hover { text-decoration: underline; }

  /* ---------- spotlight ---------- */
  #spotlight { position: relative; border: 1.5px solid var(--accent); border-radius: 16px;
               background: #fdfeff; padding: 22px 26px 16px; margin: 26px 0 24px; scroll-margin-top: 68px; }
  #spotlight::before { content: "SELECTED STUDY"; position: absolute; top: -9px; left: 22px;
                       background: var(--accent); color: #fff; font-size: 9.5px; font-weight: 700;
                       letter-spacing: .12em; padding: 2px 10px; border-radius: 999px; }
  #sp-close { position: absolute; top: 10px; right: 12px; border: none; background: none;
              font-size: 22px; line-height: 1; color: var(--faint); cursor: pointer; }
  #sp-close:hover { color: var(--ink); }
  .sp-nav { display: flex; gap: 10px; align-items: center; margin-top: 14px;
            border-top: 1px dashed var(--line); padding-top: 10px; }
  .sp-nav button { border: 1px solid var(--line); background: var(--card); border-radius: 999px;
                   padding: 4px 14px; font-size: 12px; color: var(--muted); cursor: pointer; }
  .sp-nav button:hover:not(:disabled) { color: var(--accent); border-color: var(--accent); }
  .sp-nav button:disabled { opacity: .35; cursor: default; }
  #sp-pos { font-size: 12px; color: var(--faint); margin-left: auto; }

  /* ---------- study cards ---------- */
  #cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 16px; }
  .cards-row-break { grid-column: 1 / -1; height: 0; border-top: 1px dashed var(--line); margin: 2px 0; }
  .study-card { --spine: #9aa3af; background: var(--card); border: 1px solid var(--line);
                border-left: 4px solid var(--spine); border-radius: 12px; padding: 14px 16px 12px;
                cursor: pointer; transition: box-shadow .15s ease, border-color .15s ease, transform .15s ease; }
  .study-card:hover { box-shadow: 0 4px 18px rgba(15, 36, 64, .10); transform: translateY(-1px); }
  .study-card.selected { border-color: var(--accent); border-left-color: var(--accent);
                         box-shadow: 0 0 0 2px var(--accent-soft); }
  .study-card.pinned { border-color: rgba(0, 107, 89, .38); border-left-color: var(--spine);
                       background: linear-gradient(180deg, rgba(0, 160, 135, .045) 0%, #ffffff 42%); }
  .sc-pin { display: inline-flex; align-items: center; gap: 3px; background: rgba(0, 160, 135, .13);
            color: #005f4f; font-size: 10.5px; font-weight: 700; letter-spacing: .04em;
            padding: 1px 7px; border-radius: 999px; white-space: nowrap; }
  .sc-head { display: flex; align-items: center; gap: 8px; }
  .sc-dot { width: 10px; height: 10px; border-radius: 50%; flex: none;
            box-shadow: 0 0 0 2px #fff, 0 0 0 3px rgba(0,0,0,.10); }
  .sc-title { font-size: 14.5px; font-weight: 650; }
  .sc-glyph { margin-left: auto; color: var(--muted); font-size: 12px; white-space: nowrap; }
  .sc-date { font-size: 11.5px; color: var(--faint); margin: 2px 0 1px; letter-spacing: .02em; }
  .sc-desc { font-size: 12.5px; color: var(--muted); margin: 2px 0 10px; }
  .sc-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; }
  .sc-cell { background: #f8f9fb; border-radius: 9px; padding: 7px 10px 6px; }
  .sc-cell.span2 { grid-column: span 2; }
  .sc-cell .k { font-size: 9.5px; font-weight: 700; letter-spacing: .07em; color: var(--faint);
                text-transform: uppercase; margin-bottom: 2px; }
  .sc-cell .v { font-size: 13px; font-weight: 600; color: var(--ink); overflow-wrap: anywhere; }
  .sc-parts { font-size: 12.5px; color: var(--ink); margin-top: 9px; }
  .sc-parts .plabel { color: var(--faint); font-size: 11px; }
  .sc-links { margin-top: 8px; font-size: 12px; }
  .sc-links a { color: var(--accent); text-decoration: none; margin-right: 14px; font-weight: 600; }
  .sc-links a:hover { text-decoration: underline; }
  #cards-empty { display: none; color: var(--faint); font-size: 13px; padding: 26px 0;
                 text-align: center; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="head-row">
      <h1>__TITLE_H1__</h1>
      <div class="head-tools">
        <span class="stat">Studies <b id="vis-count"></b></span>
        <span class="stat">Participants <b id="vis-people"></b></span>
        <input id="search" type="search" placeholder="Search author, participant, method…">
        <button id="reset">Reset</button>
      </div>
    </div>
  </header>

  <div id="panel">
    <div class="groups" id="controls"></div>
    <div class="bottom-row">
      <span class="mode-lbl">Layout</span>
      <div id="modebar">
        <button data-mode="dim">Dim</button>
        <button data-mode="reflow" class="on">Reflow</button>
        <button data-mode="hide">Hide in place</button>
      </div>
      <button id="pinned-only-btn" type="button" title="Toggle showing only the 6 studies above the eye-typing benchmark (online (closed-loop), vocabulary &gt; 71.4k, speed &gt; 10 wpm, WER &lt; 12.8%): Fan et al. (2023), Card et al. (2024), Jude et al. (2026a), Card et al. (2026), Pouratian et al. (2026), Fogg et al. (2026)">★ Above eye-typing benchmark: Online, Vocab &gt; 71.4k, Speed &gt; 10 wpm, WER &lt; 12.8%</button>
      <div class="ext-links">
        <a href="https://github.com/Physics-Lee/communication-neuroprostheses-timeline" target="_blank" rel="noopener" class="nav-pill">GitHub Repo ↗</a>
      </div>
    </div>
  </div>

  <div class="sec" id="tl-sec" style="margin-top:20px">
    <h2>Timeline</h2>
    <span class="count" id="tl-count"></span>
    <span class="rule"></span>
    <button id="tl-toggle" class="sec-btn" type="button">Hide</button>
  </div>
  <div id="figbox">
    <button id="fs-btn" type="button" title="Toggle full screen (F)" aria-label="Toggle full screen">
      <svg id="fs-ico" viewBox="0 0 16 16"><path d="M2 6V2h4M14 6V2h-4M2 10v4h4M14 10v4h-4"/></svg>
      <span id="fs-lbl">Full screen</span>
    </button>
    <svg id="tl-svg" viewBox="0 0 __VW__ __VH__" xmlns="http://www.w3.org/2000/svg">__CHROME__</svg>
  </div>

  <div class="sec" id="cohort-sec">
    <h2>Participant Cohort</h2>
    <span class="count" id="cohort-count"></span>
    <span class="rule"></span>
    <button id="cohort-toggle" class="sec-btn" type="button">Hide</button>
  </div>
  <div id="cohortbox">
    <p class="cohort-sub">
      <b>Ch. (impl.)</b> = total implanted channels · <b>Ch. (dec.)</b> = channels fed into the communication decoder ·
      <b>Interval</b> = symptom onset or diagnosis to implantation · <b>Home use</b> = independent daily use<br>
      Rows are grouped by the strongest source type reporting each participant:
      <b>peer-reviewed papers</b> · <b>preprints</b> · <b>conference abstracts</b> · <b>news reports</b>
    </p>
    <table class="cohort-tbl" aria-label="__COHORT_ARIA__">
      <thead>
        <tr>
          <th>ID</th>
          <th>Institute</th>
          <th>Etiology</th>
          <th>Electrode</th>
          <th>Ch. (impl.)</th>
          <th>Ch. (dec.)</th>
          <th>Side</th>
          <th>Modality</th>
          <th>Interval</th>
          <th>Implanted</th>
          <th>Home use</th>
        </tr>
      </thead>
      <tbody>
__COHORT_ROWS__
      </tbody>
    </table>
    <p class="cohort-foot">
__COHORT_FOOT__
    </p>
  </div>

  <div class="sec" id="bench-sec">
    <h2>Vocabulary, Dataset Size, Word Error Rate, Speed &amp; Pre-/Post-LM Phase</h2>
    <span class="count" id="bench-count"></span>
    <span class="rule"></span>
    <button id="bench-toggle" class="sec-btn" type="button">Hide</button>
  </div>
  <div id="benchbox">
    <button id="f2-fs-btn" type="button" title="Toggle full screen" aria-label="Toggle full screen">
      <svg id="f2-fs-ico" viewBox="0 0 16 16"><path d="M2 6V2h4M14 6V2h-4M2 10v4h4M14 10v4h-4"/></svg>
      <span id="f2-fs-lbl">Full screen</span>
    </button>
    <svg id="f2-svg" viewBox="0 0 __F2_VW__ __F2_VH__" xmlns="http://www.w3.org/2000/svg">__FIG2_UPPER__</svg>
  </div>

  <div class="sec" id="lex-sec">
    <h2>Open-Dataset Lexicons &amp; Decoding Units</h2>
    <span class="count" id="lex-count"></span>
    <span class="rule"></span>
    <button id="lex-toggle" class="sec-btn" type="button">Show</button>
  </div>
  <div id="lexbox" style="display:none">
    <p class="cohort-sub">
      <b>Token (T)</b> = frame-to-token topology · <b>Released words / unique</b> = total tokens and distinct word forms in public transcripts ·
      <b>Public lexicon (L)</b> = available decoder word entries (composed with <i>n</i>-gram grammar <i>G</i>) ·
      click any row to highlight that study on the timeline
    </p>
    <table class="cohort-tbl" aria-label="__LEX_ARIA__">
      <thead>
        <tr>
          <th>Study</th>
          <th>ID</th>
          <th>Token (T)</th>
          <th class="num">Released words</th>
          <th class="num">Released unique</th>
          <th class="num">Public lexicon (L)</th>
          <th class="num">Phonemes / word</th>
          <th class="num">Characters / word</th>
          <th>Sentence sources</th>
        </tr>
      </thead>
      <tbody>
__LEX_ROWS__
      </tbody>
    </table>
    <p class="cohort-foot">
__LEX_FOOT__
    </p>
  </div>

  <div id="spotlight" style="display:none">
    <button id="sp-close" title="Close">×</button>
    <div id="sp-body"></div>
    <div class="sp-nav">
      <button id="sp-prev">← Previous</button>
      <button id="sp-next">Next →</button>
      <span id="sp-pos"></span>
    </div>
  </div>

  <div class="sec" id="cards-sec">
    <h2>Study Cards</h2>
    <span class="count" id="cards-count"></span>
    <span class="rule"></span>
    <button id="cards-toggle" class="sec-btn" type="button">Hide</button>
  </div>
  <div id="cardsbox">
    <div id="cards"></div>
    <div id="cards-empty">No studies match the current filters.</div>
  </div>

  <div class="sec" id="opendata-sec">
    <h2>Open Data</h2>
    <span class="rule"></span>
    <button id="opendata-toggle" class="sec-btn" type="button">Hide</button>
  </div>
  <div id="opendatabox">
    <p class="cohort-sub">
      <b>n</b> = study participants · <b>wpm</b> = words per minute (cpm converted at 5 cpm = 1 wpm) ·
      <b>GB</b> = public deposit size · <b>n/r</b> = not reported
    </p>
    <table class="cohort-tbl" aria-label="__OPEN_ARIA__">
      <thead>
        <tr>
          <th>Study</th>
          <th>Modality</th>
          <th>n</th>
          <th>Etiology</th>
          <th>wpm</th>
          <th>WER</th>
          <th>Vocab</th>
          <th>GB</th>
          <th>Data</th>
        </tr>
      </thead>
      <tbody>
__OPEN_ROWS__
      </tbody>
    </table>
    <p class="cohort-foot">
__OPEN_FOOT__
    </p>
  </div>
</div>

<script>
'use strict';
const STUDIES = __STUDIES__;
const GEOM = __GEOM__;
const META = __META__;
const N = STUDIES.length;
// Study totals count unique publications (doi/url dedup): a publication split
// across lanes (Levin et al., 2026: speech + handwriting) is one publication
// even though it renders one card per lane, so PUB_TOTAL = N - splits.
const pubKey = r => r.doi || r.url || r.id;
const PUB_TOTAL = new Set(STUDIES.map(pubKey)).size;
const visiblePubs = visNodes => new Set(visNodes.map(n => pubKey(n.rec))).size;

const SVGNS = 'http://www.w3.org/2000/svg';
const PT = 1.3889;                       // svg units per pt (200 dpi, 0.5 scale)
const KX = (GEOM.sx1 - GEOM.sx0) / (GEOM.x1 - GEOM.x0);
const KY = (GEOM.sy0 - GEOM.sy1) / (GEOM.y1 - GEOM.y0);   // negative: data grows upward
let spreadX = 1, spreadY = 1;
const X = v => GEOM.sx0 + (v - GEOM.x0) * KX * spreadX;
const Y = v => (GEOM.sy1 + (v - GEOM.y0) * KY) * spreadY;
const COLORS = { open:'#00A087', partial:'#c07f00', closed:'#cc3324', unknown:'#7F7F7F', reanalysis:'#7B3294' };
const AVAIL_LBL = { open:'open data', partial:'data on request', closed:'closed data',
                    unknown:'preprint', reanalysis:'reanalysis on open data' };
const MODE_LBL = { online:'online', offline:'offline' };
const TIER_LBL = { peer:'peer-reviewed', preprint:'preprint',
                   abstract:'conference abstract', news:'company news' };
const ELEC_LBL = { ecog:'ECoG', utah:'Utah array', thin_film:'thin-film', microwire:'microwire' };
const TASK_LBL = { inner:'inner speech ◆', intended:'overt/mouthing/intended ◇', both:'inner ◆ + overt ◇' };
const OUT_LBL = { voice:'brain-to-voice ⬟', text:'brain-to-text ⬠', both:'voice ⬟ + text ⬠' };
const SHAPE_GLYPH = { o:'●', s:'■', h:'⬢', v:'▼' };
const LANE_LBL = { speech:'Speech', typing:'Typing', handwriting:'Handwriting' };
const LANES = ['speech', 'typing', 'handwriting'];
const TRACKS = GEOM.tracks, ROWS = GEOM.rows;

function el(tag, attrs, parent){
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function esc(s){ return String(s).replace(/[&<>"']/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

function markerPath(shape, r){
  if (shape === 'o')
    return `M ${-r} 0 A ${r} ${r} 0 1 0 ${r} 0 A ${r} ${r} 0 1 0 ${-r} 0 Z`;
  let p;
  if (shape === 's'){ const k = r * 0.92; p = [[k,k],[-k,k],[-k,-k],[k,-k]]; }
  else if (shape === 'h'){ p = []; for (let i=0;i<6;i++){ const a = Math.PI/2 + i*Math.PI/3; p.push([r*1.06*Math.cos(a), -r*1.06*Math.sin(a)]); } }
  else { p = [[0, r*1.12],[r*1.05, -r*0.78],[-r*1.05, -r*0.78]]; }
  return 'M ' + p.map(q => q[0].toFixed(2) + ' ' + q[1].toFixed(2)).join(' L ') + ' Z';
}

/* ---------- filter state ----------
   decoded_output and task_instruction intentionally expose exactly TWO options
   each (voice/text, inner/intended). Studies recorded as "both" remain visible
   while at least one of the two options is selected. */
const DIMS = {
  data_availability: ['open','partial','closed','unknown','reanalysis'],
  decoding_mode: ['online','offline'],
  decoded_output: ['voice','text'],
  electrode: ['ecog','utah','thin_film','microwire'],
  speech_ability: ['intact','paralysis'],
  task_instruction: ['inner','intended'],
  evidence_tier: ['peer','preprint','abstract','news'],
  model_scope: ['few','cross','single'],
  lane: ['speech','typing','handwriting'],
};
const STAR_STUDY_IDS = new Set(__STAR_IDS__);
const DEFAULT_MODE = document.querySelector('#modebar button.on').dataset.mode;
const sel = {};
function resetFilters(){
  for (const d in DIMS) sel[d] = new Set(DIMS[d]);
  sel.data_availability.delete('reanalysis');
  sel.evidence_tier.delete('news');
}
resetFilters();
const MIN_DATE = '2021-01-01';
const MAX_DATE = '2026-12-31';
let searchStr = '', dateFrom = MIN_DATE, dateTo = MAX_DATE, mode = DEFAULT_MODE, selectedId = null, selectedPid = null, pinnedOnly = false;

function matches(rec){
  if (pinnedOnly && !STAR_STUDY_IDS.has(rec.id)) return false;
  if (!sel.data_availability.has(rec.opn)) return false;
  if (!sel.decoding_mode.has(rec.decoding_mode)) return false;
  if (!sel.electrode.has(rec.electrode)) return false;
  if (!sel.evidence_tier.has(rec.evidence_tier)) return false;
  if (!sel.lane.has(rec.lane)) return false;
  if (!sel.model_scope.has(rec.few_shot_cross_subject ? 'few' : rec.cross_subject ? 'cross' : 'single')) return false;
  const dsel = sel.decoded_output;
  if (rec.decoded_output === 'both' ? dsel.size === 0 : !dsel.has(rec.decoded_output)) return false;
  const tsel = sel.task_instruction;
  if (rec.task_instruction === 'both' ? tsel.size === 0 : !tsel.has(rec.task_instruction)) return false;
  if (rec.speech_abilities.length &&
      !rec.speech_abilities.some(a => sel.speech_ability.has(a))) return false;
  if (selectedPid && !rec.unique_pids.includes(selectedPid)) return false;
  const lo = dateFrom && dateTo && dateFrom > dateTo ? dateTo : dateFrom;
  const hi = dateFrom && dateTo && dateFrom > dateTo ? dateFrom : dateTo;
  if (lo && rec.date < lo) return false;
  if (hi && rec.date > hi) return false;
  if (searchStr){
    const hay = (rec.citation + ' ' + rec.id + ' ' + rec.participants.join(' ') + ' ' +
                 rec.descriptor + ' ' + (rec.metrics.sentences || '') +
                 (rec.few_shot_cross_subject ? ' few-shot cross-subject continuous decoding' : rec.cross_subject ? ' cross-subject' : '')).toLowerCase();
    if (!hay.includes(searchStr)) return false;
  }
  return true;
}

/* ---------- build SVG node groups ---------- */
const svg = document.getElementById('tl-svg');
const emptyMsg = document.getElementById('empty-msg');
// Capture the original axes before adding dynamic layers. Always resize
// from these coordinates so repeated full-screen transitions cannot drift.
const baseView = svg.viewBox.baseVal;
const baseWidth = baseView.width, baseHeight = baseView.height;
const axisCoords = Array.from(svg.querySelectorAll(':scope > line, :scope > text, #empty-msg text'),
  node => [node, (node.localName === 'line' ? ['x1','x2','y1','y2'] : ['x','y'])
    .map(key => [key, Number(node.getAttribute(key))])]);
const layerStems  = el('g', {}, null); svg.insertBefore(layerStems, emptyMsg);
const layerMarks  = el('g', {}, null); svg.insertBefore(layerMarks, emptyMsg);
const layerCards  = el('g', {}, null); svg.insertBefore(layerCards, emptyMsg);

// Two metric lines (perf / vocab+cohort) one MET_PITCH apart, centred on the
// block middle -- matching the static figure's 1.2x linespacing two-line text.
const MET_PITCH = 1.2 * __CARD_FS2__ * PT;   // svg units per metric line
// Hidden measurer for widths in the metric font: a cross-subject card's rule
// spans the trailing "(n=...)" of line B, which the browser lays out in its
// own font here.
const measurer = el('text', {'font-size': (__CARD_FS2__*PT).toFixed(2),
                             visibility: 'hidden', 'aria-hidden': 'true'}, svg);
const textWidth = s => { measurer.textContent = s; return measurer.getComputedTextLength(); };

const nodes = STUDIES.map(rec => {
  const gMark = el('g', {class:'mark'}, layerMarks);
  const r = (rec.decoding_mode === 'online' ? 11.5 : 8.3) * PT / 2;
  if (rec.decoding_mode === 'online')
    el('path', {d: markerPath(rec.shape, r), fill: COLORS[rec.opn], stroke: 'white',
                'stroke-width': 1.2 * PT}, gMark);
  else
    el('path', {d: markerPath(rec.shape, r), fill: 'white', stroke: COLORS[rec.opn],
                'stroke-width': 2.0 * PT}, gMark);
  const gStem = el('g', {class:'stem'}, layerStems);
  const gCard = el('g', {class:'card'}, layerCards);
  // White backdrop behind the card's texts and rule: the stems layer paints
  // first, so a leader passing a neighbouring card reads as running behind
  // it instead of striking through its glyphs (same as the static figure).
  // The hairline stroke shows the block's extent, so the break in such a
  // leader reads as "behind the card" rather than vanishing mid-air
  // (2026-12-21, mirrors the static #e2e2e2 edge).
  const bg = el('rect', {fill:'#ffffff', stroke:'#e2e2e2', 'stroke-width':0.75}, gCard);
  // Cross-subject card: the rule goes in first, under the texts (drawAll()
  // places it); it spans the trailing "(n=...)" of line B.
  let xsub = null, wLineB = 0, wCohort = 0;
  if (rec.few_shot_cross_subject){
    const lineB = rec.metric_line.split('\n').pop();
    wLineB = textWidth(lineB);
    wCohort = textWidth(lineB.slice(lineB.lastIndexOf('(n=')));
    xsub = el('line', {class:'xsub', stroke:'#1a1a1a', 'stroke-linecap':'butt',
                       'stroke-width': (GEOM.xsub.lw * PT).toFixed(2)}, gCard);
  }
  const t1 = el('text', {class:'t-name', 'font-size': (__CARD_FS1__*PT).toFixed(2), 'font-weight': 600,
                         fill:'#1f2937', 'text-anchor':'middle', 'dominant-baseline':'central'}, gCard);
  t1.textContent = rec.name_line;
  const t2 = el('text', {class:'t-metric', 'font-size': (__CARD_FS2__*PT).toFixed(2), fill:'#6b7280',
                         'text-anchor':'middle', 'dominant-baseline':'central'}, gCard);
  const t2lines = rec.metric_line.split('\n').map((ln, i) => {
    const ts = el('tspan', {dy: i === 0 ? -(MET_PITCH / 2) : MET_PITCH}, t2);
    ts.textContent = ln;
    return ts;
  });
  const rv = {rec, gMark, gStem, gCard, bg, t1, t2, t2lines, xsub, wLineB, wCohort};
  const pick = ev => { ev.stopPropagation(); selectStudy(rec.id, true); };
  gCard.addEventListener('click', pick);
  gMark.addEventListener('click', pick);
  return rv;
});

/* ---------- JS port of the two-pass layout solver ---------- */
const PACK_ROW_PENALTY = __PACK_ROW_PENALTY__;   // tier-2 row penalty, see render_timeline.py
function resolveSide(lane, ord){
  if (lane === 'speech') return ord % 2 === 0 ? 'below' : 'above';
  if (lane === 'handwriting' && ord >= 2) return ord % 2 === 0 ? 'above' : 'below';
  return 'below';
}
function pack(placed, xm, hw, cap, left){
  // start on the date and slide away from it (leftwards with `left`), jumping
  // over every placed card that overlaps it and landing GEOM.gap clear of the
  // one it last jumped
  let cx = left ? Math.min(xm, GEOM.padx_r - hw) : Math.max(xm, GEOM.padx_l + hw);
  for (const [pcx, phw] of placed.slice().sort((a,b) => left ? b[0]-a[0] : a[0]-b[0])){
    const clash = left ? (pcx + phw > cx - hw - 1e-9 && cx + hw > pcx - phw - GEOM.gap)
                       : (pcx - phw < cx + hw + 1e-9 && cx - hw < pcx + phw + GEOM.gap);
    if (clash) cx = left ? pcx - phw - hw - GEOM.gap : pcx + phw + hw + GEOM.gap;
  }
  if (Math.abs(cx - xm) > cap) return null;
  if (left) return cx - hw < GEOM.padx_l ? null : cx;
  return cx + hw > GEOM.padx_r ? null : cx;
}
function computeLayout(vis){
  const placed = {};
  for (const lane of LANES){ placed[lane] = {};
    for (const s of ['above','below']) for (const y of ROWS[lane][s]) placed[lane][y] = []; }
  const LEG_X_END = GEOM.leg_x_end;
  const TOP_ROW = ROWS.speech.above[ROWS.speech.above.length - 1];
  placed.speech[TOP_ROW].push([0.5*(GEOM.x0 + LEG_X_END - GEOM.gap),
                               0.5*(LEG_X_END - GEOM.gap - GEOM.x0)]);
  const ordMap = {};
  for (const lane of LANES){
    vis.filter(n => n.rec.lane === lane)
       .sort((a,b) => a.rec.xm - b.rec.xm)
       .forEach((n,i) => ordMap[n.rec.id] = i);
  }
  const L = {};
  // newest cards first (ties keep list order): the crowded recent end
  // claims the rows nearest the track
  for (const n of vis.slice().sort((a,b) => b.rec.xm - a.rec.xm)){
    const rec = n.rec, hw = n.rec.hw / spreadX;
    const pref = resolveSide(rec.lane, ordMap[rec.id]);
    const opp = pref === 'below' ? 'above' : 'below';
    // Tier 1: nearest row on side s that takes the card within 0.45 yr of
    // its date.  Tier 2: the row on side s with the least
    // |shift| + PACK_ROW_PENALTY * row distance (ties: nearest row).
    // Each tier tries every row of the side rightwards (pack) before any row
    // leftwards, so a card hangs left of its date only when no row takes it
    // on the right.
    const tier1 = (s, left) => {
      for (const y of ROWS[rec.lane][s]){
        const cx = pack(placed[rec.lane][y], rec.xm, hw, 0.45, left);
        if (cx !== null && !(y === TOP_ROW && cx - hw < LEG_X_END - 1e-9)) return [cx, y, s];
      }
      return null;
    };
    const tier2 = (s, left) => {
      let best = null;
      ROWS[rec.lane][s].forEach((y, rowI) => {
        const cx = pack(placed[rec.lane][y], rec.xm, hw, GEOM.maxshift, left);
        if (cx === null || (y === TOP_ROW && cx - hw < LEG_X_END - 1e-9)) return;
        const cost = Math.abs(cx - rec.xm) + PACK_ROW_PENALTY * rowI;
        if (best === null || cost < best[0] - 1e-9) best = [cost, cx, y];
      });
      return best ? [best[1], best[2], s] : null;
    };
    // one tier on one side: rightwards first, then leftwards
    const both = (s, tier) => tier(s, false) || tier(s, true);
    // Same search order as the static layout(): speech lives on its
    // chronological side and touches the opposite side only as a last resort
    // (a filtered subset can re-deal parities and saturate that side);
    // typing / handwriting try tier 1 on both sides before tier 2.
    let got = rec.lane === 'speech'
      ? (both(pref, tier1) || both(pref, tier2) || both(opp, tier1) || both(opp, tier2))
      : (both(pref, tier1) || both(opp, tier1) || both(pref, tier2) || both(opp, tier2));
    if (!got){ console.warn('pack fallback for', rec.id);
      got = [rec.xm, ROWS[rec.lane][pref][0], pref]; }
    placed[rec.lane][got[1]].push([got[0], hw]);
    L[rec.id] = {cx: got[0], y: got[1], side: got[2]};
  }
  return L;
}
function computeMarks(vis, L){
  const MARK = {};
  for (const lane of LANES){
    for (const n of vis.filter(n => n.rec.lane === lane).sort((a,b) => a.rec.xm - b.rec.xm)){
      const ty = TRACKS[n.rec.lane], sgn = L[n.rec.id].side === 'above' ? 1 : -1;
      if (n.rec.opn === 'open') MARK[n.rec.id] = {x: n.rec.xm, y: ty};
      else {
        let lvl = 0.52;
        const vals = Object.values(MARK);
        while (vals.some(m => Math.abs(n.rec.xm - m.x) < 0.045 &&
                              Math.abs(ty + sgn*lvl - m.y) < 1e-9)) lvl += 0.52;
        MARK[n.rec.id] = {x: n.rec.xm, y: ty + sgn * lvl};
      }
    }
  }
  return MARK;
}
function drawAll(active, geomOf){
  for (const n of nodes) n.gStem.innerHTML = '';
  const byLaneSide = {};
  for (const n of active){
    const g = geomOf(n);
    const key = n.rec.lane + '|' + g.side;
    (byLaneSide[key] = byLaneSide[key] || []).push([n.rec.xm, n.rec.id]);
  }
  const stemX = {};
  for (const k in byLaneSide){
    const lst = byLaneSide[k].sort((a,b) => a[0] - b[0]);
    let i = 0;
    while (i < lst.length){
      const grp = [lst[i]];
      while (i + 1 < lst.length && Math.abs(lst[i+1][0] - lst[i][0]) < 0.045){ i++; grp.push(lst[i]); }
      if (grp.length === 1) stemX[grp[0][1]] = grp[0][0];
      else grp.forEach((g, gi) => { stemX[g[1]] = g[0] + (gi - 0.5*(grp.length-1)) * 0.022; });
      i++;
    }
  }
  const rowRails = {};
  const P = v => v.toFixed(2);
  for (const n of active){
    const rec = n.rec, g = geomOf(n);
    const mark = g.mark, sgn = g.side === 'above' ? 1 : -1;
    const xs = stemX[rec.id] !== undefined ? stemX[rec.id] : rec.xm;
    const yStart = mark.y + sgn * 0.17;
    // The leader rises to the card row -- except under a cross-subject card
    // hanging above its track, where it stops short of the rule.
    const yEnd = g.y - (n.xsub && g.side === 'above' ? GEOM.xsub.stem_gap : 0);
    const mk = pts => el('polyline', {
      points: pts.map(p => P(X(p[0])) + ',' + P(Y(p[1]))).join(' '),
      fill:'none', stroke:'#c3c9d1', 'stroke-width': 0.8 * PT }, n.gStem);
    if (Math.abs(g.cx - xs) > 0.02){
      const xLo = Math.min(xs, g.cx), xHi = Math.max(xs, g.cx);
      const rk = rec.lane + '|' + g.side + '|' + g.y;
      const rails = (rowRails[rk] = rowRails[rk] || []);
      const used = new Set(rails.filter(r => !(xHi < r[0]-0.04 || xLo > r[1]+0.04)).map(r => r[2]));
      // a cross-subject card above its track carries the rule just below its
      // row: start its rail one level lower so it skims past the rule
      let lvl = (n.xsub && g.side === 'above') ? 1 : 0; while (used.has(lvl)) lvl++;
      rails.push([xLo, xHi, lvl]);
      const yRail = g.y - sgn * (0.22 * lvl);
      if (Math.abs(xs - rec.xm) > 1e-4) mk([[rec.xm, yStart],[xs, yStart + sgn*0.10],[xs, yRail]]);
      else mk([[xs, yStart],[xs, yRail]]);
      mk([[xs, yRail],[g.cx, yRail]]);
      if (lvl > 0) mk([[g.cx, yRail],[g.cx, yEnd]]);
    } else {
      mk([[rec.xm, yStart],[g.cx, yEnd]]);
    }
    n.gMark.setAttribute('transform', `translate(${P(X(mark.x))},${P(Y(mark.y))})`);
    const nameDy = g.side === 'above' ? 0.88 : -0.30;
    const metDy  = g.side === 'above' ? 0.30 : -0.88;
    // Keep the three lines together even when portrait screens spread rows apart.
    const cardY = dy => Y(g.y) + KY * dy;
    const mx = P(X(g.cx));
    n.t1.setAttribute('x', mx); n.t1.setAttribute('y', P(cardY(nameDy)));
    n.t2.setAttribute('x', mx); n.t2.setAttribute('y', P(cardY(metDy)));
    n.t2lines.forEach(ts => ts.setAttribute('x', mx));
    // cross-subject rule: from the start of the trailing "(n=...)" of line B
    // to the line's right edge, GEOM.xsub.dy below the centre of line B
    if (n.xsub){
      const xR = X(g.cx) + 0.5 * n.wLineB;
      const yr = P(cardY(metDy) + 0.5 * MET_PITCH + GEOM.xsub.dy);
      n.xsub.setAttribute('x1', P(xR - n.wCohort)); n.xsub.setAttribute('x2', P(xR));
      n.xsub.setAttribute('y1', yr); n.xsub.setAttribute('y2', yr);
    }
    // backdrop: cover the measured text block (plus the rule) so stems
    // painted in the stems layer vanish behind the card
    const b1 = n.t1.getBBox(), b2 = n.t2.getBBox();
    const bx0 = Math.min(b1.x, b2.x) - 2, bx1 = Math.max(b1.x + b1.width, b2.x + b2.width) + 2;
    const by0 = Math.min(b1.y, b2.y) - 2;
    let by1 = Math.max(b1.y + b1.height, b2.y + b2.height) + 2;
    if (n.xsub) by1 = Math.max(by1, parseFloat(n.xsub.getAttribute('y1')) + GEOM.xsub.lw);
    n.bg.setAttribute('x', P(bx0));
    n.bg.setAttribute('y', P(by0));
    n.bg.setAttribute('width', P(Math.max(0, bx1 - bx0)));
    n.bg.setAttribute('height', P(Math.max(0, by1 - by0)));
  }
}

/* ---------- standalone study cards ---------- */
function cardHtml(rec){
  const m = rec.metrics;
  const isStar = STAR_STUDY_IDS.has(rec.id);
  const pinBadge = isStar ? `<span class="sc-pin" title="Above eye-typing benchmark: online (closed-loop), vocab &gt; 71.4k, speed &gt; 10 wpm, WER &lt; 12.8%">★ Above eye-typing</span>` : '';
  const dataHref = rec.data_url || (rec.data_doi ? 'https://doi.org/' + encodeURIComponent(rec.data_doi) : '');
  const links = [
    rec.doi ? `<a href="https://doi.org/${encodeURIComponent(rec.doi)}" target="_blank" rel="noopener">Paper ↗</a>` : '',
    dataHref ? `<a href="${esc(dataHref)}" target="_blank" rel="noopener">Dataset ↗</a>` : '',
    rec.url ? `<a href="${rec.url}" target="_blank" rel="noopener">Announcement ↗</a>` : '',
  ].join('');
  return `
    <div class="sc-head"><span class="sc-dot" style="background:${COLORS[rec.opn]}"></span>
      <span class="sc-title">${esc(rec.citation)}</span>${pinBadge}
      <span class="sc-glyph">${SHAPE_GLYPH[rec.shape]} ${ELEC_LBL[rec.electrode]}</span></div>
    <div class="sc-date">${esc(rec.date)} · ${LANE_LBL[rec.lane]} lane · ${AVAIL_LBL[rec.opn]} · ${MODE_LBL[rec.decoding_mode]} · ${TIER_LBL[rec.evidence_tier]}</div>
    <div class="sc-desc">${esc(rec.descriptor)}</div>
    <div class="sc-grid">
      <div class="sc-cell"><div class="k">Vocabulary</div><div class="v">${esc(m.vocab_size || 'n/r')}</div></div>
      <div class="sc-cell"><div class="k">Speed</div><div class="v">${esc(m.speed || 'n/r')}</div></div>
      <div class="sc-cell"><div class="k">Error rate</div><div class="v">${esc(m.wer || 'n/r')}</div></div>
      <div class="sc-cell span2"><div class="k">Sentences / data volume</div><div class="v">${esc(m.sentences || 'n/r')}</div></div>
    </div>
    <div class="sc-parts"><span class="plabel">PARTICIPANTS (n=${rec.n_count})</span>&ensp;${rec.participants.map(esc).join(' · ')}</div>
    <div class="sc-parts"><span class="plabel">TASK</span>&ensp;${TASK_LBL[rec.task_instruction]}</div>
    <div class="sc-parts"><span class="plabel">OUTPUT</span>&ensp;${OUT_LBL[rec.decoded_output]}</div>
    <div class="sc-parts"><span class="plabel">SCOPE</span>&ensp;${rec.few_shot_cross_subject
      ? 'few-shot cross-subject generalization for continuous decoding (underlined on the timeline)'
      : rec.cross_subject ? 'other cross-subject model'
      : 'one decoder per participant'}</div>
    <div class="sc-links">${links}</div>`;
}

const cardsBox = document.getElementById('cards');
function rebuildCards(visNodes){
  cardsBox.innerHTML = '';
  const pinnedNodes = visNodes.filter(n => STAR_STUDY_IDS.has(n.rec.id)).sort((a, b) => a.rec.xm - b.rec.xm);
  const restNodes = visNodes.filter(n => !STAR_STUDY_IDS.has(n.rec.id)).sort((a, b) => a.rec.xm - b.rec.xm);
  const appendCard = (n, isPinned) => {
    const d = document.createElement('div');
    d.className = 'study-card' + (isPinned ? ' pinned' : '');
    d.dataset.id = n.rec.id;
    d.style.setProperty('--spine', COLORS[n.rec.opn]);
    d.innerHTML = cardHtml(n.rec);
    d.addEventListener('click', () => selectStudy(n.rec.id, false));
    cardsBox.appendChild(d);
  };
  for (const n of pinnedNodes) appendCard(n, true);
  if (pinnedNodes.length && restNodes.length){
    const br = document.createElement('div');
    br.className = 'cards-row-break';
    cardsBox.appendChild(br);
  }
  for (const n of restNodes) appendCard(n, false);
  document.getElementById('cards-empty').style.display = visNodes.length ? 'none' : '';
  document.getElementById('cards-count').textContent =
    visiblePubs(visNodes) + ' of ' + PUB_TOTAL + ' studies';
}

/* ---------- spotlight ---------- */
function visibleNodes(){ return nodes.filter(n => matches(n.rec)); }
function navList(){ return visibleNodes().sort((a, b) => a.rec.xm - b.rec.xm); }
function selectStudy(id, scrollPage){
  selectedId = id;
  for (const n of nodes) n.gCard.classList.toggle('selected', n.rec.id === id);
  document.querySelectorAll('.study-card, .f2-slot').forEach(c =>
    c.classList.toggle('selected', c.dataset.id === id));
  document.querySelectorAll('.open-row').forEach(row => {
    const on = !row.classList.contains('off');
    row.classList.toggle('selected', on && Boolean(id) && row.dataset.sid === id);
  });
  const selRec = id ? STUDIES.find(r => r.id === id) : null;
  const selStudyPids = new Set(selRec ? selRec.unique_pids : []);
  document.querySelectorAll('.cohort-row').forEach(row => {
    const pid = row.dataset.pid;
    const on = !row.classList.contains('off');
    row.classList.toggle('selected', on && (pid === selectedPid || selStudyPids.has(pid)));
  });
  const sp = document.getElementById('spotlight');
  if (!id){ sp.style.display = 'none'; return; }
  const rec = STUDIES.find(r => r.id === id);
  document.getElementById('sp-body').innerHTML = cardHtml(rec);
  sp.style.display = '';
  updateSpotlightNav();
  if (scrollPage !== false){
    if (typeof isFs === 'function' && isFs()) exitFs();
    sp.scrollIntoView({behavior:'smooth', block:'nearest'});
  }
}
function updateSpotlightNav(){
  const list = navList().map(n => n.rec.id);
  const i = list.indexOf(selectedId);
  document.getElementById('sp-pos').textContent =
    (i >= 0 ? (i + 1) + ' of ' + list.length + ' shown' : 'filtered out') +
    ' · card ' + (STUDIES.findIndex(r => r.id === selectedId) + 1) + ' of ' + N;
  document.getElementById('sp-prev').disabled = i <= 0;
  document.getElementById('sp-next').disabled = i < 0 || i >= list.length - 1;
}
function stepSpotlight(delta){
  const list = navList().map(n => n.rec.id), i = list.indexOf(selectedId);
  if (i >= 0 && i + delta >= 0 && i + delta < list.length)
    selectStudy(list[i + delta]);
}
document.getElementById('sp-close').addEventListener('click', () => selectStudy(null));
document.getElementById('sp-prev').addEventListener('click', () => stepSpotlight(-1));
document.getElementById('sp-next').addEventListener('click', () => stepSpotlight(1));
document.addEventListener('keydown', e => {
  const tag = (e.target && e.target.tagName) || '';
  if (tag === 'INPUT' || tag === 'TEXTAREA') return;
  if ((e.key === 'f' || e.key === 'F') && !e.ctrlKey && !e.metaKey && !e.altKey){
    e.preventDefault(); toggleFs(); return;
  }
  if (e.key === 'Escape' && figbox.classList.contains('is-fullscreen')){
    exitFs(); return;
  }
  if (!selectedId) return;
  if (e.key === 'Escape') selectStudy(null);
  else if (e.key === 'ArrowLeft') stepSpotlight(-1);
  else if (e.key === 'ArrowRight') stepSpotlight(1);
});

/* ---------- totals ---------- */
function pidMatchesSearch(pid, rawTok, q){
  return pid.toLowerCase().includes(q) || Boolean(rawTok && rawTok.toLowerCase().includes(q));
}
function pidActiveInStudy(pid, rec){
  if (selectedPid && pid !== selectedPid) return false;
  const idx = rec.unique_pids.indexOf(pid);
  if (idx < 0) return false;
  const rawTok = rec.participants[idx] || '';
  const ability = rawTok.endsWith('▲') ? 'intact' : 'paralysis';
  if (!sel.speech_ability.has(ability)) return false;
  if (searchStr){
    const anyPidMatch = rec.unique_pids.some((p, i) => pidMatchesSearch(p, rec.participants[i], searchStr));
    const studyMetaHay = (rec.citation + ' ' + rec.id + ' ' + rec.descriptor).toLowerCase();
    if (anyPidMatch && !studyMetaHay.includes(searchStr)){
      if (!pidMatchesSearch(pid, rawTok, searchStr)) return false;
    }
  }
  return true;
}
function updateTotals(visNodes){
  const all = new Set(), perLane = {speech:new Set(), typing:new Set(), handwriting:new Set()};
  for (const n of visNodes) for (const pid of n.rec.unique_pids){
    if (!pidActiveInStudy(pid, n.rec)) continue;
    all.add(pid); perLane[n.rec.lane].add(pid);
  }
  const nPubs = visiblePubs(visNodes);
  document.getElementById('vis-count').textContent = nPubs + ' / ' + PUB_TOTAL;
  const tlCountEl = document.getElementById('tl-count');
  if (tlCountEl) tlCountEl.textContent = nPubs + ' of ' + PUB_TOTAL + ' studies';
  document.getElementById('vis-people').textContent = all.size + ' / ' + META.total_unique;
  for (const lane of LANES)
    document.getElementById('lt-' + lane).textContent =
      'n = ' + perLane[lane].size + ' unique participants';
  const cohortCountEl = document.getElementById('cohort-count');
  if (cohortCountEl){
    cohortCountEl.textContent =
      all.size + ' of ' + META.total_unique + ' participants' +
      (selectedPid ? ' · filtered by ' + selectedPid : '');
  }
  const selRec = selectedId ? STUDIES.find(r => r.id === selectedId) : null;
  const selStudyPids = new Set(selRec ? selRec.unique_pids : []);
  document.querySelectorAll('.cohort-row').forEach(row => {
    const pid = row.dataset.pid;
    const on = all.has(pid);
    row.classList.toggle('off', !on);
    row.classList.toggle('selected', on && (pid === selectedPid || selStudyPids.has(pid)));
  });
  const visIds = new Set(visNodes.map(n => n.rec.id));
  const visById = new Map(visNodes.map(n => [n.rec.id, n.rec]));
  document.querySelectorAll('.open-row').forEach(row => {
    const rec = visById.get(row.dataset.sid);
    const on = Boolean(rec) && (!row.dataset.pid || pidActiveInStudy(row.dataset.pid, rec));
    row.classList.toggle('off', !on);
    row.classList.toggle('selected', on && Boolean(selectedId) && row.dataset.sid === selectedId);
  });
  const lexCountEl = document.getElementById('lex-count');
  if (lexCountEl){
    const lexRows = document.querySelectorAll('#lexbox .open-row');
    const totStudies = new Set(), visStudies = new Set();
    let visSplits = 0;
    lexRows.forEach(row => {
      totStudies.add(row.dataset.sid);
      if (!row.classList.contains('off')){
        visStudies.add(row.dataset.sid);
        visSplits++;
      }
    });
    lexCountEl.textContent =
      visStudies.size + ' of ' + totStudies.size + ' open-data studies · ' +
      visSplits + ' of ' + lexRows.length + ' splits';
  }
  emptyMsg.style.display = visNodes.length ? 'none' : '';
}

/* ---------- main apply ---------- */
function drawTimeline(visNodes){
  const visIds = new Set(visNodes.map(n => n.rec.id));
  const L = mode === 'reflow' ? computeLayout(visNodes) : null;
  const MARK = mode === 'reflow' ? computeMarks(visNodes, L) : null;
  const geomOf = n => L
    ? {cx: L[n.rec.id].cx, y: L[n.rec.id].y, side: L[n.rec.id].side, mark: MARK[n.rec.id]}
    : {cx: n.rec.static_cx, y: n.rec.static_y, side: n.rec.static_side,
       mark: {x: n.rec.static_mark_x, y: n.rec.static_mark_y}};
  const active = mode === 'dim' ? nodes : visNodes;
  for (const n of nodes){
    const on = visIds.has(n.rec.id);
    if (mode === 'dim'){
      n.gCard.style.display = n.gStem.style.display = n.gMark.style.display = '';
      const op = on ? '1' : '0.13';
      n.gCard.style.opacity = op; n.gStem.style.opacity = op; n.gMark.style.opacity = op;
    } else {
      n.gCard.style.display = n.gStem.style.display = n.gMark.style.display = on ? '' : 'none';
      n.gCard.style.opacity = n.gStem.style.opacity = n.gMark.style.opacity = '1';
    }
  }
  drawAll(active, geomOf);
  return visIds;
}
function apply(){
  const visNodes = visibleNodes();
  const visIds = drawTimeline(visNodes);
  updateTotals(visNodes);
  rebuildCards(visNodes);
  let f2VisA = 0, f2TotA = 0;
  const f2OpenIds = new Set(), f2OpenVis = new Set();
  document.querySelectorAll('.f2-slot').forEach(slot => {
    const on = visIds.has(slot.dataset.id);
    slot.style.opacity = on ? '1' : '0.13';
    slot.classList.toggle('selected', Boolean(selectedId && slot.dataset.id === selectedId));
  });
  document.querySelectorAll('.f2-drop').forEach(dr => {
    const sid = dr.dataset.id;
    const on = visIds.has(sid);
    dr.style.opacity = on ? '1' : '0.13';
    f2OpenIds.add(sid);
    if (on) f2OpenVis.add(sid);
  });
  const f2SlotsAll = Array.from(document.querySelectorAll('#f2-svg .f2-slot'));
  f2TotA = __F2_TOT_A__;
  for (let i = 0; i < Math.min(f2TotA, f2SlotsAll.length); i++){
    if (visIds.has(f2SlotsAll[i].dataset.id)) f2VisA++;
  }
  const benchCountEl = document.getElementById('bench-count');
  if (benchCountEl){
    benchCountEl.textContent =
      f2VisA + ' of ' + f2TotA + ' English communication-neuroprostheses studies';
  }
  if (selectedId && !visIds.has(selectedId) && mode !== 'dim') updateSpotlightNav();
  if (selectedId){
    document.querySelectorAll('.study-card').forEach(c =>
      c.classList.toggle('selected', c.dataset.id === selectedId));
  }
}

/* ---------- control panel ---------- */
const GROUPS = [
  {dim:'data_availability', title:'Data availability', opts:[
    {v:'open', label:'open', color:COLORS.open},
    {v:'partial', label:'on request', color:COLORS.partial},
    {v:'closed', label:'closed', color:COLORS.closed},
    {v:'unknown', label:'preprint', color:COLORS.unknown},
    {v:'reanalysis', label:'reanalysis', color:COLORS.reanalysis}]},
  {dim:'evidence_tier', title:'Evidence tier', opts:[
    {v:'peer', label:'peer-reviewed'},
    {v:'preprint', label:'preprint'},
    {v:'abstract', label:'conference abstract'},
    {v:'news', label:'company news'}]},
  {dim:'decoding_mode', title:'Decoding mode', opts:[
    {v:'online', label:'online', glyph:'●'},
    {v:'offline', label:'offline', glyph:'○'}]},
  {dim:'decoded_output', title:'Decoded output', opts:[
    {v:'voice', label:'brain-to-voice', glyph:'⬟'},
    {v:'text', label:'brain-to-text', glyph:'⬠'}]},
  {dim:'task_instruction', title:'Task instruction', opts:[
    {v:'inner', label:'inner', glyph:'◆'},
    {v:'intended', label:'overt/mouthing/intended', glyph:'◇'}]},
  {dim:'electrode', title:'Electrode', opts:[
    {v:'ecog', label:'ECoG', glyph:'●'},
    {v:'utah', label:'Utah', glyph:'■'},
    {v:'thin_film', label:'thin-film', glyph:'⬢'},
    {v:'microwire', label:'microwire', glyph:'▼'}]},
  {dim:'speech_ability', title:'Speech ability', opts:[
    {v:'intact', label:'can speak naturally', glyph:'▲'},
    {v:'paralysis', label:'vocal paralysis', glyph:'△'}]},
  {dim:'model_scope', title:'Cross-subject', opts:[
    {v:'few', label:'few-shot continuous decoding'},
    {v:'cross', label:'other cross-subject models'},
    {v:'single', label:'per-participant model'}]},
  {dim:'lane', title:'Modality', opts:[
    {v:'speech', label:'speech'},
    {v:'typing', label:'typing'},
    {v:'handwriting', label:'handwriting'}]},
];
const controls = document.getElementById('controls');
for (const grp of GROUPS){
  const g = document.createElement('div'); g.className = 'fgroup';
  const t = document.createElement('div'); t.className = 'fg-title'; t.textContent = grp.title;
  g.appendChild(t);
  const chips = document.createElement('div'); chips.className = 'chips';
  for (const o of grp.opts){
    const chip = document.createElement('button');
    chip.type = 'button'; chip.className = 'chip on';
    chip.dataset.dim = grp.dim; chip.dataset.val = o.v;
    if (o.color){ const sw = document.createElement('span'); sw.className = 'sw';
      sw.style.background = o.color; chip.appendChild(sw); }
    if (o.glyph){ const mg = document.createElement('span'); mg.className = 'mg';
      mg.textContent = o.glyph; chip.appendChild(mg); }
    chip.appendChild(document.createTextNode(o.label));
    chip.addEventListener('click', () =>
      toggleVal(grp.dim, o.v, !sel[grp.dim].has(o.v)));
    chips.appendChild(chip);
  }
  g.appendChild(chips);
  controls.appendChild(g);
}

const dateGrp = document.createElement('div'); dateGrp.className = 'fgroup';
const dateTitle = document.createElement('div'); dateTitle.className = 'fg-title'; dateTitle.textContent = 'Time range';
dateGrp.appendChild(dateTitle);
const dateWrap = document.createElement('div'); dateWrap.className = 'date-range';
dateWrap.innerHTML =
  `<input id="date-from" type="date" aria-label="Start date" title="Start date" min="2021-01-01" max="2027-12-31" value="${MIN_DATE}">` +
  `<span class="date-sep">–</span>` +
  `<input id="date-to" type="date" aria-label="End date" title="End date" min="2021-01-01" max="2027-12-31" value="${MAX_DATE}">` +
  `<button id="date-clear" type="button" title="Reset time range" aria-label="Reset time range">×</button>`;
dateGrp.appendChild(dateWrap);
controls.appendChild(dateGrp);
const dateFromEl = document.getElementById('date-from');
const dateToEl = document.getElementById('date-to');
const dateClearEl = document.getElementById('date-clear');
function onDateChange(){
  dateFrom = dateFromEl.value || '';
  dateTo = dateToEl.value || '';
  syncUI(); apply();
}
dateFromEl.addEventListener('input', onDateChange);
dateFromEl.addEventListener('change', onDateChange);
dateToEl.addEventListener('input', onDateChange);
dateToEl.addEventListener('change', onDateChange);
dateClearEl.addEventListener('click', () => {
  dateFrom = MIN_DATE; dateTo = MAX_DATE;
  dateFromEl.value = MIN_DATE; dateToEl.value = MAX_DATE;
  syncUI(); apply();
});

function syncUI(){
  document.querySelectorAll('.chip[data-dim]').forEach(chip => {
    chip.classList.toggle('on', sel[chip.dataset.dim].has(chip.dataset.val));
  });
  document.querySelectorAll('.lg-row').forEach(row => {
    row.classList.toggle('off', !sel[row.dataset.dim].has(row.dataset.val));
  });
  const isDateFiltered = dateFrom !== MIN_DATE || dateTo !== MAX_DATE;
  dateWrap.classList.toggle('filtered', isDateFiltered);
  const pinBtn = document.getElementById('pinned-only-btn');
  if (pinBtn) pinBtn.classList.toggle('on', pinnedOnly);
}
document.getElementById('pinned-only-btn').addEventListener('click', () => {
  pinnedOnly = !pinnedOnly;
  syncUI(); apply();
});
function toggleVal(dim, val, on){
  if (on) sel[dim].add(val); else sel[dim].delete(val);
  syncUI(); apply();
}
document.querySelectorAll('.lg-row').forEach(row =>
  row.addEventListener('click', ev => {
    ev.stopPropagation();
    const dim = row.dataset.dim, val = row.dataset.val;
    toggleVal(dim, val, !sel[dim].has(val));
  }));
document.querySelectorAll('#modebar button').forEach(b =>
  b.addEventListener('click', () => {
    mode = b.dataset.mode;
    document.querySelectorAll('#modebar button').forEach(x =>
      x.classList.toggle('on', x === b));
    apply();
  }));
document.getElementById('reset').addEventListener('click', () => {
  resetFilters();
  searchStr = ''; document.getElementById('search').value = '';
  selectedPid = null;
  pinnedOnly = false;
  dateFrom = MIN_DATE; dateTo = MAX_DATE;
  dateFromEl.value = MIN_DATE; dateToEl.value = MAX_DATE;
  mode = DEFAULT_MODE;
  document.querySelectorAll('#modebar button').forEach(x =>
    x.classList.toggle('on', x.dataset.mode === mode));
  selectStudy(null); syncUI(); apply();
});
/* ---------- left-to-right build reveal ---------- */
const REDUCE_MOTION = matchMedia('(prefers-reduced-motion: reduce)').matches;
const REVEAL_SPAN = 1400, REVEAL_FADE = 450;
let revealTimer = null;
function revealTimeline(){
  if (REDUCE_MOTION) return;
  clearTimeout(revealTimer);
  const span = GEOM.x1 - GEOM.x0;
  let maxDelay = 0;
  for (const n of nodes){
    const d = Math.max(0, Math.min(1, (n.rec.xm - GEOM.x0) / span)) * REVEAL_SPAN;
    maxDelay = Math.max(maxDelay, d);
    const ds = d.toFixed(0) + 'ms';
    n.gMark.style.transitionDelay = ds;
    n.gStem.style.transitionDelay = ds;
    n.gCard.style.transitionDelay = ds;
  }
  svg.classList.add('pre-reveal');
  void svg.getBoundingClientRect();        // flush: nodes compute invisible before transitions arm
  svg.classList.add('revealing');
  svg.classList.remove('pre-reveal');      // staggered fade-in sweeps left -> right
  revealTimer = setTimeout(() => {
    svg.classList.remove('revealing');
    for (const n of nodes){
      n.gMark.style.transitionDelay = '';
      n.gStem.style.transitionDelay = '';
      n.gCard.style.transitionDelay = '';
    }
  }, maxDelay + REVEAL_FADE);
}

/* ---------- full screen ---------- */
const figbox = document.getElementById('figbox');
const tlToggle = document.getElementById('tl-toggle');
const fsBtn = document.getElementById('fs-btn');
const fsLbl = document.getElementById('fs-lbl');
const fsIco = document.getElementById('fs-ico');
const cohortbox = document.getElementById('cohortbox');
const cohortToggle = document.getElementById('cohort-toggle');
const benchbox = document.getElementById('benchbox');
const f2FsBtn = document.getElementById('f2-fs-btn');
const f2FsLbl = document.getElementById('f2-fs-lbl');
const f2FsIco = document.getElementById('f2-fs-ico');
const benchToggle = document.getElementById('bench-toggle');
const cardsbox = document.getElementById('cardsbox');
const cardsToggle = document.getElementById('cards-toggle');
const FS_ENTER_PATH = 'M2 6V2h4M14 6V2h-4M2 10v4h4M14 10v4h-4';
const FS_EXIT_PATH  = 'M6 2v4H2M10 2v4h4M6 14v-4H2M10 14v-4h4';
function isBoxFs(box){
  return Boolean(document.fullscreenElement === box ||
                 document.webkitFullscreenElement === box ||
                 box.classList.contains('is-fullscreen'));
}
function isFs(){ return isBoxFs(figbox) || isBoxFs(benchbox); }
function fitTimeline(){
  const full = isBoxFs(figbox);
  const {width, height} = svg.getBoundingClientRect();
  if (full && (!width || !height)) return;
  // Expand only the dimension with spare room. Keep the label gutter,
  // legend sizes, marker shapes and fonts at their original SVG scale.
  const ratio = full ? width / height : baseWidth / baseHeight;
  const w = full ? Math.max(baseWidth, baseHeight * ratio) : baseWidth;
  const h = full ? Math.max(baseHeight, baseWidth / ratio) : baseHeight;
  if (baseView.width === Math.fround(w) && baseView.height === Math.fround(h)) return;
  spreadX = 1 + (w - baseWidth) / (GEOM.sx1 - GEOM.sx0);
  spreadY = h / baseHeight;
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  for (const [node, coords] of axisCoords){
    for (const [key, v] of coords){
      const pos = key.startsWith('y') ? v * spreadY
        : v + Math.max(0, v - GEOM.sx0) * (spreadX - 1);
      node.setAttribute(key, pos);
    }
  }
  for (const legend of svg.querySelectorAll('.legend')){
    const x = legend.querySelector('.frame').x.baseVal.value;
    legend.setAttribute('transform', `translate(${(x - GEOM.sx0) * (spreadX - 1)},0)`);
  }
  drawTimeline(visibleNodes());
}
new ResizeObserver(() => { if (isBoxFs(figbox)) fitTimeline(); }).observe(svg);

function syncFsUI(){
  const on1 = isBoxFs(figbox);
  fsLbl.textContent = on1 ? 'Exit full screen' : 'Full screen';
  fsIco.innerHTML = `<path d="${on1 ? FS_EXIT_PATH : FS_ENTER_PATH}"/>`;
  const on2 = isBoxFs(benchbox);
  f2FsLbl.textContent = on2 ? 'Exit full screen' : 'Full screen';
  f2FsIco.innerHTML = `<path d="${on2 ? FS_EXIT_PATH : FS_ENTER_PATH}"/>`;
  document.body.style.overflow =
    (figbox.classList.contains('is-fullscreen') || benchbox.classList.contains('is-fullscreen')) ? 'hidden' : '';
  fitTimeline();
  if (on1 && !tlWasFs) revealTimeline();   // entering the timeline full screen replays the build
  tlWasFs = on1;
}
function exitFs(){
  if ((document.fullscreenElement === figbox || document.fullscreenElement === benchbox) && document.exitFullscreen)
    document.exitFullscreen().catch(() => {});
  else if ((document.webkitFullscreenElement === figbox || document.webkitFullscreenElement === benchbox) && document.webkitExitFullscreen)
    document.webkitExitFullscreen();
  figbox.classList.remove('is-fullscreen');
  benchbox.classList.remove('is-fullscreen');
  syncFsUI();
}
let tlWasFs = false;   // edge-trigger: exitFs() runs syncFsUI while fullscreenElement
                       // is not cleared yet, so a level check would replay on exit
function toggleBoxFs(box){
  if (isBoxFs(box)){ exitFs(); return; }
  if (isFs()) exitFs();
  const req = box.requestFullscreen || box.webkitRequestFullscreen;
  if (req){
    try {
      const p = req.call(box);
      if (p && typeof p.catch === 'function')
        p.catch(() => { box.classList.add('is-fullscreen'); syncFsUI(); });
    } catch (_) {
      box.classList.add('is-fullscreen'); syncFsUI();
    }
  } else {
    box.classList.add('is-fullscreen'); syncFsUI();
  }
}
function toggleFs(){ toggleBoxFs(figbox); }
fsBtn.addEventListener('click', ev => { ev.stopPropagation(); toggleBoxFs(figbox); });
f2FsBtn.addEventListener('click', ev => { ev.stopPropagation(); toggleBoxFs(benchbox); });
document.addEventListener('fullscreenchange', syncFsUI);
document.addEventListener('webkitfullscreenchange', syncFsUI);

tlToggle.addEventListener('click', () => {
  const hidden = figbox.style.display === 'none';
  figbox.style.display = hidden ? '' : 'none';
  tlToggle.textContent = hidden ? 'Hide' : 'Show';
});

cohortToggle.addEventListener('click', () => {
  const hidden = cohortbox.style.display === 'none';
  cohortbox.style.display = hidden ? '' : 'none';
  cohortToggle.textContent = hidden ? 'Hide' : 'Show';
});

const opendataBox = document.getElementById('opendatabox');
const opendataToggle = document.getElementById('opendata-toggle');
opendataToggle.addEventListener('click', () => {
  const hidden = opendataBox.style.display === 'none';
  opendataBox.style.display = hidden ? '' : 'none';
  opendataToggle.textContent = hidden ? 'Hide' : 'Show';
});

document.querySelectorAll('.cohort-row').forEach(row => {
  const pid = row.dataset.pid;
  row.addEventListener('click', () => {
    selectedPid = (selectedPid === pid) ? null : pid;
    apply();
  });
});

// Open Data table, Fig. 1 group: clicking a row selects that study on the
// timeline (same as clicking its card or a benchmark bar); rows dim when
// the current filters hide the study. The companion / reference groups
// below stay static rows.
document.querySelectorAll('.open-row').forEach(row => {
  row.addEventListener('click', ev => {
    ev.stopPropagation();
    selectStudy(row.dataset.sid, true);
  });
});

benchToggle.addEventListener('click', () => {
  const hidden = benchbox.style.display === 'none';
  benchbox.style.display = hidden ? '' : 'none';
  benchToggle.textContent = hidden ? 'Hide' : 'Show';
});

const lexbox = document.getElementById('lexbox');
const lexToggle = document.getElementById('lex-toggle');
lexToggle.addEventListener('click', () => {
  const hidden = lexbox.style.display === 'none';
  lexbox.style.display = hidden ? '' : 'none';
  lexToggle.textContent = hidden ? 'Hide' : 'Show';
});

cardsToggle.addEventListener('click', () => {
  const hidden = cardsbox.style.display === 'none';
  cardsbox.style.display = hidden ? '' : 'none';
  cardsToggle.textContent = hidden ? 'Hide' : 'Show';
});

document.querySelectorAll('.f2-slot').forEach(slot => {
  const sid = slot.dataset.id;
  slot.addEventListener('click', ev => {
    ev.stopPropagation();
    selectStudy(sid, true);
  });
  slot.addEventListener('mouseenter', () => {
    document.querySelectorAll(`.f2-slot[data-id="${sid}"]`).forEach(s => s.classList.add('hovered'));
  });
  slot.addEventListener('mouseleave', () => {
    document.querySelectorAll(`.f2-slot[data-id="${sid}"]`).forEach(s => s.classList.remove('hovered'));
  });
});

let debounce = null;
document.getElementById('search').addEventListener('input', e => {
  clearTimeout(debounce);
  debounce = setTimeout(() => { searchStr = e.target.value.trim().toLowerCase(); apply(); }, 120);
});

/* squeeze any legend text that the browser renders wider than its frame
   (frames come from matplotlib's own measurements; Segoe UI Bold can run a
   few px wider than DejaVu, e.g. the "DECODING MODE" title) */
for (const g of svg.querySelectorAll('g.legend')){
  const fb = g.querySelector('rect.frame').getBBox();
  for (const t of g.querySelectorAll('text')){
    const tb = t.getBBox();
    if (tb.x + tb.width > fb.x + fb.width - 10){
      t.setAttribute('textLength', (fb.x + fb.width - 10 - tb.x).toFixed(1));
      t.setAttribute('lengthAdjust', 'spacingAndGlyphs');
    }
  }
}

syncUI();
apply();
revealTimeline();
</script>
</body>
</html>
"""

_COHORT_NUM_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
    8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen",
    14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
    19: "nineteen", 20: "twenty", 21: "twenty-one", 22: "twenty-two",
    23: "twenty-three", 24: "twenty-four", 25: "twenty-five", 26: "twenty-six",
    27: "twenty-seven", 28: "twenty-eight", 29: "twenty-nine", 30: "thirty",
}


def _cohort_link_html(rec: dict[str, Any], label: str) -> str:
    """Announcement/home-use anchor for a Table 1 cell (study record -> href)."""
    import html as html_lib
    href = (f"https://doi.org/{rec['doi']}" if rec.get("doi") else rec.get("url", ""))
    if not href:
        return html_lib.escape(label)
    return (f'<a href="{html_lib.escape(href, quote=True)}" target="_blank" rel="noopener" '
            f'onclick="event.stopPropagation()">{html_lib.escape(label)}</a>')


def _cohort_cell(value: Any) -> str:
    """One Table 1 cell: scalar or list (one <br> line per entry); 'n/r' italicized."""
    import html as html_lib
    vals = value if isinstance(value, list) else [value]
    strs = [html_lib.escape(str(v)) for v in vals]
    if strs == ["n/r"]:
        return '<span class="nr">n/r</span>'
    return "<br>".join(strs)


def _cohort_home_entry_html(home: dict[str, Any],
                            rec_by_id: dict[str, dict[str, Any]]) -> str:
    """One Home-use cell line: n/a / n/r / Not yet / Promising / hours citation."""
    status = home["status"]
    if status == "n_a":
        return "n/a"
    if status == "not_yet":
        return ('<span class="nyet-badge" title="Performance has not reached the '
                'Promising criteria; home use not yet feasible">Not yet</span>')
    rec = rec_by_id[home["ref"]]
    if status == "n_r":
        # Home-use status not reported; the citation anchors the source that
        # lacks the report (mirrors the sister repo's italic n/r + \\cite).
        return ('<span class="nr">n/r</span> '
                + _cohort_link_html(rec, f"{rec['citation']} \u2197"))
    if status == "promising":
        # English-decoded studies are judged on the WER criterion; the Chinese
        # dual-target trial (F1) on the CER criterion (see participants.yaml
        # header) -- the badge tooltip names which criterion applies.
        crit = ("Chinese criteria: online, vocab &gt; 3.5k, CER &lt; 12.8%, vocal paralysis"
                if home["ref"] == "fudan2026" else
                "English criteria: online, vocab &gt; 71.4k, WER &lt; 12.8%, vocal paralysis")
        badge = (f'<span class="prom-badge" title="{crit}">Promising</span>')
        return badge + " " + _cohort_link_html(rec, f"{rec['citation']} \u2197")
    # hours: independent home use with cumulative totals
    return _cohort_link_html(rec, f"{home.get('text') or 'home use'} \u2197")


def _cohort_rows_html(cohort_rows: list[dict[str, Any]],
                      study_records: list[dict[str, Any]]) -> str:
    """Emit the interactive HTML Table 1 <tr> rows from participants.yaml data.

    Rows are grouped into the four evidence-tier blocks -- Peer-reviewed papers,
    Preprints, Conference abstracts, News reports -- with one
    ``<tr class="cohort-group">`` header per non-empty block (a participant
    sits in the strongest tier reporting it). Within a block the
    participants.yaml order is kept (stable sort), mirroring the sister
    review repo's generated ``table1_cohort.tex`` row for row.
    """
    import html as html_lib
    rec_by_id = {rec["id"]: rec for rec in study_records}
    ordered = sorted(cohort_rows, key=lambda r: EVIDENCE_TIERS.index(r["tier"]))
    trs = []
    for tier in EVIDENCE_TIERS:
        members = [row for row in ordered if row["tier"] == tier]
        if not members:
            continue
        header = TIER_HEADERS[tier]
        trs.append(
            f'        <tr class="cohort-group"><td colspan="11">'
            f'<em>{html_lib.escape(header)} ({len(members)})</em></td></tr>')
        for row in members:
            pid = row["pid"]
            if row["speech"] == "natural":
                suffix, tip = "\u25b2", "Can speak naturally"
            else:
                suffix = "\u25b3"
                tip = (f"Vocal paralysis ({row['speech_note']})"
                       if row["speech_note"] else "Vocal paralysis")
            home_html = "<br>".join(
                _cohort_home_entry_html(h, rec_by_id) for h in row["home_use"]
            )
            trs.append(
                f'        <tr class="cohort-row" data-pid="{html_lib.escape(pid)}">\n'
                f'          <td class="cohort-pid">{html_lib.escape(pid)}'
                f'<span class="cohort-sp" title="{html_lib.escape(tip, quote=True)}">{suffix}</span></td>\n'
                f'          <td>{html_lib.escape(row["institute"])}</td>'
                f'<td>{html_lib.escape(row["etiology"])}</td>'
                f'<td>{html_lib.escape(row["electrode_display"])}</td>'
                f'<td>{_cohort_cell(row["ch_impl"])}</td>'
                f'<td>{_cohort_cell(row["ch_dec"])}</td>'
                f'<td>{_cohort_cell(row["side"])}</td>\n'
                f'          <td>{_cohort_cell(row["modality"])}</td>'
                f'<td>{_cohort_cell(row["interval"])}</td>'
                f'<td>{_cohort_cell(row["implanted"])}</td>'
                f'<td>{home_html}</td>\n'
                f'        </tr>')
    return "\n".join(trs)


def _cohort_compress_ids(pids: list[str]) -> str:
    """Compress consecutive numbered IDs sharing a prefix: V1, V2, V3 -> 'V1–V3'."""
    import re
    out = []
    i = 0
    while i < len(pids):
        m = re.match(r"^(.*?)(\d+)$", pids[i])
        if not m:
            out.append(pids[i])
            i += 1
            continue
        prefix, num = m.group(1), int(m.group(2))
        j = i + 1
        while j < len(pids):
            m2 = re.match(r"^(.*?)(\d+)$", pids[j])
            if m2 and m2.group(1) == prefix and int(m2.group(2)) == num + (j - i):
                j += 1
            else:
                break
        if j - i >= 3:
            out.append(f"{pids[i]}\u2013{pids[j - 1]}")
        else:
            out.extend(pids[i:j])
        i = j
    return ", ".join(out)


def _cohort_aria_label(cohort_rows: list[dict[str, Any]]) -> str:
    n = len(cohort_rows)
    word = _COHORT_NUM_WORDS.get(n, str(n))
    return (f"Table 1: The {word} participants of the "
            f"communication-neuroprosthesis literature and company reports, "
            f"grouped by the strongest source type reporting each participant: "
            f"peer-reviewed papers, preprints, conference abstracts, and news "
            f"reports")


def _cohort_footnote_html(cohort_rows: list[dict[str, Any]]) -> str:
    total = len(cohort_rows)
    n_nat = sum(1 for r in cohort_rows if r["speech"] == "natural")
    n_par = total - n_nat
    coined = _cohort_compress_ids([r["pid"] for r in cohort_rows if r["coined"]])
    return (f"      <b>\u25b2</b> can speak naturally ({n_nat}/{total}) \u00b7 "
            f"<b>\u25b3</b> vocal paralysis ({n_par}/{total}) \u00b7 "
            f"<b>{coined}</b> coined IDs \u00b7 "
            f"<b>n/r</b> = not reported \u00b7 <b>n/a</b> = not applicable \u00b7 "
            f"<b>Not yet</b> = performance below the Promising criteria \u00b7\n"
            f"      <b>Promising criteria (English)</b> = online, vocab &gt; 71.4k, WER &lt; 12.8%, vocal paralysis · "
            f"<b>Promising criteria (Chinese)</b> = online, vocab &gt; 3.5k, CER &lt; 12.8%, vocal paralysis")


def _open_anchor(href: str, label: str) -> str:
    """External anchor for the open-data table. stopPropagation keeps clicks
    on the link from also firing the Fig. 1 rows' study-selection handler."""
    import html as html_lib
    return (f'<a href="{html_lib.escape(href, quote=True)}" target="_blank" '
            f'rel="noopener" onclick="event.stopPropagation()">'
            f'{html_lib.escape(label)}</a>')


def _open_metric_cell(value: Any) -> str:
    """One metric cell: 'n/r' italicized, everything else escaped as-is."""
    import html as html_lib
    v = str(value).strip()
    if v.lower() == "n/r":
        return '<span class="nr">n/r</span>'
    return html_lib.escape(v)


def _open_speed_cell(speed: str) -> str:
    """wpm cell: bare wpm numbers drop their unit (the header already says
    wpm); cpm numbers are converted at 5 cpm = 1 wpm (Willett et al., 2021's
    90 cpm handwriting rate reads 18; Fan et al., 2023's 73.2 cpm reads
    14.64); ranges keep their structure."""
    import re
    v = str(speed).strip()
    if v.lower() == "n/r":
        return '<span class="nr">n/r</span>'
    if v.endswith("cpm"):
        nums = v[: -len("cpm")].strip()
        v = re.sub(r"\d+(?:\.\d+)?", lambda m: "%g" % (float(m.group()) / 5), nums)
    elif v.endswith("wpm"):
        v = v[: -len("wpm")].strip()
    return _open_metric_cell(v)


def _open_wer_cell(wer: str) -> str:
    """WER cell: numbers only -- strip the 'WER ' / 'listener ' prose prefixes
    (the header already says WER); other metric tags (e.g. CER) stay."""
    v = str(wer).strip()
    if v.lower().startswith("listener "):
        v = v[len("listener "):].strip()
    if v[:4].upper() == "WER ":
        v = v[4:].strip()
    return _open_metric_cell(v)


def _open_vocab_cell(vocab: str) -> str:
    """Vocab cell: 'vocab 125k' -> '125k', 'open vocab' -> 'open'."""
    v = str(vocab).strip()
    if v.lower().startswith("vocab "):
        v = v[len("vocab "):].strip()
    if v.lower() == "open vocab":
        v = "open"
    return _open_metric_cell(v)


def _open_gb_cell(gb: Any) -> str:
    """GB cell from a numeric size (None / missing -> 'n/r')."""
    if gb is None:
        return '<span class="nr">n/r</span>'
    return "%g" % gb


def _open_data_cell(data_doi: str, data_url: str) -> str:
    """Dataset link cell: Dryad / Zenodo / OSF label from the deposit prefix."""
    if data_doi:
        label = ("Dryad" if data_doi.startswith("10.5061/")
                 else "Zenodo" if data_doi.startswith("10.5281/") else "DOI")
        return _open_anchor(f"https://doi.org/{data_doi}", f"{label} \u2197")
    if data_url:
        label = "OSF" if "osf.io" in data_url else "Link"
        return _open_anchor(data_url, f"{label} \u2197")
    return '<span class="nr">n/a</span>'


def _open_group_tr(header: str, n: int) -> str:
    """Group header row, mirroring Table 1's evidence-tier block headers."""
    import html as html_lib
    return (f'        <tr class="cohort-group"><td colspan="9">'
            f'<em>{html_lib.escape(header)} ({n})</em></td></tr>')


_OPEN_ELEC_LBL = {"ecog": "ECoG", "utah": "Utah", "thin_film": "thin-film",
                  "microwire": "microwire"}


def _open_fig1_tr(rec: dict[str, Any], etio_by_pid: dict[str, str]) -> str:
    """One Fig-1 open-study row, built from the studies.yaml record; the
    etiology cell deduplicates the participants.yaml etiologies of the
    study's participants (order-preserving)."""
    import html as html_lib
    metrics = rec["metrics"]
    href = (f"https://doi.org/{rec['doi']}" if rec["doi"] else rec["url"])
    study_cell = (_open_anchor(href, rec["citation"]) if href
                  else html_lib.escape(rec["citation"]))
    pids_title = html_lib.escape(" / ".join(rec["participants"]), quote=True)
    etios = []
    for pid in rec["unique_pids"]:
        e = etio_by_pid.get(pid)
        if e and e not in etios:
            etios.append(e)
    etio_cell = _open_metric_cell(" / ".join(etios) if etios else "n/r")
    return (f'        <tr class="open-row" data-sid="{html_lib.escape(rec["id"])}">\n'
            f'          <td>{study_cell}</td>'
            f'<td>{html_lib.escape(_OPEN_ELEC_LBL.get(rec["electrode"], rec["electrode"]))}</td>'
            f'<td title="{pids_title}">{rec["n_count"]}</td>'
            f'<td>{etio_cell}</td>'
            f'<td>{_open_speed_cell(metrics.get("speed", "n/r"))}</td>'
            f'<td>{_open_wer_cell(metrics.get("wer", "n/r"))}</td>'
            f'<td>{_open_vocab_cell(metrics.get("vocab_size", "n/r"))}</td>'
            f'<td>{_open_gb_cell(rec.get("data_gb"))}</td>'
            f'<td>{_open_data_cell(rec["data_doi"], rec["data_url"])}</td>\n'
            f'        </tr>')


def _open_extra_tr(row: dict[str, Any]) -> str:
    """One studies.yaml `open_datasets` row (BrainGate companion / Table-4
    reference)."""
    import html as html_lib
    ref = str(row.get("ref", ""))
    href = f"https://doi.org/{ref}" if ref.startswith("10.") else ref
    study_cell = (_open_anchor(href, row["citation"]) if href
                  else html_lib.escape(row["citation"]))
    pids_title = html_lib.escape(str(row.get("pids", "")), quote=True)
    link_lbl = "{} \u2197".format(row["link_label"])
    return (f'        <tr>\n'
            f'          <td>{study_cell}</td>'
            f'<td>{html_lib.escape(row["modality"])}</td>'
            f'<td title="{pids_title}">{html_lib.escape(str(row["n"]))}</td>'
            f'<td>{_open_metric_cell(row["etiology"])}</td>'
            f'<td>{_open_speed_cell(row["speed"])}</td>'
            f'<td>{_open_wer_cell(row["wer"])}</td>'
            f'<td>{_open_vocab_cell(row["vocab"])}</td>'
            f'<td>{_open_gb_cell(row.get("gb"))}</td>'
            f'<td>{_open_anchor(row["link"], link_lbl)}</td>\n'
            f'        </tr>')


_OPEN_FIG1_HEADER = "Open data in Fig. 1"
_OPEN_EXTRA_HEADERS = [
    ("bg", "BrainGate companion datasets"),
    ("xsubj", "Cross-user generalization references"),
]


def _open_rows_html(study_records: list[dict[str, Any]],
                    cohort_rows: list[dict[str, Any]],
                    open_datasets: list[dict[str, Any]]) -> str:
    """Emit the "Open Data" table rows in three group blocks, mirroring how
    Table 1 groups its participants by evidence tier: the Fig. 1 open-data
    studies (from the studies.yaml records, so new open studies appear
    automatically; etiology derived from the participants.yaml cohort), then
    the studies.yaml `open_datasets` rows (BrainGate companion releases; the
    review paper's Table 4 open multi-user corpora)."""
    etio_by_pid = {row["pid"]: str(row["etiology"]) for row in cohort_rows}
    open_recs = [r for r in study_records
                 if r["data_availability"] == "open" and isinstance(r["metrics"], dict)]
    trs = [_open_group_tr(_OPEN_FIG1_HEADER, len(open_recs))]
    trs.extend(_open_fig1_tr(rec, etio_by_pid) for rec in open_recs)
    for key, header in _OPEN_EXTRA_HEADERS:
        rows = [r for r in open_datasets if r["group"] == key]
        trs.append(_open_group_tr(header, len(rows)))
        trs.extend(_open_extra_tr(row) for row in rows)
    return "\n".join(trs)


_OPEN_ARIA = ("Open-data releases: the Fig. 1 open-data studies, BrainGate companion "
             "datasets, and open cross-user generalization references, with "
             "modality, participants, etiology, speed, error rate, vocabulary, "
             "deposit size, and dataset links")
_OPEN_FOOT = ("Beyond-Fig. 1 sources: the BrainGate open-dataset tally and the review "
              "paper's Table 4 \u2014 open releases only")

_LEX_ARIA = ("Table 2: Released words, decoding graph units (T, L, G), word lengths, "
             "and sentence sources across the eight large-vocabulary or open-ended "
             "open-data studies (11 participant splits)")
_LEX_FOOT = (
    "<b>Decoding graph (<i>T</i> &#8728; <i>L</i> &#8728; <i>G</i>):</b> "
    "41 phn (CTC) = 39 English phonemes + <code>SIL</code> + CTC <code>blank</code>; "
    "32 char (CE) = 26 letters + space + 4 punctuation marks (<code>. , ' ?</code>) + character-start channel; "
    "32 char (CTC) = same 31 characters + CTC <code>blank</code>; "
    "31 char (CTC) = 26 letters + space + 3 punctuation marks (<code>. , ?</code>) + CTC <code>blank</code>; "
    "None (voice) = direct neural-to-acoustic synthesis bypassing <i>T</i> &#8728; <i>L</i> &#8728; <i>G</i>. "
    "Lengths are token-weighted mean &plusmn; sample SD (transcripts casefolded and punctuation-stripped without lemmatization). "
    "Willett 2021: offline bigram lexicon; Kunz 2025 (T15, T16) and Jude 2026b reuse the shared 125,074-word BrainGate speech lexicon. "
    "Open: no finite lexicon (direct speech synthesis); <i>n/a</i>: not applicable to modality. "
    "BNC: British National Corpus; SWB: Switchboard; OWT2: OpenWebText2."
)


def _lex_rows_html(lexical_coverage: list[dict[str, Any]]) -> str:
    """Emit Table 2 <tr> rows (clickable via .open-row + data-sid)."""
    import html as html_lib
    trs = []
    for row in lexical_coverage:
        lex_val = row["public_lexicon"]
        lex_str = f"{lex_val:,}" if isinstance(lex_val, int) else html_lib.escape(str(lex_val))
        phn = (html_lib.escape(str(row["phonemes_per_word"]))
               if row["phonemes_per_word"] else '<span class="nr">n/a</span>')
        chr_w = (html_lib.escape(str(row["chars_per_word"]))
                 if row["chars_per_word"] else '<span class="nr">n/a</span>')
        trs.append(
            f'        <tr class="open-row" data-sid="{html_lib.escape(str(row["study_id"]))}" '
            f'data-pid="{html_lib.escape(str(row["pid"]))}">\n'
            f'          <td>{html_lib.escape(str(row["citation"]))}</td>\n'
            f'          <td class="cohort-pid">{html_lib.escape(str(row["pid"]))}</td>\n'
            f'          <td>{html_lib.escape(str(row["token_t"]))}</td>\n'
            f'          <td class="num">{int(row["released_words"]):,}</td>\n'
            f'          <td class="num">{int(row["released_unique"]):,}</td>\n'
            f'          <td class="num">{lex_str}</td>\n'
            f'          <td class="num">{phn}</td>\n'
            f'          <td class="num">{chr_w}</td>\n'
            f'          <td class="wrap">{html_lib.escape(str(row["sentence_sources"]))}</td>\n'
            f'        </tr>'
        )
    return "\n".join(trs)


def export_interactive_html(
    out_html: str,
    studies: list[dict[str, Any]],
    geom: dict[str, Any],
    counts_summary: dict[str, Any],
    verify_overlaps: bool = True,
) -> None:
    """Write the single-file interactive SVG + HTML edition of the timeline.

    Reuses the Pass-2 measured card geometries for a pixel-identical initial view,
    then re-runs the same packing solver in JavaScript whenever the reader toggles
    the legend or sidebar filters, embeds the interactive SVG of Figure 2's upper
    half (Panels a-d) between the selected-study spotlight and the study cards,
    and renders one standalone study card per publication below.

    Parameters
    ----------
    out_html : str
        Destination path for the generated ``.html`` artifact.
    studies : list of dict of str to Any
        Structured study records produced by :func:`load_studies`, augmented with
        Pass-2 layout fields (``hw``, ``static_cx``, ``static_y``, ``static_side``,
        ``static_mark_x``, ``static_mark_y``).
    geom : dict of str to Any
        Data-to-SVG geometry payload captured from the Matplotlib figure.
    counts_summary : dict of str to Any
        Cohort summary containing ``total_unique`` and ``metadata`` used for
        the live participant counters.
    verify_overlaps : bool, default=True
        Whether to run the pairwise text bounding-box overlap check on Figure 2's
        upper half before emitting SVG.

    Returns
    -------
    None
        The output is written directly to ``out_html``.
    """
    import html as html_lib
    meta = counts_summary.get("metadata", {})
    cohort_rows = counts_summary.get("cohort_rows", [])
    meta_out = {
        "title": str(meta.get("title", "Living Timeline of Communication Neuroprostheses")),
        "total_unique": counts_summary.get("total_unique", 0),
    }
    # Visible <h1> carries the underline span (TITLE_UNDERLINE); the
    # browser-tab <title> substitutes the plain escaped text instead.
    title_esc = html_lib.escape(meta_out["title"])
    title_h1 = (title_esc.replace(TITLE_UNDERLINE, f"<u>{TITLE_UNDERLINE}</u>", 1)
                if TITLE_UNDERLINE and TITLE_UNDERLINE in title_esc else title_esc)
    f2_svg_inner, f2_vw, f2_vh, f2_tot_a = _build_fig2_upper_svg(
        studies, verify_overlaps=verify_overlaps
    )
    studies_json = json.dumps(studies, ensure_ascii=False).replace("</", "<\\/")
    doc = (_HTML_TEMPLATE
           .replace("__CHROME__", _build_chrome_svg(geom))
           .replace("__CARD_FS1__", str(CARD_FS1))
           .replace("__CARD_FS2__", str(CARD_FS2))
           .replace("__PACK_ROW_PENALTY__", str(PACK_ROW_PENALTY))
           .replace("__STAR_IDS__", "[" + ", ".join("'{}'".format(s) for s in sorted(STAR_IDS)) + "]")
           .replace("__FIG2_UPPER__", f2_svg_inner)
           .replace("__F2_TOT_A__", str(f2_tot_a))
           .replace("__F2_VW__", str(f2_vw))
           .replace("__F2_VH__", str(f2_vh))
           .replace("__STUDIES__", studies_json)
           .replace("__GEOM__", json.dumps(geom, ensure_ascii=False).replace("</", "<\\/"))
           .replace("__META__", json.dumps(meta_out, ensure_ascii=False).replace("</", "<\\/"))
           .replace("__COHORT_ARIA__", html_lib.escape(_cohort_aria_label(cohort_rows)))
           .replace("__COHORT_ROWS__", _cohort_rows_html(cohort_rows, studies))
           .replace("__COHORT_FOOT__", _cohort_footnote_html(cohort_rows))
           .replace("__OPEN_ARIA__", html_lib.escape(_OPEN_ARIA))
           .replace("__OPEN_ROWS__", _open_rows_html(studies, cohort_rows,
                                                    counts_summary.get("open_datasets", [])))
           .replace("__OPEN_FOOT__", _OPEN_FOOT)
           .replace("__LEX_ARIA__", html_lib.escape(_LEX_ARIA))
           .replace("__LEX_ROWS__", _lex_rows_html(counts_summary.get("lexical_coverage", [])))
           .replace("__LEX_FOOT__", _LEX_FOOT)
           .replace("__TITLE__", title_esc)
           .replace("__TITLE_H1__", title_h1)
           .replace("__VW__", f'{geom["sx1"] + 8:.0f}')
           .replace("__VH__", f'{geom["sy1"] + 8:.0f}'))
    with open(out_html, "w", encoding="utf-8", newline="\n") as f:
        f.write(doc)


def main() -> None:
    """Parse CLI arguments, render all timeline artifacts, and print the summary.

    Returns
    -------
    None
        Prints the rendered card count, cohort totals, and overlap-gate status
        to standard output.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yaml", default=os.path.join(here, "studies.yaml"),
                    help="Path to studies.yaml")
    ap.add_argument("--out",
                    default=os.path.join(here, "communication_neuroprostheses_timeline"),
                    help="Output stem for .png and .pdf")
    ap.add_argument("--check-overlaps", action="store_true", default=True,
                    help="Run bounding-box overlap check before saving (default: True)")
    args = ap.parse_args()

    n_cards, summary = render_timeline(
        yaml_path=args.yaml,
        out_stem=args.out,
        verify_overlaps=args.check_overlaps,
    )
    print(f"[ok] Rendered {n_cards} cards -> {args.out}.{{png,pdf}}")
    print(f"[ok] Interactive edition -> {args.out}.html")
    print(f"     Cohort: {summary['total_unique']} unique participants "
          f"({summary['lane_totals']['speech']} speech, "
          f"{summary['lane_totals']['typing']} typing, "
          f"{summary['lane_totals']['handwriting']} handwriting)")
    print("     Overlap check: ALL CLEAN")


if __name__ == "__main__":
    main()
