# AGENTS.md — `communication-neuroprostheses-timeline/`

This repository maintains the **Living Timeline of Communication Neuroprostheses for People with Paralysis (2021–present)**—a weekly-updated dataset (`studies.yaml`) and a self-contained two-pass Matplotlib layout/verification engine (`render_timeline.py`) that produces publication-grade raster (`.png`) and vector (`.pdf`) figures across three modality lanes (`speech`, `typing`, `handwriting`).

**Working language: English.** All commits (messages), code comments, commit messages written by automation, and agent/user-facing communication in this repository must use English. (`README.zh-CN.md` is the sole exception as the Simplified Chinese documentation mirror.)

---

## Repository Contents

| File | Role | Edit Policy |
|---|---|---|
| [`studies.yaml`](studies.yaml) | **Single source of truth for study cards**: citations, dates, the 6 visual-encoding dimensions, `evidence_tier` (citable-venue classification), 4-item `metrics`, participants-per-study, and links. | **Primary file to edit** when adding/updating studies. |
| [`participants.yaml`](participants.yaml) | **Single source of truth for the participant cohort (Table 1)**: one structured row per implanted participant (institute, etiology, channels, modality, implanted date, home use), plus participant-domain metadata (`participant_aliases`). Cross-validated against studies.yaml at load time (pid set, ▲/△ suffixes, lane usage, home_use refs). Drives the interactive HTML Table 1 and the sister review repo's LaTeX cohort table via its thin-wrapper emitter. | **Primary file to edit** when adding/updating participants. |
| [`studies.json`](studies.json) | Auto-generated JSON mirror of `studies.yaml` (written automatically whenever `render_timeline.py` runs with PyYAML installed). | **Do NOT hand-edit.** Always regenerate via `python render_timeline.py`. |
| [`render_timeline.py`](render_timeline.py) | Self-contained two-pass layout solver, invariant gate checker, and PNG/PDF renderer. | Keep strictly **self-contained** (no external repo path dependencies). |
| [`weekly_patrol.py`](weekly_patrol.py) | Automated literature patrol (Europe PMC + arXiv) and preprint-to-journal graduation checker (Crossref `is-preprint-of`). | Edit only when refining search queries or report formatting. |
| [`communication_neuroprostheses_timeline.png`](communication_neuroprostheses_timeline.png) | Rendered 200 DPI raster figure (`31.0 × 22.5 in`, ~1.38 aspect; vertically stretched so the speech lane carries 7+6 label rows and handwriting 2+1; every card is three text lines — bold citation plus a two-line gray metric block). | **Generated artifact** — always re-render after changing `studies.yaml` or `render_timeline.py`. |
| [`communication_neuroprostheses_timeline.pdf`](communication_neuroprostheses_timeline.pdf) | Deterministic vector PDF (`SOURCE_DATE_EPOCH=946684800`, TrueType Type-42 font embedding `pdf.fonttype=42`). | **Generated artifact** — re-render alongside `.png`. |
| [`communication_neuroprostheses_timeline.html`](communication_neuroprostheses_timeline.html) | Single-file **interactive SVG edition** (English-only UI): clickable in-figure legends + chip filters across all 6 dimensions plus `evidence_tier` (data availability incl. purple/gray classes, evidence tier, online/offline, electrode, speech ability, lane) + search, three display modes (reflow / hide-in-place / dim), live cohort recount, an interactive Table 1 cohort overview (all 21 implanted participants in the four evidence-tier groups **Peer-reviewed papers / Preprints / Conference abstracts / News reports** — the strongest tier reporting each participant, row-for-row identical to the sister review repo's `table1_cohort.tex` — clickable to filter by participant) and an interactive SVG of Figure 2's upper half (Panels a–d: 32-study vocabulary funnel, open-sourced dataset size, online WER, and online communication speed) directly below the timeline, followed by the selected-study spotlight and one standalone study card per publication (6 legend dimensions + evidence tier + participants + the 4 structured metrics). Turning to the evidence tiers: the `company news` chip **starts off**, so the timeline opens on the paper's Fig. 1 citable-tiers view (34 cards, 18 plotted participants); toggling it on adds the three announcements back (37 cards, 21 participants; the Reset button returns to the citable-tiers default). **`Decoded output` and `Task instruction` intentionally expose exactly two toggle options each** (`brain-to-voice` / `brain-to-text`, `inner` / `overt-intended`); studies recorded as `both` stay visible while at least one of the two options is on. Reuses Pass-2 measured geometries; re-runs the packing solver in JS on every filter change. Plays a left-to-right build-in reveal (markers + stems + cards, opacity-only, staggered by `year_fraction`) on first load and on every entry into the timeline full screen (edge-triggered in `syncFsUI`; skipped under `prefers-reduced-motion`). | **Generated artifact** — re-render alongside `.png`/`.pdf`; never hand-edit (regenerate via `python render_timeline.py`). |
| [`.github/workflows/weekly_update.yml`](.github/workflows/weekly_update.yml) | GitHub Actions workflow triggered on pushes to `studies.yaml` or `render_timeline.py` on `main`; re-renders `.png`/`.pdf`/`.html` and commits `studies.json`. | Keep font package `fonts-dejavu-core` installed so CI bounding boxes match local runs. |
| [`README.md`](README.md) / [`README.zh-CN.md`](README.zh-CN.md) | English and Simplified Chinese documentation. | Keep both files synchronized when updating schema or rules. |
| [`LICENSE`](LICENSE) | **CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0 International) — this project is a research outcome of **we-linking**; non-commercial use with attribution only, commercial use requires prior written permission. | Do not loosen the non-commercial restriction or remove the we-linking attribution without we-linking's approval. |

---

## Data Flow & How to Run

```text
studies.yaml + participants.yaml  ──►  python render_timeline.py --yaml studies.yaml --out communication_neuroprostheses_timeline --check-overlaps
                        ├──► studies.json / participants.json                 (auto-synced JSON mirrors)
                        ├──► communication_neuroprostheses_timeline.png      (200 DPI raster)
                        ├──► communication_neuroprostheses_timeline.pdf      (Type-42 vector PDF)
                        └──► communication_neuroprostheses_timeline.html     (single-file interactive edition)
```

### Standard Verification Command
Run from the repository root after **any** data or layout change:
```bash
python render_timeline.py --yaml studies.yaml --out communication_neuroprostheses_timeline --check-overlaps
```
Expected clean output:
```text
[ok] Rendered <N> cards -> .../communication_neuroprostheses_timeline.{png,pdf}
[ok] Interactive edition -> .../communication_neuroprostheses_timeline.html
     Cohort: <M> unique participants (...)
     Overlap check: ALL CLEAN
```

---

## Load-Bearing Conventions & Invariants (Do Not Break)

### 0. Card Count ≠ Publication Count
One publication spanning several modality lanes is split into one card per lane with modality-specific metrics and participants (currently only Levin et al., 2026, DOI `10.64898/2026.01.12.699110` → `levin2026_speech` + `levin2026_handwriting`); the `a`/`b` citation suffix stays reserved for genuinely distinct papers (cf. `jude2026a`/`jude2026b`). Hence 37 cards = 36 unique publications (Figure 2 Panel a's 32-card funnel = 31 unique English publications). In the interactive HTML, all "studies" counters (Studies stat, `#tl-count`, `#cards-count`) count **unique publications** via `doi`/`url` dedup (`pubKey`/`PUB_TOTAL`/`visiblePubs` in the template JS) and therefore read 36; only the spotlight position hint ("card X of 37") counts cards. Keep README wording in sync.

### 1. Date Convention (`date` & `year_fraction`)
Every card in `studies.yaml` belongs to one of three entry types and must follow these exact date rules:
1. **Published Journal Articles**: Use the journal's official **Issue Date** (for online-only journals without print issues, such as *Nat. Commun.* or *Adv. Sci.*, use the sole **Article Publication Date**). Citation format: `"Author et al., YYYY"` (with `a`/`b` suffix if disambiguating same-author/same-year studies, or initial prefix like `"Y. Zhang et al., 2026"`).
2. **Preprints & Conference Papers**: Use the preprint posting date (`bioRxiv` / `medRxiv` / `arXiv`) or the conference proceedings publication date (`Interspeech`, `NeurIPS`, etc.).
3. **Company Announcements (Non-Paper Releases)**: Use the official announcement release date, and format `citation` directly as `"Company, yyyy.mm.dd"` (e.g., `"Neuralink, 2026.01.28"`, `"Paradromics, 2026.09.14"`). Store the link in `url:` instead of `doi:`.

- **`year_fraction` overrides `date` for x-placement**: `render_timeline.py` reads `float(entry.get("year_fraction") or date_to_year_fraction(entry["date"]))`. If you update an entry's `date`, either update `year_fraction` to match `round(year + day_of_year / days_in_year, 2)` or omit `year_fraction` so it is computed automatically.

### 2. Six Orthogonal Visual Dimensions (`studies.yaml` Schema)
`load_studies()` validates every entry against strict enums and fails fast on unknown values:
- `lane`: `speech` | `typing` | `handwriting`
- `data_availability`: `open` (`#00A087` teal, placed **directly on** the track line) | `on_request` (`#c07f00` amber) | `closed` (`#cc3324` red) | `preprint` (`#7F7F7F` gray) | `reanalysis` (`#7B3294` purple)
- `decoding_mode`: `online` (solid marker = closed-loop participant demo) | `offline` (hollow white center with colored ring = offline analysis / benchmark reanalysis)
- `electrode`: `ecog` (`o` circle) | `utah` (`s` square) | `thin_film` (`h` hexagon) | `microwire` (`v` down-triangle)
- `participants`: non-empty list of strings; **every string must end with `▲` (`\u25b2`, natural speech intact) or `△` (`\u25b3`, vocal paralysis / dysarthria / anarthria / LIS)**.
  - Re-implant aliases (e.g., `B1r: B1` for Bravo-1's re-implant) live under `metadata.participant_aliases` in `participants.yaml` (previously studies.yaml; both are accepted) so unique cohort totals (`total_unique` and per-lane `n = ... unique participants`) are deduplicated automatically.
  - Optional `n_override: <int>` overrides the displayed `n=` count when a study's participant count differs from `len(participants)`.
- `task_instruction`: `inner` (`◆`) | `intended` (`◇`) | `both` (`◆/◇`) — appended automatically to Line 1 (`citation`).
- `decoded_output`: `voice` (`⬟`) | `text` (`⬠`) | `both` (`⬟/⬠`) — appended automatically after `descriptor` on Line 2.
- `evidence_tier` (required, non-visual classification; 2026-11-30 sync of the sister review repo's Table 1 ruling): `peer` (peer-reviewed journal article, **or peer-reviewed conference proceedings** — NeurIPS / Interspeech / ICLR / UAI) | `preprint` (bioRxiv / medRxiv / arXiv) | `abstract` (meeting abstract only, e.g. `pouratian2026`) | `news` (company / institutional announcement). Drives the HTML `Evidence tier` filter chips, the study-card meta line, and Table 1's four participant groups (a participant sits in the **strongest** tier reporting it; `load_participants()` derives `tier` per row). The HTML's `news` chip starts **off**, so the interactive timeline opens on the paper's Fig. 1 citable-tiers view (peer/preprint/abstract only). **Keep in sync with `STUDY_TIER` in the sister review repo's `scripts/emit_table1_cohort.py`** (their Table 1 emitter and Fig. 1 citable-tiers filter currently read their own map).
- Link fields (interactive HTML edition only): `doi:` (Paper ↗), `data_doi:` (Dataset ↗ via `https://doi.org/<data_doi>`), `data_url:` (Dataset ↗ direct URL — use **only** when the repository deposit has no registered DOI, e.g. the Angrick et al., 2024 OSF view-only link `https://osf.io/49rt7/`), `url:` (Announcement ↗). Before adding preprint DOIs, note **bioRxiv/medRxiv switched their DOI prefix from `10.1101` to `10.64898`** (e.g. `10.64898/2026.06.30.735633`); older deposits keep `10.1101`.

- **Starred studies (`★`, render-layer only — not a `studies.yaml` field)**: `STAR_IDS` in `render_timeline.py` prefixes `★` on the citation line of studies satisfying **open data + online + vocab > 71.4k + online WER < 12.8% + at least one vocal-paralysis (`△`) participant** (currently `card2024` and `jude2026a`; `STAR_NOTE` prints the criterion key at the figure's bottom-left in both the static and HTML editions). Update `STAR_IDS`/`STAR_NOTE` together when the criterion or qualifying set changes.

### 3. Four-Item `metrics` Block & Card Metric Formatting
Every entry must define all four keys under `metrics:`:
- `vocab_size`: e.g., `"vocab 125k"`, `"open vocab"`, `"vocab 50"`, `"vocab n/r"`
- `sentences`: corpus / trial volume description (stored in YAML/JSON for dataset completeness; not printed on the compact figure card)
- `wer`: headline error rate string (e.g., `"WER 23.9%"`, `"listener WER 20%"`, `"CER 8.9% (WER n/r)"`)
- `speed`: communication rate (e.g., `"62 wpm"`, `"110 cpm"`, `"n/r"`)

**Card metric block (two gray lines under the bold citation)**:
- Line A: `descriptor` + `⬟`/`⬠` glyph + `speed` (whenever `speed != "n/r"`) + `wer` — so absence of a speed on the card unambiguously means the study did not report one.
- Line B: `vocab_size` + `(n=..., participants)`.
- `speed` prints on Line A whenever it is reported; there is no suppression switch (the retired `card_show_speed` flag was removed in the 2026-12-11 two-line-metric rework). Never embed rates in `descriptor` — keep them in `metrics.speed` only. Offline studies so far report no rates (`speed: "n/r"`), so a rate on a card currently implies an online demo.
- Optional `sep_after_output: "; "` (default `", "`) customizes the punctuation immediately following the `⬟`/`⬠` glyph.

### 4. Hard Verification Gates in `render_timeline.py`
`render_timeline()` enforces five hard assertions before writing output files:
1. **Gate 1 (Output glyph & listener consistency)**: Every card's metric block (Line A) contains `⬟` or `⬠` (and the citation line contains neither). Furthermore, **any card whose metric text mentions `"listener"` must have `decoded_output: voice` or `both` (`⬟`)**.
2. **Gate 2 (Task-instruction glyph)**: Every card's Line 1 ends with `◆` or `◇`.
3. **Gate 3 (Green-on-track & marker separation)**: Only `data_availability: open` markers sit on the track line (`y == TRACKS[lane]`); all non-open markers hang `0.52 * level` units toward their label side (`above` or `below`), stepping outward in `0.52` increments whenever two markers on the same level are within `< 0.045` years on the x-axis.
4. **Gate 4 (Equalized 6-legend row)**: The 6 top-left legend boxes are redistributed in pixel space so all 5 inter-legend horizontal gaps agree to within `<= 0.5 px`, and no card on the top `speech` row may intrude left of `LEG_X_END = x0 + 0.56 * (x1 - x0)`.
5. **Gate 5 (Zero bounding-box overlap)**: `check_figure_overlaps(fig)` checks every pairwise text and legend patch bounding box in rendered pixel coordinates and raises `RuntimeError` if any pair overlaps by `> 1 px` in both x and y.

### 5. Layout Solver Quirks to Keep in Mind
- **Axis geometry & left-side lane totals (2026-12-11/14)**: the drawn time axis — year axis, lane tracks and the footer note — starts exactly on the 2021 tick (`axis_x0 = 2021.0`; `x0 = 2020.85` only reserves the strip holding the lane names, and the per-lane `n = ... unique participants` totals sit under those names at the left edge, not at the track's right end). The right edge follows the latest paper: `x1 = max_xm + X1_MARGIN` with `X1_MARGIN = 0.85` (until 2026-12-14 it was `max(vis_end + 1.20, max_xm + X1_MARGIN)` with `X1_MARGIN = 1.80`, which stretched the axis ~1.8 yr past the last paper). The year axis is dark through the last full year before `vis_end` (`axis_dark_end = int(vis_end)`, i.e. 2027) and continues as a light-gray runway to `axis_end = x1 - 0.15`, i.e. 0.70 yr past the last marker, so the colour switch sits on the 2027 tick and the runway is short; runway year labels render light gray to mark undated space. Early in a new year, while the latest paper sits less than 0.70 yr past the year boundary, the axis stops before the dark segment would end (`axis_dark_end` is clamped to `axis_end`). Both editions read these from the same `svg_geom` fields (`axis_x0`, `axis_dark_end`, `axis_end`). The runway is cosmetic — it does not change packing.
- **Above/Below side assignment (`SIDE[i]`) vs. packing order (newest first)**:
  - `SIDE[i]` (whether a card prefers `below` or `above` the track line) is assigned by sorting each lane's studies chronologically by `xm` (`year_fraction`).
  - `layout()` packs cards **newest first** (by `xm`; equal dates keep YAML list order, so list position no longer steers the layout), in two tiers, and each tier tries every row of a side **rightwards before any row leftwards** — a card hangs left of its marker only when no row takes it on the right (2026-12-14; before that cards only ever shifted right, in YAML list order). **Tier 1** takes the nearest row that fits within `0.45` yr of the card's date. If no row does, **tier 2** (up to `MAXSHIFT = 2.05`) takes the row with the smallest `|shift| + PACK_ROW_PENALTY * row_distance` rather than merely the nearest row, so the latest cards stop hanging far from their date when an outer row fits them much closer (2026-12-14). Speech cards never leave their chronological side in the static figure. In `typing` and `handwriting`, tier 1 tries both sides before tier 2, each side rightwards then leftwards — which is why Neuralink P7 (the earlier typing card) sits on the above row at its exact date while Jude et al., 2026a keeps the below row (see the comment above `neuralink2026_p7` in `studies.yaml`). `layout()` hands the cards back in `items` order even though they were packed newest-first, because pass 2 pairs the measured widths with cards by position.
  - The HTML edition's `computeLayout()` mirrors this order (for speech, the opposite side is a true last resort for filtered views whose re-dealt parity saturates one side), and pass 2 rounds every measured half-width to the 5-decimal `hw` shipped to the page, so on the full 37-card view the page places every card exactly where the static figure does. Keep the two packers in lockstep when editing either.
- **When a new card fails to pack (`AssertionError: Could not pack card ...`)**:
  1. Check whether `descriptor` or `wer` text can be tightened (rates always print, so keep them in `metrics.speed`, never in `descriptor` — see §3).
  2. Cards slide left as well as right, so a crowded year no longer stretches the axis: the right edge always sits `X1_MARGIN = 0.85` yr past the latest marker. If the full set stops packing, add a y-row to `ROWS[lane]` (widening the margin only helps cards that must hang right). Reference point (2026-12-14, 18 simulated 2027 speech cards): the same 13 speech rows still packed with 30 of 47 cards left of their date; +4 rows brought that down to 18.
  3. The interactive HTML re-packs filter subsets in JS and **falls back silently to an overlapping card** (`console.warn('pack fallback ...')`) when a view no longer fits, so after changing the packing rule or lowering `X1_MARGIN` verify the page's own `computeLayout()` over filter views (all chip states plus date windows), not only the static render. The margin floor is not monotone to the pixel — a card sitting on the `0.45` boundary can flip tiers under a hair of rounding — so probe candidate values with real renders rather than a rescaled model. Reference point (2026-12-14, bidirectional packing): every one of the 81,934 filter views packs even at a margin of ~0, so `X1_MARGIN` is a cosmetic choice; with today's data 0.85 keeps 4 speech cards left of their date (0.50 -> 7; 1.00 -> the same 4, plus 0.14 yr of empty runway).
