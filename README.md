# Living Timeline of Communication Neuroprostheses (`communication-neuroprostheses-timeline`)

**English** | [简体中文 (`README.zh-CN.md`)](README.zh-CN.md)

A **weekly-updated, openly available living benchmark and timeline** of intracortical and electrocorticographic (ECoG) communication neuroprostheses—spanning **speech**, **typing**, and **handwriting**—for people with paralysis (2021–present).

> **This project is a research outcome of [we-linking](LICENSE).** All materials in this repository are licensed under **CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0 International): use, modification, and redistribution are permitted for **academic research and other non-commercial purposes with attribution** to we-linking; commercial use requires the prior written permission of we-linking (see [License & Attribution](#4-license--attribution)).

![Living Timeline of Communication Neuroprostheses](communication_neuroprostheses_timeline.png)

- **Vector PDF (TrueType Type-42 embedded)**: [`communication_neuroprostheses_timeline.pdf`](communication_neuroprostheses_timeline.pdf)
- **Interactive HTML edition (single file, no dependencies)**: [`communication_neuroprostheses_timeline.html`](communication_neuroprostheses_timeline.html) — **live at <https://physics-lee.github.io/communication-neuroprostheses-timeline/>** (GitHub Pages). Click the in-figure legends or the filter chips to toggle study classes (data availability incl. preprint/reanalysis, evidence tier, brain-to-voice vs. brain-to-text, online vs. offline, electrode type, speech ability, task instruction, lane, cross-subject vs. per-participant model; plus free-text search). `Decoded output` and `Task instruction` expose exactly two options each; studies marked `both` remain visible while either option is on. Three layout modes (**Reflow** by default, **Dim**, **Hide in place**). A left-to-right build-in animation sweeps the study markers, leader lines, and cards onto the timeline on first load and whenever the timeline enters full screen (button or `F`; skipped when the OS requests reduced motion). Cohort counts (`n = … unique participants`) update live, an interactive Table 1 cohort overview (all 21 implanted participants, grouped into the four evidence-tier blocks **Peer-reviewed papers / Preprints / Conference abstracts / News reports**, clickable to filter by participant) and an interactive SVG of the benchmark overview (Panels a–g: 36-study vocabulary funnel, open-sourced dataset size, online WER, online speed, and original-paper pre-LM PER/CER vs. post-LM WER phase diagrams across the 6 brain-to-text papers) sit directly below the timeline, followed by the selected-study spotlight, the study cards, and at the bottom an open-data table in three group blocks — **Open data in Fig. 1** (one row per open-data study: modality, n, etiology, wpm with cpm converted at 5 cpm = 1 wpm, WER, vocabulary, deposit size in GB, dataset link — rows are clickable and linked to the timeline like the cards, dimming when filters hide the study), **BrainGate companion datasets**, and **cross-user generalization references** (the open multi-user typing corpora Brain2Qwerty and emg2qwerty, per the review paper's Table 4) — and clicking any timeline card or benchmark bar opens a standalone study card reporting all 6 legend dimensions, the evidence tier, the model scope, participants, and the four structured metrics (`vocab_size`, `sentences`, `wer`, `speed`) with DOI / dataset links. Study counts are per **publication** (40; Levin et al., 2026 keeps one card per lane in speech and handwriting, so 41 cards render). The timeline opens in **Reflow** with `reanalysis` and `company news` off (25 of 40 publications). Reset restores this view. Enable both chips to see all 40 publications.
- **Structured dataset (YAML primary + auto-synced JSON)**: [`studies.yaml`](studies.yaml) · [`studies.json`](studies.json) — study cards (incl. `data_gb` deposit sizes) + `open_datasets` rows (open-data table) · [`participants.yaml`](participants.yaml) · [`participants.json`](participants.json) — participant cohort (Table 1)
- **Standalone layout & verification engine**: [`render_timeline.py`](render_timeline.py)
- **Weekly literature & preprint patrol**: [`weekly_patrol.py`](weekly_patrol.py)
- **Automated CI/CD**: [`.github/workflows/weekly_update.yml`](.github/workflows/weekly_update.yml)
- **AI Agent & contributor guide**: [`AGENTS.md`](AGENTS.md)

---

## 1. Visual Encoding Specification (6 Dimensions + 4 Structured Metrics)

Every study in [`studies.yaml`](studies.yaml) is encoded across **six orthogonal visual dimensions** plus a **four-item structured `metrics` block** (`vocab_size`, `sentences`, `wer`, `speed`), validated programmatically before rendering:

| Dimension | Field in `studies.yaml` | Visual Encoding | Allowed Values |
|---|---|---|---|
| **1. Data availability** | `data_availability` | Marker color + vertical track position (`open` sits directly on the track line; all other classes hang `0.52` units toward their label side) | `open` (`#00A087` teal) · `on_request` (`#c07f00` amber) · `closed` (`#cc3324` red) · `preprint` (`#7F7F7F` gray) · `reanalysis` (`#7B3294` purple) |
| **2. Decoding mode** | `decoding_mode` | Marker fill | `online` (solid fill = real-time closed-loop participant demo) · `offline` (hollow center with thick colored ring = offline analysis / reanalysis) |
| **3. Electrode type** | `electrode` | Marker shape | `ecog` (`o` circle) · `utah` (`s` square) · `thin_film` (`h` hexagon, flexible polymer intracortical probes, e.g., Neuralink N1, StairMed ultra-flexible) · `microwire` (`v` down-triangle, e.g., Paradromics Connexus) |
| **4. Speech ability** | `participants` suffix | Triangle suffix after each participant ID | `▲` = participants who can speak naturally · `△` = participants who have vocal paralysis (dysarthria / anarthria / locked-in syndrome) |
| **5. Task instruction** | `task_instruction` | Lozenge suffix on line 1 (citation line) | `inner` (`◆` inner speech) · `intended` (`◇` overt / mouthing / intended movement) · `both` (`◆/◇` decoded under both instructions) |
| **6. Decoded output** | `decoded_output` | Pentagon suffix on line 2 (after descriptor) | `voice` (`⬟` direct neural-to-voice synthesis) · `text` (`⬠` brain-to-text, including optional TTS read-aloud of decoded text) · `both` (`⬟/⬠` both demonstrated) |

### Evidence Tier (`evidence_tier`, 2026-11-30)
Besides the six visual dimensions, every study carries a validated (non-visual) classification field `evidence_tier` stating how its venue is citable — synced from the sister review repo's Table 1 grouping ruling:

| Tier | Allowed Value | Meaning |
|---|---|---|
| **Peer-reviewed papers** | `peer` | Peer-reviewed journal article, **or peer-reviewed conference proceedings** (NeurIPS, Interspeech, ICLR, UAI) |
| **Preprints** | `preprint` | bioRxiv / medRxiv / arXiv posting |
| **Conference abstracts** | `abstract` | Meeting abstract only (e.g., Pouratian et al., 2026, *Muscle Nerve* S101) |
| **News reports** | `news` | Company / institutional announcement (no paper yet; `url:` instead of `doi:`) |

In the interactive HTML this drives the `Evidence tier` filter chips and each study card's meta line, and Table 1 groups the 21 participants by the **strongest tier reporting each participant** (peer > preprint > abstract > news). To match the sister review repo's Figure 1, enable `reanalysis` and leave `company news` off (38 cards, 18 plotted participants).

### Starred Studies (`★`)
A `★` prefixes the citation of every study satisfying **all four** starred-criterion terms: **online (closed-loop) decoding**, **vocabulary > 71.4k** word forms, **decoding speed > 10 wpm**, and **WER < 12.8%** (2026-12-18 ruling; the 2026-12-16 round briefly used a 10% WER bar, and before that the criterion also required open data and a vocal-paralysis participant). Currently six studies qualify: **Fan et al., 2023** (T5), **Card et al., 2024** (T15), **Jude et al., 2026a** (T17/T18), **Card et al., 2026** (T15), **Pouratian et al., 2026** (V1/V2/V3), and **Fogg et al., 2026** (T12–T22; its card now carries a 48–64 wpm speed, aggregated per participant from the closed-loop sessions of the preprint's Table S1). The figures of merit are per participant in the sources, so the qualifying set is applied as-is (e.g., Jude et al., 2026a qualifies via T18, WER 3.4% — T17's 12.5% also passes). The criterion is shown as its own framed *above eye-typing benchmark* box on a second legend row in both editions (`★ Online, Vocab > 71.4k, Speed > 10 wpm, WER < 12.8%`; it replaced the bottom-left footer note on 2026-12-17); the set lives in `STAR_IDS` in [`render_timeline.py`](render_timeline.py) (a render-layer annotation, not a `studies.yaml` field).

### Cross-Subject Model Scope (`cross_subject`, 2026-12-16)
The optional flag `cross_subject: true` means one decoder covers at least two participants on the card. The HTML filter separates these models into two groups.

- **Few-shot continuous decoding** (`few_shot_cross_subject: true`) requires evidence of continuous decoding after limited calibration with a new user. Only these cards have an underlined cohort and respond to the seventh legend toggle. They are Levin et al. (2026) for speech and handwriting and Fogg et al. (2026) for speech.
- **Other cross-subject models** include Boccato et al. (2026a), whose unseen participants decoded isolated words, and Boccato et al. (2026b), which reported joint training without a few-shot new-user evaluation.

Both flags default to false. The few-shot flag requires `cross_subject: true`. Per-participant models include BIT, Yoon et al.'s ensembles and ALIGN.

### Four-Item `metrics` Schema
Each study records four standardized quantitative metrics under `metrics:`:
1. **`vocab_size`** (Vocabulary size): e.g., `"vocab 125k"`, `"open vocab"`, `"vocab 1,024"`, `"vocab 50"`, `"vocab n/r"`.
2. **`sentences`** (Sentence / trial count & data volume): training and evaluation corpus volume (e.g., `"10,880 sentences (24 sessions: 9,680 labeled train/val + 1,200 competition test)"`).
3. **`wer`** (Error rate): headline word, character, phoneme, or naive-listener error rate (e.g., `"WER 23.9%"`, `"listener WER 20%"`, `"CER 8.9% (WER n/r)"`).
4. **`speed`** (Communication speed): communication rate in words or characters per minute (e.g., `"62 wpm"`, `"110 cpm"`, `"n/r"`).

### Date Convention (`date` Field)
`date` follows a single uniform rule aligned with `evidence_tier` (a formal publication date always overrides any earlier preprint):

1. **Peer-Reviewed Papers (`peer` — Journals & Conferences)**: For journals, use the official **Issue Date** (or the sole **Article Publication Date** for online-only journals such as *Nat. Commun.* or *Adv. Sci.*). For peer-reviewed conferences, use the **proceedings publication date** (or the **main conference start date** when proceedings are not yet issued).
2. **Preprints (`preprint`) & Meeting Abstracts (`abstract`)**: Use the preprint posting date (bioRxiv / medRxiv / arXiv) or the published abstract date.
3. **Company / Institutional Announcements (`news`)**: Use the official announcement release date (with the card header formatted directly as `Name, yyyy.mm.dd`).

---

## 2. Quick Start (Re-render Locally)

```bash
pip install -r requirements.txt
python render_timeline.py --yaml studies.yaml --out communication_neuroprostheses_timeline --check-overlaps
```

`render_timeline.py` performs:
1. **Schema & invariant gate checks**: verifies all 6 visual-encoding dimensions, the `evidence_tier` enum, the `cross_subject` rule, all 4 `metrics` keys (`vocab_size`, `sentences`, `wer`, `speed`), green-on-track placement, and same-tier marker separation (`>= 0.045 yr`), and exports [`studies.json`](studies.json) automatically.
2. **Automatic cohort accounting**: deduplicates participant IDs per modality lane and across the full figure (resolving re-implant aliases such as `B1r -> B1`).
3. **Two-pass layout solver**: estimates text widths in pass 1, measures exact pixel bounding boxes from the renderer in pass 2, packs cards with staggered vertical stems and horizontal rails (newest cards first; a card hangs right of its marker when a row has room there, otherwise left, so the time axis ends shortly after the latest paper), and equalizes inter-legend gaps to `<= 0.5 px`.
4. **Zero-overlap gate**: checks every pairwise text and legend bounding box and fails closed if any pair overlaps by `> 1 px`.

---

## 3. Weekly Update Workflow

### Automated Weekly Patrol (`weekly_patrol.py`)
Every Monday (`0 9 * * 1`), the patrol script runs two automated checks:
1. **Preprint-to-journal graduation check**: queries the Crossref API (`is-preprint-of` relations) for every `preprint` card in `studies.yaml` to detect when a bioRxiv/medRxiv preprint is formally published in a peer-reviewed journal.
2. **New literature discovery**: queries Europe PMC (covering PubMed, bioRxiv, and medRxiv) and the arXiv API over the past 7 days for new intracortical/ECoG speech, typing, and handwriting neuroprosthesis demonstrations, and generates ready-to-paste `studies.yaml` templates.

```bash
python weekly_patrol.py --days 7 --output weekly_candidates.md
```

### Adding a New Study (Community Pull Requests Welcome)
Append an entry to [`studies.yaml`](studies.yaml) and run `python render_timeline.py`:

```yaml
  - id: author2026
    citation: "Author et al., 2026"
    date: "2026-11-06"
    lane: speech                  # speech | typing | handwriting
    electrode: utah               # utah | ecog | thin_film | microwire
    data_availability: open       # open | on_request | closed | preprint | reanalysis
    decoding_mode: online         # online | offline
    task_instruction: intended    # inner | intended | both
    decoded_output: text          # voice | text | both
    descriptor: "large-vocab decoding"
    metrics:
      vocab_size: "vocab 125k"
      sentences: "10,000 sentences (20 sessions)"
      wer: "WER 5.0%"
      speed: "62 wpm"
    participants: ["T15△"]
    doi: "10.1038/..."
```

---

## 4. License & Attribution

This project is a research outcome of **we-linking**. All materials in this repository are licensed under the **Creative Commons Attribution-NonCommercial 4.0 International ([CC BY-NC 4.0](LICENSE))** license:

- ✅ **Permitted (BY)**: use, modification, and redistribution for **academic research and any other non-commercial purpose**, with attribution to we-linking.
- ❌ **Prohibited (NC)**: any **commercial use** — including sale, licensing for a fee, or incorporation into a commercial product or service — without the prior written permission of we-linking.

The dataset aggregates bibliographic metadata and metrics from third-party publications and public data deposits; such third-party content remains subject to its own licenses and terms.
