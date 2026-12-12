# impresso-textqa-lm

Reference-free quality assessment (QA) for **ASR** and **VLM** text outputs using **1-pass causal LM perplexity (bits-per-byte)**, structural anti-hallucination heuristics, and interactive HTML heatmaps—tailored for **French historical radio (1940–2010)**.

## Evaluation status

The [review and implementation record](chatgpt-review.md) covers collection safeguards,
scoring fixes and regression checks. The score ranks linguistic predictability.
Its relationship to transcription accuracy and human usability still needs validation.

The [evaluation guide](evaluation/README.md) explains how to resume the paired
comparison and how to record audio-based judgments in the
[blank annotation sheet](evaluation/annotation-template.tsv). Annotations can be
collected incrementally. The paired comparison can run independently.

## Why Perplexity (BPB) Instead of Lexicon Coverage?

Unlike OCR, ASR and VLM outputs almost always consist of valid dictionary words, so unigram Bloom-filter coverage stays near `1.0` even when text is phonetically drifted, syntactically broken, or hallucinated (e.g., foreign-language audio or singing forced through French ASR).

This pipeline combines three layers:
1. **Tier 1 — Fast CPU Heuristics** ([heuristics.py](src/impresso_textqa_lm/heuristics.py)):
   - Unicode `NFKC` normalization, typographic apostrophe unification (`’` → `'`), and French detokenization cleanup (`d 'Avignon` / `d' accorder` → `d'Avignon`, ` ,` → `,`).
   - `compression_ratio` (zlib), `distinct_2` / `distinct_3`, and **contiguous repetition-loop detection** (any 2–8 word phrase with ≥ 2 distinct words occurring ≥ 3 times in a row; single-word stutters are ignored).
   - `hallucination_flag` for common French Whisper/ASR silence boilerplate.
2. **Tier 2 — Batched 1-Pass Causal LM Scorer** ([scorer.py](src/impresso_textqa_lm/scorer.py)):
   - Uses a **base** French-capable causal LM (default: `croissantllm/CroissantLLMBase`; alternatives: `utter-project/EuroLLM-1.7B`).
   - Encodes the normalized transcript independently of the optional metadata prefix. Each transcript token contributes one loss, including the opening token. Document BPB divides the sum in bits by the transcript’s UTF-8 byte count. Inference requires `window_size >= 2` and `0 < stride < window_size`.
   - Scores sliding windows in mini-batches (`--batch-size 8`) and emits **bits-per-byte (`bpb`)**, `ppl`, `nll_mean`, `nll_p90`, `nll_std`, and `bpb_max_window`.
   - Computes `bpb_max_window` from groups of 256 scored tokens, independent of inference stride. A final overlapping group covers the end. Boundaries expand as needed to keep whole Unicode characters. With 64–255 tokens the entire transcript forms one group. Below 64 tokens the maximum is `null` and `localized_noise` is unavailable. Overlap never adds extra document loss.
3. **Calibration & Visualization** ([calibration.py](src/impresso_textqa_lm/calibration.py), [visualize.py](src/impresso_textqa_lm/visualize.py)):
   - Maps `bpb` + Tier 1 guards to a human-interpretable **`qa_score` in `[0.0, 1.0]`**, **`qa_band`** (`high` ≥ 0.80, `medium` ≥ 0.50, `low` < 0.50), and **`qa_flags`** (`repetition_loop`, `asr_boilerplate`, `localized_noise`).
   - Optional `--html <path>` generates a standalone HTML report with a **Broadcast Timeline SVG** and a **3-token smoothed NLL heatmap** (with purple underlines for repetition loops/boilerplate).

## Role in the Impresso Pipeline

This repository is an Impresso make-cookbook pipeline (`cookbook/` is the
[impresso-make-cookbook](https://github.com/impresso/impresso-make-cookbook) submodule).
It scores **canonical radio content items** (`audios/SOURCE-YEAR/*-audios.jsonl.bz2`)
and writes one JSONL file per source-year, keyed by content-item `id`:

```
s3://114-canonical-processed-staging/textqalm/textqalm-bpb-croissantllm_RUN_VERSION/PROVIDER/SOURCE/SOURCE-YEAR.jsonl.bz2
```

These scores are merged **only** in
[impresso-consolidated-canonical-cookbook](https://github.com/impresso/impresso-consolidated-canonical-cookbook)
as an optional second enrichment beside langident/OCRQA. Whether the schema reuses
`consolidated_ocrqa` for audio or gets a separate field is not decided yet.

Audio text extraction mirrors langident's `_extract_text_from_audio_record`, so both
pipelines score the same text per `id`. Canonical pages are not supported yet.

## Setup

```bash
git clone --recursive https://github.com/impresso/impresso-textqa-lm-cookbook.git
cd impresso-textqa-lm-cookbook
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # cookbook/lib + this package (editable, with dev deps)
cp dotenv.sample .env               # S3 credentials: SE_ACCESS_KEY, SE_SECRET_KEY, SE_HOST_URL
make setup
make test
```

## Running the Pipeline

**Choose a fresh run version for the first guarded run.** The original
`v0-1-0` configuration files still identify the legacy run. Its existing
archives lack the new provenance and cannot be extended in place. The examples
below use `v0-1-1` as an example version. Use the same version to resume an
unchanged run. For sandbox testing, add
`S3_BUCKET_TEXTQALM=113-canonical-processed-sandbox` and a unique test version.

```bash
# One radio source, all years (sync canonical audios, score, upload)
make newspaper RUN_VERSION_TEXTQALM=v0-1-1 CFG=configs/config-textqalm_rts_croissantllm_v0-1-0.mk PROVIDER=RTS NEWSPAPER=ana_media

# All RTS sources
make collection RUN_VERSION_TEXTQALM=v0-1-1 CFG=configs/config-textqalm_rts_croissantllm_v0-1-0.mk
```

Main variables (see `mk/processing_textqalm.mk`): `TEXTQALM_MODEL_OPTION`,
`TEXTQALM_MEDIUM_OPTION` (`radio|print|handwritten|none`, controls the unscored LM
prefix), `TEXTQALM_LM_LG_OPTION` (items whose issue `lg` differs are skipped),
`TEXTQALM_BATCH_SIZE_OPTION`, `TEXTQALM_EXTRA_OPTION` (e.g. `--device cuda`).
Each process loads its own LM, so keep `COLLECTION_JOBS`/`NEWSPAPER_JOBS` low on one GPU.

### Publication and reuse

- RTS and INA use separate `build.d/newspapers-rts.txt` and
  `build.d/newspapers-ina.txt` inventories. An explicit
  `NEWSPAPERS_TO_PROCESS_FILE` still takes precedence.
- The first successful year establishes `_run.json` at the run root. It records
  the resolved Hub commit shared by the model and tokenizer, effective device
  and precision, scoring settings, normalization, calibration, source hashes
  and the Make Git version. Pin a specific commit with
  `TEXTQALM_EXTRA_OPTION="--revision <commit>"` if needed.
- Every annual job checks the remote configuration and the archive metadata
  before reuse, even if a local stamp exists. The input fingerprint includes
  the canonical paths, synchronized audio timestamp and issue-file ETag.
  Run `newspaper` to refresh input stamps before processing. The lower-level
  `textqalm-target` uses the stamps already on disk.
- Publication uses conditional S3 creates. An incompatible configuration,
  changed input or legacy archive stops the job. Use a new run version for
  changed data or settings. `resync-output` clears the selected local output
  directory and recreates stamps from S3. It does not replace remote objects.
- Missing requested years, empty prefixes and zero extracted items fail before
  publication. A year with only explicit skips is valid. The job stages and
  checks the compressed archive before upload. Heuristics-only runs are local.
  Logs count extracted and scored items and group skips by reason.

Each output line has `id`, `ts`, `model_id`, `textqa_run_id`, `lm_lg`, `medium`,
`qa_score`, `qa_band`, `qa_flags`, `bpb`, `bpb_max_window`, `ppl`, `nll_mean`,
`nll_p90`, `num_tokens`, plus Tier 1 heuristics. Items that were not scored have
`qa_score: null` and a `skip_reason` (`empty_text`, `too_short`, `issue_lg=..`, or `insufficient_evidence` for fewer than two
transcript tokens). Non-finite losses stop processing before publication.
An observed content-item ID gets `empty_text` only if all of its merged audio
sections lack usable text. Issue-only IDs are excluded.

The run manifest includes the source hash of `assessment.py`. Use a fresh
`RUN_VERSION_TEXTQALM` after this refactor, even when scores match an earlier run.

## Item Reports

HTML ASR quality report for one or more content items: a window timeline and a token
heatmap of the full transcript, each card linked to the item in the Impresso web app.
The report and collection CLI share [item assessment](src/impresso_textqa_lm/assessment.py).
The report shows a skip reason for excluded items.
Use the same Make settings and model revision as the run being investigated.
The maximum BPB label and timeline tooltips show diagnostic span lengths.

```bash
make item-report CFG=configs/config-textqalm_rts_croissantllm_v0-1-0.mk \
  CI_IDS="ana_media-1996-12-16-a-i0001"
# -> build.d/reports/ana_media-1996-12-16-a-i0001.html
```

## Development: Local Plain-Text Transcripts

The `impresso-textqa-lm` CLI scores local `*_unsegmented.txt` files or JSONL, with an
optional HTML heatmap. Set `RADIO_DATA` in `config.local.mk`, then:

```bash
make dev-sample-heuristics
make dev-sample-lm
impresso-textqa-lm --input "$RADIO_DATA" --medium radio --batch-size 8 --resume \
  --output outputs/radio_qa.jsonl
python3 scripts/segment_report.py --input "$RADIO_DATA" --per-decade 2 --top-k 6 \
  --output outputs/segment_report.md
```

## Development CLI Output Schema (JSONL)

```json
{
  "ci_id": "CAPVD-1975-11-08-a-i0001",
  "lg": "fr",
  "collection": "CAPVD",
  "year": 1975,
  "decade": 1970,
  "qa_score": 0.915,
  "qa_band": "high",
  "qa_flags": [],
  "bpb": 0.7206,
  "ppl": 13.658,
  "bpb_max_window": 0.9332,
  "nll_mean": 2.6143,
  "nll_p90": 6.2359,
  "compression_ratio": 2.9173,
  "distinct_3": 0.8923,
  "hallucination_flag": false,
  "repeat_loop_flag": false,
  "num_words": 4151,
  "num_tokens": 5170,
  "model_id": "croissantllm/CroissantLLMBase"
}
```
