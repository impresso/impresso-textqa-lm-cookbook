# TextQALM code review

12 December 2026 · Review baseline `0e08c31` · Cookbook `ee5011d` · Run `textqalm-bpb-croissantllm_v0-1-0`

**Checkpoint for the annotation pause.** Sections 1, 2 and 4.1 are complete. All 64 tests passed locally, including the cached Croissant tokenizer test. Calibration thresholds and penalties are unchanged. No collection-wide reprocessing has been performed as part of this review.

| Revision | What it establishes |
|---|---|
| `0e08c31` | Original code reviewed. Use this for the pre-fix side of a controlled comparison. |
| `c713507` | Collection safeguards, corrected scoring, report parity and regression tests. |
| `40cca29` | Refactored implementation with shared assessment, immutable settings and 64 passing tests. Use this for the corrected side. |

**When resuming**, follow the [evaluation and annotation guide](evaluation/README.md). Section 4.2 can measure changes without human judgments. Sections 3 and 4.3 need audio review, usability ratings and corrected transcripts. The proposed sample and blank template contain no completed annotations.

**Keep `v0-1-0` as the baseline.** Its archives predate the run manifest. The guarded pipeline refuses to extend that run. Set `RUN_VERSION_TEXTQALM` to a fresh version for new processing, as described in the [README](README.md#running-the-pipeline).

The distinction between **document score**, **diagnostic flag** and **coverage** matters. In the baseline, a tiny final window could trigger a noise warning without changing the quality score. The repetition penalty can change the quality band of an entire broadcast. An empty archive can remove a source-year from downstream analysis altogether.

## What the evidence supports

The original 16 tests passed at the review baseline. The review included offline CPU inference with cached CroissantLLMBase weights, Make dry runs, local failure simulations and inspection of 11 nonempty RTS/j_midi annual archives.

- The archives contained 1,334 unique IDs, with 1,332 scored and two skipped as too short. All scored records had finite metrics. Reapplying the current calibration to the saved inputs reproduced all 1,332 scores.
- This checks internal consistency. The original audio and transcripts were not independently evaluated for accuracy. The sample covers one RTS source and gives no estimate of prevalence across INA or all RTS sources.

## 1. Collection safeguards — completed

| Original risk | Implemented behavior |
|---|---|
| Switching providers reused the previous source list. | [INA](configs/config-textqalm_ina_croissantllm_v0-1-0.mk) and [RTS](configs/config-textqalm_rts_croissantllm_v0-1-0.mk) now default to separate inventories. Explicit `NEWSPAPERS_TO_PROCESS_FILE` overrides still take precedence. |
| Missing inputs could silently omit a year or publish an empty archive. | [Make](mk/processing_textqalm.mk) checks requested year stamps. The [canonical CLI](lib/cli_textqalm.py#L169) rejects empty prefixes and zero extracted items, stages output and checks the record count before upload. Years with every item explicitly skipped remain valid. Heuristics-only output stays local. |
| Different configurations or corrected issue languages could silently reuse old results. | [Run provenance](lib/textqalm_run.py#L32) records the resolved model and tokenizer revision, scoring settings, normalization, calibration, source hashes and Make Git version in `_run.json`. [Reuse checks](lib/textqalm_run.py#L152) compare configuration and annual input fingerprints, including the issue ETag and synced audio timestamp. A mismatch requires a new run version. S3 writes use conditional creation. |
| An existing sync marker prevented output refresh. | [Cleanup](mk/sync_textqalm.mk#L26) now runs through `clean-sync-output`. The `resync-output` target clears the selected local output directory and recreates stamps from S3. |
| Sections without usable tokens disappeared from coverage counts. | [Extraction](src/impresso_textqa_lm/canonical.py#L66) retains observed IDs across records. The CLI emits `empty_text` only if the merged transcript is empty. Logs count extracted and scored items and skips by reason. IDs appearing only in issue metadata remain excluded. |

### Verification

The [offline regression tests](tests/test_collection.py) cover provider switching, list overrides, missing years and prefixes, failed writes, all-skipped years, publication restrictions, incompatible settings, changed inputs, legacy archives and resynchronization. The issue ETag change was simulated locally.

A live sandbox run scored the 2,602-word RTS/j_midi item `j_midi-1940-08-27-a-i0001` with CroissantLLMBase on CPU. It created a manifest, annual archive and compressed log under the following prefix.

```text
s3://113-canonical-processed-sandbox/textqalm/textqalm-bpb-croissantllm_test-q05XZ0nO/
```

The downloaded archive and log matched the local files byte for byte. A repeat run reused the archive. Changing the medium to `none` was rejected before scoring. A separate `resync-output` check recreated the annual stamp in a temporary build directory. No existing S3 objects were overwritten. This single-year check verifies publication and reuse. It does not establish transcription accuracy or collection-wide performance.

## 2. Scoring boundary and diagnostics — completed

### Prefix and transcript separation

The baseline tokenized prefix and transcript together. It charged the full loss of the first token extending into the transcript, while dividing by transcript bytes alone. CroissantLLM produced these first scored tokens with the French radio prefix.

| Opening | First scored token |
|---|---|
| `Bonjour à tous.` | `\nBonjour` |
| `Le Conseil fédéral` | ` :\nLe` |
| `Il est midi` | `Il` |

The first two tokens include prefix characters. The [updated scorer](src/impresso_textqa_lm/scorer.py) encodes the target independently, keeps leading special tokens once, excludes trailing special tokens and checks target offsets. Each target loss contributes once to document BPB. A tokenizer gap containing non-whitespace text fails the run.

With cached CroissantLLMBase on CPU, two short synthetic French examples beginning with `Bonjour` and `Le` changed from 0.8044 to 0.8442 BPB and from 0.9838 to 1.0064 BPB. Repeating the following sentence 40 times reduced the absolute differences to 0.0015 and 0.0011 BPB. These are boundary checks. Section 4.2 will measure effects on real transcripts.

### Localized noise at transcript ends

Baseline window BPB used only newly scored tokens. With the default 512-token context and stride 256, a controlled 513-token input yielded 492 scored tokens at 0.0361 BPB and a final question mark alone at **21.9135 BPB**. Document BPB was 0.0465. The repetitive synthetic text isolates the boundary effect.

The [calibration](src/impresso_textqa_lm/calibration.py) adds `localized_noise` above 1.50 BPB without reducing `qa_score`. The flag deserves caution in existing reports.

I checked whether the pattern also appeared in stored results. The archives lack exact prefix lengths. Tested openings across all 11 years placed the first target token at index 19 or 20. For each assumption, I restricted the comparison to multi-window items and estimated the final chunk length from `(num_tokens + prefix_tokens) % 256`, treating zero as a full chunk.

| Assumed prefix tokens | Flagged with 1–8 final tokens | Flagged among other multi-window items |
|---:|---:|---:|
| 19 | 13/39 (33.3%) | 42/906 (4.6%) |
| 20 | 11/36 (30.6%) | 44/909 (4.8%) |

Both estimates concern the same 945 items. This exploratory association warrants rescoring with exact spans. It cannot identify individual false positives.

**Implemented diagnostic policy.** Group 256 scored tokens at a time, independently of inference stride. Anchor a full group at the end and expand boundaries when a character spans multiple tokens. Overlap affects only diagnostics. For 64–255 tokens use the whole transcript. Below 64 tokens report `bpb_max_window: null` and suppress the noise flag. The 64-token minimum follows the existing segment report convention and remains an empirical choice. HTML reports show span lengths.

### Invalid evidence and report parity

- The baseline returned QA **0.996** for a prefixed `Bonjour` with no scored windows. Fewer than two target tokens now produce `insufficient_evidence` and a null canonical score.
- NaN BPB previously produced QA **1.0**. Non-finite losses and calibration inputs now fail explicitly. A numeric zero remains valid.
- Equal window size and stride scored only 19 of 21 tokens at 8/8, compared with all 21 at 8/4. The scorer now requires `window_size >= 2` and `0 < stride < window_size`.
- The [item report](lib/cli_textqalm_report.py) uses the same [assessment logic](src/impresso_textqa_lm/assessment.py) as the collection CLI with issue language and the configured word minimum. Skipped items show their reason. A read-only S3 check of the same RTS/j_midi item as Section 1 yielded QA 0.589 and BPB 1.1703, compared with QA 0.590 in the earlier sandbox run. Only a temporary local report was created.

## 3. Interpret quality scores conservatively

**BPB measures linguistic predictability.** Fluent substitutions can escape detection. Correct historical names, code-switching and unusual vocabulary can increase surprisal. The [logistic mapping](src/impresso_textqa_lm/calibration.py#L13) gives a useful ranking index, but the repository contains no held-out evaluation establishing a relationship to transcription accuracy. A score of 0.80 should not be read as 80% accuracy or assumed interchangeable with OCRQA.

**The repetition penalty deserves direct inspection.** All 17 loop-flagged items in the sample landed in the low band. In RTS/j_midi item `j_midi-1993-03-31-b-i0001`, BPB 0.8942 maps to roughly 0.832 before the penalty. The stored score was **0.416**. The item contained 725 words and had a distinct-trigram ratio of 0.9751. The stored fields cannot establish how much of the broadcast was affected or whether the repetition was genuine speech.

Inspect flagged passages against audio before changing the penalty. Record repeated-word coverage and longest span. Test punctuated loops such as `Merci beaucoup. Merci beaucoup. Merci beaucoup.` and share spans between [detection](src/impresso_textqa_lm/heuristics.py#L75) and [highlighting](src/impresso_textqa_lm/visualize.py#L27). The current heatmap marks a single-word stutter that the detector explicitly excludes.

## 4. Verify the next version

1. **Scorer regression tests — completed.** [Deterministic model tests](tests/test_scorer.py) cover exact target losses, batch sizes, prefix separation, Unicode offsets, finite losses and tail handling. The offline Croissant test skips when the tokenizer is absent from the project cache. [Calibration](tests/test_calibration.py) and [collection tests](tests/test_collection.py) cover invalid evidence and report parity.
2. **Compare paired results under a new run ID.** Keep calibration fixed initially. Sample both providers, several decades, short and long transcripts, boundary cases and flagged items. Track ID coverage, skip reasons, BPB and score differences, band changes, noise flags and source-year means. Review the largest changes in context.
3. **Evaluate calibration separately.** Use manually corrected transcripts and human usability ratings. Compare ranking against WER/CER and assess band reliability by provider, genre and duration. Establish separate evidence before applying French radio thresholds to other models, languages or media.

### Refactor verification

The collection CLI, item report and standalone CLI share a structured [assessment result](src/impresso_textqa_lm/assessment.py).
The canonical CLI emits explicit skips and filters by issue language. The report displays those skip reasons. The standalone CLI drops excluded items, uses the document language for context and retains its optional French spacing correction. [Assessment tests](tests/test_assessment.py) cover these differences and model loading before opening standalone output.

The [scorer](src/impresso_textqa_lm/scorer.py) separates target encoding, inference window planning, batched loss computation and summary statistics. Window coverage and aggregation can be checked without loading weights.
Model revision resolution returns a
frozen configuration, and the manifest now hashes `assessment.py`. This requires a
new run version for publication.

Compared with commit `c713507`, the refactored code produced identical JSON records
apart from timestamps and byte-identical HTML in both reporting paths. The check
used cached CroissantLLMBase weights on CPU, two RTS/j_midi transcripts from 1940
and 1993, and three synthetic inputs covering language mismatch, short text and empty
text. This verifies the refactor on a small sample. Section 4.2 still calls for
a broader comparison against the original scoring baseline.

### Local verification commands

Run from the repository root with the existing virtual environment and initialized cookbook. The Make dry runs show the scheduled commands. Only the tests and live checks above exercise the compatibility decisions.

```bash
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_collection.py
.venv/bin/python -B -m pytest -q -p no:cacheprovider
cfg=configs/config-textqalm_rts_croissantllm_v0-1-0.mk
make -n resync-output CFG="$cfg" NEWSPAPER=RTS/j_midi
make -n textqalm-target CFG="$cfg" NEWSPAPER=RTS/j_midi \
  NEWSPAPER_YEARS=1984 TEXTQALM_MEDIUM_OPTION=none
```
