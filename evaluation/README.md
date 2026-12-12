# TextQALM evaluation and annotation

**Checkpoint, 12 December 2026.** The implementation is ready for evaluation. No annotation sample has been selected, no human labels have been collected here, and no new calibration has been fitted. The following is a proposed protocol. The [code review](../chatgpt-review.md) records the evidence and remaining questions.

## Two questions to keep separate

| Question | Evidence needed | Status |
|---|---|---|
| How much did the scoring fixes change the results? | Identical input items scored before and after the fixes | Section 4.2 can proceed without labels |
| Do higher scores predict more accurate or usable transcripts? Are the penalties justified? | Audio, independently reviewed transcripts and usability ratings | Sections 3 and 4.3 await annotations |

A QA score of 0.80 is a ranking value. It does not establish 80% transcription accuracy.

## Start or resume annotation

A small pilot is enough to try the instructions. Start with a few short items from each provider. A usability judgment with a time-stamped note is useful even if there is no time for a full correction.

From the repository root, create a private working copy under the Git-ignored `outputs/` directory. Repeating these commands keeps existing work.

```bash
mkdir -p outputs/annotations
cp -n evaluation/annotation-template.tsv outputs/annotations/ratings.tsv
bbedit outputs/annotations/ratings.tsv
```

Keep the working directory backed up separately. Git contains only the blank [TSV template](annotation-template.tsv). Keep the audio, source text and corrected text in an appropriate private location.

1. **Identify the material.** Record provider, source, canonical content-item ID and a stable input snapshot identifier. Keep a mapping from that identifier to the source audio and exact ASR text used. Preserve the original ASR text.
2. **Review without model hints.** Listen while reading the plain transcript. Hide QA scores, bands, flags and heatmaps until the initial rating is saved. Record whether a reader could follow the main claims and recover names, dates and numbers.
3. **Mark the evidence.** Note the time and a short description of important errors. Listen for omitted or invented speech, substitutions that sound fluent, and repetitions. If the speaker actually repeated a phrase, preserve it in the reference.
4. **Correct when feasible.** Save a separate UTF-8 reference for the exact interval reviewed. Preserve spoken wording, hesitations and false starts. Mark uncertain passages in the notes. Leave unresolved material out of error-rate calculations until it has been adjudicated.
5. **Pause anywhere.** Save unfinished rows as `in_progress`. Resume those first. Keep independent reviewers on separate rows. For a small shared subset, compare their initial ratings before resolving disagreements.

### Recording conventions

Use one row per reviewer and audio interval. Leave unknown values blank. Keep tabs and line breaks out of cells. Use relative file paths from the working directory.

| Fields | Convention |
|---|---|
| `provider`, `source`, `ci_id` | For example, `RTS`, `j_midi`, `j_midi-1940-08-27-a-i0001`. Preserve the full ID. |
| `input_snapshot`, `annotator` | Stable input version or local manifest key, and reviewer code. Use the same snapshot across scoring versions. |
| `scope`, `start_s`, `end_s` | Use `item` for the entire broadcast item or `excerpt` with start and end seconds from the beginning of that item. End is exclusive. |
| `status` | `in_progress`, `rated`, `corrected` or `unassessable`. Explain unusable audio or unresolved alignment in `notes`. |
| `usability` | Use the scale below. Leave blank for unassessable material. |
| `repetition` | `none`, `spoken`, `asr`, `mixed` or `uncertain`. For repeated passages record time ranges and the phrase in `notes`. |
| `asr_path`, `reference_path` | Original ASR and human reference for the same interval. A rating alone needs no reference file. |
| `notes` | Timestamps, error examples, language switches, uncertain speech, missing audio or other context. |

### Proposed usability scale

| Value | How much can a reader rely on the transcript? |
|---|---|
| 3 | Main claims and key details are recoverable. Minor corrections suffice. |
| 2 | The main claims are clear. Several details require checking against the audio. |
| 1 | The topic is identifiable. Key claims are missing or misleading. |
| 0 | The transcript conveys little of the audible speech or substantially invents it. |

Use `unassessable` when the recording itself prevents a judgment. Reserve zero for an observable transcript failure. These ratings are independent of the model's three quality bands.

## Sampling and analysis after the pause

### Section 4.2 — paired scoring

- Aim for 200–500 items across INA and RTS, multiple source-years, decades and transcript lengths. This is a proposed comparison size, not a manual annotation quota. Save the sample IDs, selection method, seed and input fingerprints.
- Keep a representative sample separate from deliberately selected edge cases such as short tails, flagged repetitions, unusual names and score-band changes. Report the groups separately. The two RTS examples in the review have already been inspected and are useful for debugging.
- Compare the original scorer at `0e08c31` with the refactored scorer at `40cca29` on identical text and metadata. Hold model and tokenizer revision, normalization, inference settings and calibration constant. The stored `v0-1-0` archives lack full provenance. Label comparisons to those archives separately if the historical inputs or model cannot be verified.
- Keep baseline outputs local and read existing archives only. The old code predates the publication safeguards. For new S3 output use a fresh run version in a sandbox bucket. The cookbook processes whole source-years, so use local scoring for a selected subset and keep partial samples outside annual publication paths.
- Join by provider, source and content-item ID. Count missing, skipped and scored records on each side before comparing common scored IDs. Preserve numeric zeroes and exclude null scores from means. Report paired BPB and QA changes, band transitions, flags gained or lost, diagnostic availability and source-year means on matched items. Inspect the largest differences.

### Sections 3 and 4.3 — human evaluation

- Compare full-item usability with full-item QA. Use excerpts to inspect local errors and repetition. Do not assign an excerpt judgment to the entire broadcast.
- For corrected intervals, freeze and document a common text normalization and tokenization policy. Compute word and character error rates as edit distance divided by reference length in the corresponding units. Report excluded or empty references and the amount of audio reviewed.
- Check score ordering against usability and error rates. Report counts and rating distributions by band, provider, genre and duration where coverage permits. Inspect false alarms and fluent errors. Separate genuine speech repetitions from ASR loops and measure affected word coverage and longest repeated span.
- If tuning becomes justified, reserve whole broadcasts for held-out evaluation before changing thresholds. Keep excerpts from the same item together. Retain the current calibration and repetition penalty until the evidence supports a change.
