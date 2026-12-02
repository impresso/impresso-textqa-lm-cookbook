$(call log.debug, BEGIN INCLUDE: mk/dev_textqalm.mk)
###############################################################################
# Development targets: unit tests and quick runs on local plain-text transcripts.
###############################################################################

# USER-VARIABLE: RADIO_DATA
# Directory of local *_unsegmented.txt radio transcripts (set in config.local.mk).
RADIO_DATA ?=
DEV_OUTPUT_DIR ?= outputs

#: Run unit tests
test:
	$(PYTHON) -m pytest -v
.PHONY: test

#: Tier 1 heuristics on 20 local transcripts
dev-sample-heuristics:
	@test -n "$(RADIO_DATA)" || { echo "Set RADIO_DATA=<dir with *_unsegmented.txt>" >&2; exit 1; }
	mkdir -p $(DEV_OUTPUT_DIR)
	$(PYTHON) -m impresso_textqa_lm.cli --input $(RADIO_DATA) --heuristics-only --limit 20 \
	  --output $(DEV_OUTPUT_DIR)/sample_heuristics.jsonl
.PHONY: dev-sample-heuristics

#: LM scoring + HTML heatmap on 5 local transcripts
dev-sample-lm:
	@test -n "$(RADIO_DATA)" || { echo "Set RADIO_DATA=<dir with *_unsegmented.txt>" >&2; exit 1; }
	mkdir -p $(DEV_OUTPUT_DIR)
	$(PYTHON) -m impresso_textqa_lm.cli --input $(RADIO_DATA) \
	  --model $(TEXTQALM_MODEL_OPTION) --batch-size $(TEXTQALM_BATCH_SIZE_OPTION) --limit 5 \
	  --output $(DEV_OUTPUT_DIR)/sample_lm.jsonl --html $(DEV_OUTPUT_DIR)/sample_lm.html
.PHONY: dev-sample-lm

$(call log.debug, END INCLUDE: mk/dev_textqalm.mk)
