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

# USER-VARIABLE: CI_IDS
# Content item ids for item-report, e.g. CI_IDS="ana_media-1996-12-16-a-i0001"
CI_IDS ?=
ITEM_REPORT_DIR ?= $(BUILD_DIR)/reports
# Defaults to the first id; set ITEM_REPORT_NAME for multi-item reports.
ITEM_REPORT_NAME ?= $(firstword $(CI_IDS))

#: HTML ASR quality report (timeline + token heatmap, web app links) for CI_IDS
item-report:
	@test -n "$(CI_IDS)" || { echo "Set CI_IDS=<content item id(s)>" >&2; exit 1; }
	mkdir -p $(ITEM_REPORT_DIR)
	$(PYTHON) lib/cli_textqalm_report.py \
	  --ids $(CI_IDS) \
	  --canonical-base s3://$(S3_BUCKET_CANONICAL)/$(PROVIDER) \
	  --model $(TEXTQALM_MODEL_OPTION) \
	  --medium $(TEXTQALM_MEDIUM_OPTION) \
	  --lm-lg $(TEXTQALM_LM_LG_OPTION) \
	  --window-size $(TEXTQALM_WINDOW_SIZE_OPTION) \
	  --stride $(TEXTQALM_STRIDE_OPTION) \
	  --min-words $(TEXTQALM_MIN_WORDS_OPTION) \
	  --batch-size $(TEXTQALM_BATCH_SIZE_OPTION) \
	  $(TEXTQALM_EXTRA_OPTION) \
	  --output $(ITEM_REPORT_DIR)/$(ITEM_REPORT_NAME).html \
	  --log-level $(LOGGING_LEVEL)
	@echo "Report: $(ITEM_REPORT_DIR)/$(ITEM_REPORT_NAME).html"
.PHONY: item-report
