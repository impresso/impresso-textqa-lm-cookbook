$(call log.debug, BEGIN INCLUDE: mk/processing_textqalm.mk)
###############################################################################
# TEXTQALM processing: one output file per canonical audios year directory.
#   $(LOCAL_PATH_CANONICAL_AUDIOS)/SOURCE-YEAR.stamp
#     -> $(LOCAL_PATH_TEXTQALM)/SOURCE-YEAR.jsonl.bz2  (+ .log.gz), uploaded to S3
###############################################################################

# USER-VARIABLE: TEXTQALM_MODEL_OPTION
TEXTQALM_MODEL_OPTION ?= croissantllm/CroissantLLMBase
  $(call log.debug, TEXTQALM_MODEL_OPTION)

# USER-VARIABLE: TEXTQALM_MEDIUM_OPTION
# radio | print | handwritten | none (none = no metadata prefix)
TEXTQALM_MEDIUM_OPTION ?= radio
  $(call log.debug, TEXTQALM_MEDIUM_OPTION)

# USER-VARIABLE: TEXTQALM_LM_LG_OPTION
# Language the model and calibration are meant for; other-language items are skipped.
TEXTQALM_LM_LG_OPTION ?= fr
  $(call log.debug, TEXTQALM_LM_LG_OPTION)

TEXTQALM_BATCH_SIZE_OPTION ?= 8
TEXTQALM_WINDOW_SIZE_OPTION ?= 512
TEXTQALM_STRIDE_OPTION ?= 256
TEXTQALM_MIN_WORDS_OPTION ?= 20
# e.g. --device cuda / --dtype bf16
TEXTQALM_EXTRA_OPTION ?=

processing-target :: textqalm-target

# VARIABLE: LOCAL_TEXTQALM_FILES
LOCAL_TEXTQALM_FILES := \
    $(patsubst $(LOCAL_PATH_CANONICAL_AUDIOS)/%.stamp,$(LOCAL_PATH_TEXTQALM)/%.jsonl.bz2,\
      $(LOCAL_CANONICAL_AUDIOS_STAMP_FILE_LIST))
  $(call log.debug, LOCAL_TEXTQALM_FILES)

#: Score all locally synced canonical audio years with the LM
textqalm-target: check-textqalm-input $(LOCAL_TEXTQALM_FILES)
.PHONY: textqalm-target check-textqalm-input

# A missing year has no stamp and would otherwise silently disappear from the job.
MISSING_TEXTQALM_YEARS := $(foreach year,$(NEWSPAPER_YEARS),$(if $(filter %-$(year).stamp,$(LOCAL_CANONICAL_AUDIOS_STAMP_FILE_LIST)),,$(year)))
check-textqalm-input:
	@test -z "$(strip $(MISSING_TEXTQALM_YEARS))" || { echo "Missing audio stamps for $(NEWSPAPER) years $(MISSING_TEXTQALM_YEARS)" >&2; exit 1; }
	@test -n "$(strip $(LOCAL_TEXTQALM_FILES))" || { echo "No synced audio years for $(NEWSPAPER)" >&2; exit 1; }


# Always check remote provenance and issue ETag, even for a current local stamp.
.PHONY: check-textqalm-run
.PRECIOUS: $(LOCAL_PATH_TEXTQALM)/%.jsonl.bz2
$(LOCAL_PATH_TEXTQALM)/%.jsonl.bz2: $(LOCAL_PATH_CANONICAL_AUDIOS)/%.stamp check-textqalm-run | check-textqalm-input
	$(MAKE_SILENCE_RECIPE) \
	mkdir -p $(@D) && \
	$(PYTHON) lib/cli_textqalm.py \
	  --infile $(call LocalToS3,$(basename $<)) \
	  --issue-file $(S3_PATH_CANONICAL_ISSUES)/$*-issues.jsonl.bz2 \
	  --outfile $@ \
	  --model $(TEXTQALM_MODEL_OPTION) \
	  --medium $(TEXTQALM_MEDIUM_OPTION) \
	  --lm-lg $(TEXTQALM_LM_LG_OPTION) \
	  --run-id $(RUN_ID_TEXTQALM) \
	  --batch-size $(TEXTQALM_BATCH_SIZE_OPTION) \
	  --window-size $(TEXTQALM_WINDOW_SIZE_OPTION) \
	  --stride $(TEXTQALM_STRIDE_OPTION) \
	  --min-words $(TEXTQALM_MIN_WORDS_OPTION) \
	  $(TEXTQALM_EXTRA_OPTION) \
	  --log-level $(LOGGING_LEVEL) \
	  --audio-stamp $< \
	  --publish $(call LocalToS3,$@) \
	  --log-file $@.log.gz

$(call log.debug, END INCLUDE: mk/processing_textqalm.mk)
