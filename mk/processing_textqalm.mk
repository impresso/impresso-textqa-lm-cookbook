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
# e.g. --device cuda / --dtype bf16 / --heuristics-only
TEXTQALM_EXTRA_OPTION ?=

processing-target :: textqalm-target

# VARIABLE: LOCAL_TEXTQALM_FILES
LOCAL_TEXTQALM_FILES := \
    $(patsubst $(LOCAL_PATH_CANONICAL_AUDIOS)/%.stamp,$(LOCAL_PATH_TEXTQALM)/%.jsonl.bz2,\
      $(LOCAL_CANONICAL_AUDIOS_STAMP_FILE_LIST))
  $(call log.debug, LOCAL_TEXTQALM_FILES)

#: Score all locally synced canonical audio years with the LM
textqalm-target: $(LOCAL_TEXTQALM_FILES)
.PHONY: textqalm-target

# FILE-RULE: one newspaper-year of canonical audios
$(LOCAL_PATH_TEXTQALM)/%.jsonl.bz2: $(LOCAL_PATH_CANONICAL_AUDIOS)/%.stamp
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
	  --log-file $@.log.gz \
	&& \
	$(PYTHON) -m impresso_cookbook.local_to_s3 \
	  --set-timestamp \
	  $@        $(call LocalToS3,$@) \
	  $@.log.gz $(call LocalToS3,$@).log.gz \
	|| { rm -vf $@ ; exit 1 ; }

$(call log.debug, END INCLUDE: mk/processing_textqalm.mk)
