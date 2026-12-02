##########################################################################################
# Makefile for impresso textqa-lm: LM-based (bits-per-byte) quality assessment of
# canonical radio transcripts. Results are merged by impresso-consolidated-canonical.
#
# Run `make` for help. Typical use:
#   make newspaper CFG=configs/config-textqalm_rts_croissantllm_v0-1-0.mk PROVIDER=RTS NEWSPAPER=ana_media
##########################################################################################

include cookbook/log.mk

# USER-VARIABLE: CONFIG_LOCAL_MAKE
# Local configuration file (never commit config.local.mk); override with CFG=...
CONFIG_LOCAL_MAKE ?= config.local.mk
ifdef CFG
  CONFIG_LOCAL_MAKE := $(CFG)
  $(info # Overriding CONFIG_LOCAL_MAKE to $(CONFIG_LOCAL_MAKE) from CFG variable)
else
  $(call log.info, CONFIG_LOCAL_MAKE)
endif
-include $(CONFIG_LOCAL_MAKE)

  $(call log.info, LOGGING_LEVEL)

#: Show help message
help::
	@echo "Usage: make <target>"
	@echo "Targets:"
	@echo "  setup             # Prepare local directories and check the Python environment"
	@echo "  newspaper         # Sync and score all years of one radio source (NEWSPAPER=..., PROVIDER=...)"
	@echo "  collection        # Run 'newspaper' for every source in the newspaper list"
	@echo "  textqalm-target   # Score locally synced canonical audio years"
	@echo "  test              # Run the Python unit tests"
	@echo "  item-report       # HTML ASR quality report for CI_IDS=\"id1 id2\" (PROVIDER=RTS)"
	@echo "  dev-sample-lm     # Score local *_unsegmented.txt transcripts (RADIO_DATA=...)"

.DEFAULT_GOAL := help
.PHONY: help

include cookbook/make_settings.mk

# Radio canonical input only (pages are not supported yet).
CANONICAL_INPUT_KIND ?= audios
USE_CANONICAL ?= 1
NEWSPAPER_HAS_PROVIDER ?= 1

# SETUP
include cookbook/setup.mk
include cookbook/setup_python.mk
include cookbook/newspaper_list.mk

# PATHS
include cookbook/paths_canonical.mk
include mk/paths_textqalm.mk

# MAIN TARGETS
include cookbook/main_targets.mk

# SYNCHRONIZATION
include cookbook/sync.mk
include cookbook/sync_canonical.mk
include mk/sync_textqalm.mk
include cookbook/clean.mk

# PROCESSING
include cookbook/processing.mk
include mk/processing_textqalm.mk

# FUNCTIONS
include cookbook/local_to_s3.mk

# DEVELOPMENT
include mk/dev_textqalm.mk
