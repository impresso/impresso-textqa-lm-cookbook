$(call log.debug, BEGIN INCLUDE: mk/paths_textqalm.mk)
###############################################################################
# TEXTQALM paths
# S3 and local output paths of the LM-based text quality assessment run.
###############################################################################

# USER-VARIABLE: S3_BUCKET_TEXTQALM
# Output bucket for textqa results (merged later by consolidated canonical).
S3_BUCKET_TEXTQALM ?= 114-canonical-processed-staging
  $(call log.debug, S3_BUCKET_TEXTQALM)

# USER-VARIABLE: PROCESS_LABEL_TEXTQALM
PROCESS_LABEL_TEXTQALM ?= textqalm
  $(call log.debug, PROCESS_LABEL_TEXTQALM)

# USER-VARIABLE: TASK_TEXTQALM
TASK_TEXTQALM ?= bpb
  $(call log.debug, TASK_TEXTQALM)

# USER-VARIABLE: MODEL_ID_TEXTQALM
# Short model label used in the run id (the HF model is TEXTQALM_MODEL_OPTION).
MODEL_ID_TEXTQALM ?= croissantllm
  $(call log.debug, MODEL_ID_TEXTQALM)

# USER-VARIABLE: RUN_VERSION_TEXTQALM
RUN_VERSION_TEXTQALM ?= v0-1-0
  $(call log.debug, RUN_VERSION_TEXTQALM)

# VARIABLE: RUN_ID_TEXTQALM
RUN_ID_TEXTQALM := $(PROCESS_LABEL_TEXTQALM)-$(TASK_TEXTQALM)-$(MODEL_ID_TEXTQALM)_$(RUN_VERSION_TEXTQALM)
  $(call log.debug, RUN_ID_TEXTQALM)

# VARIABLE: PATH_TEXTQALM
# Uses CANONICAL_PATH_SEGMENT (PROVIDER/SOURCE) from cookbook/paths_canonical.mk.
PATH_TEXTQALM := $(S3_BUCKET_TEXTQALM)/$(PROCESS_LABEL_TEXTQALM)/$(RUN_ID_TEXTQALM)/$(CANONICAL_PATH_SEGMENT)
  $(call log.debug, PATH_TEXTQALM)

S3_PATH_TEXTQALM := s3://$(PATH_TEXTQALM)
  $(call log.debug, S3_PATH_TEXTQALM)

LOCAL_PATH_TEXTQALM := $(BUILD_DIR)/$(PATH_TEXTQALM)
  $(call log.debug, LOCAL_PATH_TEXTQALM)

$(call log.debug, END INCLUDE: mk/paths_textqalm.mk)
