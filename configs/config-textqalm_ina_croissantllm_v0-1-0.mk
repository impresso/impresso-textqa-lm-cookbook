# textqa-lm on INA canonical radio (French), CroissantLLM.
# Reads production canonical (112-canonical-final), writes to the staging processed bucket.
S3_BUCKET_CANONICAL ?= 112-canonical-final
S3_PREFIX_NEWSPAPERS_TO_PROCESS_BUCKET ?= $(S3_BUCKET_CANONICAL)
NEWSPAPER_FNMATCH ?= INA/*
NEWSPAPERS_TO_PROCESS_FILE ?= $(BUILD_DIR)/newspapers-ina.txt
CANONICAL_INPUT_KIND ?= audios

# Default provider for item-report and single-source runs.
PROVIDER ?= INA

S3_BUCKET_TEXTQALM ?= 114-canonical-processed-staging
MODEL_ID_TEXTQALM ?= croissantllm
RUN_VERSION_TEXTQALM ?= v0-1-0

TEXTQALM_MODEL_OPTION ?= croissantllm/CroissantLLMBase
TEXTQALM_MEDIUM_OPTION ?= radio
TEXTQALM_LM_LG_OPTION ?= fr
TEXTQALM_BATCH_SIZE_OPTION ?= 8

# One LM per process: keep parallelism low on a single GPU.
COLLECTION_JOBS ?= 1
NEWSPAPER_JOBS ?= 1
