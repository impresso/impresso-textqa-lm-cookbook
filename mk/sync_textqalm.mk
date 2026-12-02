$(call log.debug, BEGIN INCLUDE: mk/sync_textqalm.mk)
###############################################################################
# TEXTQALM sync: create local stamps for already processed outputs on S3,
# so that make skips newspaper-years that are done.
###############################################################################

LOCAL_TEXTQALM_SYNC_STAMP_FILE := $(LOCAL_PATH_TEXTQALM).last_synced
  $(call log.debug, LOCAL_TEXTQALM_SYNC_STAMP_FILE)

$(LOCAL_PATH_TEXTQALM).last_synced:
	mkdir -p $(@D) && \
	$(PYTHON) -m impresso_cookbook.s3_to_local_stamps \
	   $(S3_PATH_TEXTQALM) \
	   --local-dir $(BUILD_DIR) \
	   --stamp-mode per-file \
	   --logfile $@.log.gz && \
	touch $@

#: Synchronize textqalm output stamps from S3
sync-textqalm: $(LOCAL_TEXTQALM_SYNC_STAMP_FILE)
.PHONY: sync-textqalm

sync-output :: sync-textqalm
sync-input :: sync-canonical

clean-sync:: clean-sync-textqalm
clean-sync-textqalm:
	rm -vrf $(LOCAL_TEXTQALM_SYNC_STAMP_FILE) $(LOCAL_PATH_TEXTQALM) || true
.PHONY: clean-sync-textqalm

$(call log.debug, END INCLUDE: mk/sync_textqalm.mk)
