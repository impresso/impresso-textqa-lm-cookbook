"""Immutable S3 runs. Only a matching, current annual archive can be reused."""

import hashlib
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

from botocore.exceptions import ClientError
from impresso_cookbook import parse_s3_path

from impresso_textqa_lm import calibration
from impresso_textqa_lm.assessment import ScoringConfig
from impresso_textqa_lm.scorer import resolve_device, resolve_dtype


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def pin_revision(config: ScoringConfig) -> ScoringConfig:
    """Pin both loaders to the same resolved Hub snapshot before inference."""
    from transformers.utils.hub import cached_file, extract_commit_hash

    snapshot = cached_file(config.model, "config.json", revision=config.revision)
    revision = extract_commit_hash(snapshot, None)
    if not revision:
        raise ValueError("Publishing requires a versioned Hugging Face model snapshot")
    return replace(config, revision=revision)


def run_config(run_id: str, scoring: ScoringConfig) -> dict:
    """Describe the same resolved scoring settings passed to the assessor."""
    if not scoring.revision:
        raise ValueError("Publication requires a pinned revision")
    device = resolve_device(scoring.device)
    package = Path(calibration.__file__).parent
    sources = [
        package / f"{name}.py"
        for name in (
            "assessment",
            "canonical",
            "heuristics",
            "calibration",
            "prefix",
            "scorer",
        )
    ]
    sources.append(Path(__file__).with_name("cli_textqalm.py"))
    return {
        "run_id": run_id,
        "model": scoring.model,
        "model_revision": scoring.revision,
        "tokenizer_revision": scoring.revision,
        "device": device,
        "dtype": str(resolve_dtype(device, scoring.dtype)),
        "medium": scoring.medium,
        "lm_lg": scoring.lm_lg,
        "min_words": scoring.min_words,
        "window_size": scoring.window_size,
        "stride": scoring.stride,
        "batch_size": scoring.batch_size,
        "normalization": {
            "unicode": "NFKC",
            "fix_french_spacing": scoring.fix_french_spacing,
        },
        "calibration": asdict(calibration.CalibrationConfig()),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
    }


def optional_object(method, **kwargs):
    try:
        return method(**kwargs)
    except ClientError as exc:
        if exc.response["Error"]["Code"] in {"NoSuchKey", "404", "NotFound"}:
            return None
        raise


class Publication:
    def __init__(self, client, o, scoring: ScoringConfig):
        self.client = client
        self.bucket, self.key = parse_s3_path(o.publish)
        root, sep, _ = self.key.partition(f"/{o.run_id}/")
        if not sep or not o.run_id:
            raise ValueError("Publication path must contain the run ID")
        self.prefix = root + sep
        self.config = run_config(o.run_id, scoring)
        self.options = o
        self.inputs = self.input_digest()
        self.metadata = {
            "textqalm-config": digest(self.config),
            "textqalm-input": self.inputs,
        }

    def input_digest(self):
        o = self.options
        bucket, key = parse_s3_path(o.issue_file)
        issue = self.client.head_object(Bucket=bucket, Key=key)
        return digest(
            {
                "issues": o.issue_file,
                "etag": issue["ETag"],
                "audios": o.infile,
                "stamp_ns": Path(o.audio_stamp).stat().st_mtime_ns,
            }
        )

    def verify_manifest(self, location):
        existing = optional_object(self.client.get_object, **location)
        if not existing:
            return False
        if json.loads(existing["Body"].read())["config"] != self.config:
            raise ValueError(
                "Incompatible TextQALM configuration. Use a new run version"
            )
        return True

    def check_manifest(self, *, create=False):
        """Never attach a new manifest to a populated legacy run."""
        location = {"Bucket": self.bucket, "Key": self.prefix + "_run.json"}
        if self.verify_manifest(location):
            return
        if self.client.list_objects_v2(
            Bucket=self.bucket, Prefix=self.prefix, MaxKeys=1
        ).get("Contents"):
            # A concurrent worker may have just created the manifest.
            if self.verify_manifest(location):
                return
            raise ValueError(
                "Existing run lacks compatible provenance. Use a new run version"
            )
        if create:
            manifest = {
                "config": self.config,
                "git_version": os.getenv("git_version"),
                "config_sha256": digest(self.config),
            }
            try:
                self.client.put_object(
                    **location, Body=json.dumps(manifest).encode(), IfNoneMatch="*"
                )
            except ClientError as exc:
                if exc.response["Error"]["Code"] not in {"412", "PreconditionFailed"}:
                    raise
            if not self.verify_manifest(location):
                raise RuntimeError("Could not verify published run manifest")

    def reusable(self):
        self.check_manifest()
        current = optional_object(
            self.client.head_object, Bucket=self.bucket, Key=self.key
        )
        if current is None:
            return False
        if not current["ContentLength"] or any(
            current["Metadata"].get(k) != v for k, v in self.metadata.items()
        ):
            raise ValueError(
                "Stale or incompatible annual output. Use a new run version"
            )
        return True

    def publish(self, path, timestamp):
        if self.input_digest() != self.inputs:
            raise ValueError("Canonical inputs changed during scoring")
        self.check_manifest(create=True)
        with path.open("rb") as body:
            self.client.put_object(
                Bucket=self.bucket,
                Key=self.key,
                Body=body,
                Metadata={**self.metadata, "impresso-last-ts": timestamp},
                IfNoneMatch="*",
            )
