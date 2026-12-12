"""Offline collection safeguards. No credentials, model downloads or real uploads."""

import bz2
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
import cli_textqalm as cli
from textqalm_run import Publication, pin_revision

from impresso_textqa_lm.assessment import ScoringConfig
from impresso_textqa_lm.prefix import build_prefix
from impresso_textqa_lm.scorer import InsufficientEvidence


def processor(target, *inputs):
    args = cli.parse_arguments(
        ["--infile", *map(str, inputs), "--outfile", str(target)]
    )
    return cli.TextQALMProcessor(args, ScoringConfig.from_args(args))


def test_empty_prefix_is_fatal_even_with_other_inputs():
    with pytest.raises(FileNotFoundError, match="missing"):
        cli.expand_inputs(
            ["a.jsonl.bz2", "s3://bucket/missing"], lambda bucket, prefix: iter([])
        )


@pytest.mark.parametrize("data", ["", '{"s":[{"u":[]}]}', "invalid"])
def test_no_publication_on_invalid_input(tmp_path, data):
    source = tmp_path / "audio.jsonl"
    source.write_text(data)
    target = tmp_path / "year.jsonl.bz2"
    target.write_bytes(b"previous")
    remote = Mock()
    with pytest.raises(ValueError):
        processor(target, source).run(remote)
    remote.publish.assert_not_called()
    assert target.read_bytes() == b"previous"


def test_all_skipped_is_valid_after_merging(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    first.write_text(json.dumps({"s": [{"pOf": "empty"}, {"pOf": "merged"}]}))
    second.write_text(
        json.dumps(
            {
                "s": [
                    {"pOf": key, "u": [{"ss": [{"t": [{"tx": value}]}]}]}
                    for key, value in [
                        ("empty", "  "),
                        ("merged", "bonjour"),
                        ("merged", ""),
                    ]
                ]
            }
        )
    )
    target = tmp_path / "out.jsonl.bz2"
    worker = processor(target, first, second)
    remote = Mock()
    worker.run(remote)
    remote.publish.assert_called_once()
    with bz2.open(target) as fh:
        rows = list(map(json.loads, fh))
    assert [(r["id"], r["skip_reason"], r["qa_score"]) for r in rows] == [
        ("empty", "empty_text", None),
        ("merged", "too_short", None),
    ]
    assert worker.stats == {
        "extracted": 2,
        "scored": 0,
        "empty_text": 1,
        "too_short": 1,
        "other_lg": 0,
        "heuristics_only": 0,
        "insufficient_evidence": 0,
    }


def test_failure_after_first_record_preserves_previous_file(tmp_path, monkeypatch):
    source = tmp_path / "a"
    source.write_text('{"s":[{"pOf":"a"},{"pOf":"b"}]}')
    target = tmp_path / "out.jsonl"
    target.write_text("old")
    worker = processor(target, source)
    monkeypatch.setattr(
        worker,
        "score_item",
        Mock(side_effect=[{"id": "a", "qa_score": 0.0}, RuntimeError("failed")]),
    )
    remote = Mock()
    with pytest.raises(RuntimeError):
        worker.run(remote)
    remote.publish.assert_not_called()
    assert target.read_text() == "old"
    assert set(tmp_path.iterdir()) == {source, target}


@pytest.mark.parametrize(
    "args",
    [
        ["--outfile", "s3://out/key"],
        ["--outfile", "local", "--publish", "s3://out/key"],
    ],
)
def test_no_heuristics_publication(args, capsys):
    with pytest.raises(SystemExit):
        cli.parse_arguments(["--infile", "a", "--heuristics-only", *args])
    assert "limited to local output" in capsys.readouterr().err


class Store:
    """Only implement the four S3 operations used by Publication."""

    def __init__(self):
        self.objects = {}
        self.etag = "first"

    def head_object(self, *, Bucket, Key):
        if Bucket == "input":
            return {"ETag": self.etag}
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        body, metadata = self.objects[Key]
        return {"Metadata": metadata, "ContentLength": len(body)}

    def get_object(self, *, Bucket, Key):
        self.head_object(Bucket=Bucket, Key=Key)
        return {"Body": io.BytesIO(self.objects[Key][0])}

    def list_objects_v2(self, *, Bucket, Prefix, MaxKeys):
        return {"Contents": [k for k in self.objects if k.startswith(Prefix)][:MaxKeys]}

    def put_object(self, *, Bucket, Key, Body, IfNoneMatch, Metadata=None):
        assert Bucket == "out" and IfNoneMatch == "*" and Key not in self.objects
        self.objects[Key] = (Body if isinstance(Body, bytes) else Body.read(), Metadata)


@pytest.fixture
def run(tmp_path, monkeypatch):
    stamp = tmp_path / "audio.stamp"
    stamp.touch()
    monkeypatch.setattr(
        "transformers.utils.hub.cached_file",
        lambda *a, **kw: "/cache/snapshots/" + "a" * 40 + "/config.json",
    )
    args = cli.parse_arguments(
        [
            "--infile",
            "s3://input/audios/year",
            "--issue-file",
            "s3://input/issues",
            "--outfile",
            str(tmp_path / "out"),
            "--audio-stamp",
            str(stamp),
            "--publish",
            "s3://out/textqalm/run/RTS/source/year.jsonl.bz2",
            "--run-id",
            "run",
            "--device",
            "cpu",
        ]
    )
    return Store(), args


def publication(store, args):
    return Publication(store, args, pin_revision(ScoringConfig.from_args(args)))


def test_manifest_and_reuse(run):
    store, args = run
    pub = publication(store, args)
    assert not pub.reusable() and not store.objects
    path = Path(args.outfile)
    path.write_bytes(b"archive")
    pub.publish(path, "time")
    manifest = json.loads(store.objects["textqalm/run/_run.json"][0])
    config = manifest["config"]
    assert config["model_revision"] == config["tokenizer_revision"] == "a" * 40
    assert config["normalization"]["unicode"] == "NFKC"
    assert config["calibration"]["bpb_midpoint"] == 1.25
    assert args.revision is None
    assert {"assessment.py", "scorer.py"} <= config["source_sha256"].keys()
    assert publication(store, args).reusable()
    args.medium = "none"
    with pytest.raises(ValueError, match="Incompatible"):
        publication(store, args).reusable()
    args.medium = "radio"
    store.etag = "corrected"
    with pytest.raises(ValueError, match="Stale"):
        publication(store, args).reusable()
    store.etag = "first"
    os.utime(args.audio_stamp, (100, 100))
    with pytest.raises(ValueError, match="Stale"):
        publication(store, args).reusable()


def test_legacy_and_changed_inputs_fail_closed(run):
    store, args = run
    pub = publication(store, args)
    store.objects[pub.key] = (b"legacy", {})
    with pytest.raises(ValueError, match="provenance"):
        pub.reusable()
    store.etag = "corrected"
    with pytest.raises(ValueError, match="changed during scoring"):
        pub.publish(Path(args.outfile), "time")
    assert store.objects == {pub.key: (b"legacy", {})}


def make(tmp_path, provider, *args):
    return subprocess.run(
        [
            "make",
            f"BUILD_DIR={tmp_path}",
            "PYTHON=echo",
            f"CFG=configs/config-textqalm_{provider}_croissantllm_v0-1-0.mk",
            *args,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def test_provider_switch_and_override(tmp_path):
    for provider in ("rts", "ina"):
        inventory = tmp_path / f"newspapers-{provider}.txt"
        inventory.write_text(f"{provider.upper()}/source\n")
        assert f"Using newspaper list {inventory}:" in make(
            tmp_path, provider, "newspaper-list-target"
        )
    assert f"Using newspaper list {inventory}:" in make(
        tmp_path,
        "rts",
        f"NEWSPAPERS_TO_PROCESS_FILE={inventory}",
        "newspaper-list-target",
    )


def test_resync_refreshes_output_and_rechecks_existing_year(tmp_path):
    base = (
        tmp_path
        / "114-canonical-processed-staging/textqalm/textqalm-bpb-croissantllm_v0-1-0/RTS/source"
    )
    base.mkdir(parents=True)
    marker = base.with_suffix(".last_synced")
    marker.touch()
    old = base / "source-1940.jsonl.bz2"
    old.touch()
    assert "s3_to_local_stamps" in make(
        tmp_path, "rts", "NEWSPAPER=RTS/source", "resync-output"
    )
    assert marker.exists() and not old.exists()
    base.mkdir(exist_ok=True)
    old.touch()
    audio = tmp_path / "112-canonical-final/RTS/source/audios/source-1940.stamp"
    audio.parent.mkdir(parents=True)
    audio.touch()
    os.utime(audio, (100, 100))
    command = make(tmp_path, "rts", "NEWSPAPER=RTS/source", "textqalm-target")
    assert "--publish s3://" in command and f"--audio-stamp {audio}" in command

    with pytest.raises(subprocess.CalledProcessError) as exc:
        make(
            tmp_path,
            "rts",
            "NEWSPAPER=RTS/source",
            "NEWSPAPER_YEARS=1940 1941",
            "textqalm-target",
        )
    assert "1941" in exc.value.stderr and "--publish" not in exc.value.stdout


def test_report_matches_canonical_eligibility_and_scoring(tmp_path, monkeypatch):
    import cli_textqalm_report as report

    from impresso_textqa_lm.scorer import LMScores, WindowScore

    ids = [f"j_midi-1940-08-27-a-i{i:04d}" for i in range(1, 5)]
    long_text = " ".join(f"mot{i}" for i in range(21))
    issues = {"i": [{"m": {"id": ids[1], "lg": "de"}}]}
    audio = {
        "s": [
            {"pOf": key, "u": [{"ss": [{"t": [{"tx": text}]}]}]}
            for key, text in zip(ids, ["", long_text, "court", long_text])
        ]
    }
    monkeypatch.setattr(report, "expand_inputs", lambda paths, list_objects: ["audio"])
    monkeypatch.setattr(
        report,
        "_open",
        lambda path: io.StringIO(json.dumps(audio if path == "audio" else issues)),
    )
    model = Mock()
    model.score.return_value = LMScores(
        model_id="test",
        num_tokens=80,
        bpb=0.8,
        ppl=4,
        nll_mean=1.3,
        nll_p90=2,
        nll_std=0.2,
        bpb_max_window=0.8,
        num_windows=1,
        windows=[WindowScore(0, 0.8, 4, 80, long_text)],
    )
    monkeypatch.setattr(
        "impresso_textqa_lm.assessment.CausalLMScorer", lambda **kw: model
    )
    target = tmp_path / "report.html"
    report.main(["--ids", *ids, "--output", str(target)])
    html = target.read_text()
    for reason in ("empty_text", "issue_lg=de", "too_short"):
        assert f"Skipped ({reason})" in html
    model.score.assert_called_once_with(
        long_text,
        prefix=build_prefix("radio", "fr", "j_midi", 1940),
        return_windows=True,
        return_tokens=True,
    )
    row = processor(tmp_path / "out", "audio").score_item(
        {"id": ids[-1], "ft": long_text}
    )
    assert f"QA {row['qa_score']:.3f}" in html
    assert "0.800 (80 tokens)" in html
    assert html.count('class="pill band-') == 1


def test_insufficient_evidence_is_a_skip_but_inference_failure_propagates(tmp_path):
    worker = processor(tmp_path / "out", "audio")
    worker.assessor.scorer = Mock()
    worker.assessor.scorer.score.side_effect = [
        InsufficientEvidence(),
        FloatingPointError(),
    ]
    item = {"id": "j_midi-1940-08-27-a-i0001", "ft": "mot " * 21}
    row = worker.score_item(item)
    assert row["qa_score"] is None and row["skip_reason"] == "insufficient_evidence"
    assert worker.stats["insufficient_evidence"] == 1
    with pytest.raises(FloatingPointError):
        worker.score_item(item)


def test_published_revision_reaches_scorer_without_mutating_args(run, monkeypatch):
    store, args = run
    args.revision = "main"
    model_factory = Mock()
    monkeypatch.setattr("impresso_textqa_lm.assessment.CausalLMScorer", model_factory)
    monkeypatch.setattr(cli, "parse_arguments", lambda _: args)
    monkeypatch.setattr(cli, "get_s3_client", lambda: store)

    def check_run(worker, publication):
        assert worker.assessor.scorer is model_factory.return_value
        revision = model_factory.call_args.kwargs["revision"]
        assert revision == publication.config["model_revision"] == "a" * 40
        assert revision == publication.config["tokenizer_revision"]

    monkeypatch.setattr(cli.TextQALMProcessor, "run", check_run)
    cli.main([])
    model_factory.assert_called_once()
    assert args.revision == "main"
