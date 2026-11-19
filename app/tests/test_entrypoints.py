import json
import sys
import threading
from pathlib import Path

import pytest

import translate_cli
import webui
from samples.fixtures import PAPER_ENV, PAPER_NAME, find_paper
from src import config, pipeline


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.json")


def test_cli_uses_saved_mode_in_default_output_name(tmp_path, monkeypatch):
    source = tmp_path / "paper.txt"
    source.write_text("This paper describes language models.", encoding="utf-8")
    config.save_config(config.Config(output_mode="updown"))
    monkeypatch.setattr(sys, "argv", ["translate_cli.py", str(source), "--mock"])

    assert translate_cli.main() == 0
    output = tmp_path / "paper_translation_bilingual.txt"
    assert source.read_text(encoding="utf-8") in output.read_text(encoding="utf-8")
    assert not (tmp_path / "paper_translation.txt").exists()


@pytest.mark.parametrize("name,same_output", [("unsupported.xlsx", False), ("paper.txt", True)])
def test_cli_rejects_invalid_paths_before_network(tmp_path, monkeypatch, name, same_output):
    source = tmp_path / name
    source.write_text("The original must survive.", encoding="utf-8")
    argv = ["translate_cli.py", str(source)]
    if same_output:
        argv.extend(["-o", str(source)])
    monkeypatch.setattr(sys, "argv", argv)

    def check_connection(_cfg):
        pytest.fail("Invalid paths must be rejected before connecting to a service.")

    monkeypatch.setattr(translate_cli, "check_connection", check_connection)
    assert translate_cli.main() == 2
    assert source.read_text(encoding="utf-8") == "The original must survive."


def test_workspace_default_output_keeps_subdirectories(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "workspace_root", lambda: tmp_path)
    source = tmp_path / "documents" / "originals" / "machine-learning" / "paper.PDF"
    output = tmp_path / "documents" / "translations" / "machine-learning" / "paper_translation_updown.pdf"
    outside = tmp_path / "elsewhere" / "paper.pdf"

    assert pipeline.default_output_path(str(source), "updown") == output
    assert pipeline.default_output_path(str(outside), "translated") == outside.with_name(
        "paper_translation.pdf")
    assert pipeline.default_output_path(str(source), "updown", str(tmp_path)) == (
        tmp_path / output.name)


def test_web_job_keeps_outputs_and_sources_distinct(tmp_path, monkeypatch):
    first = tmp_path / "a" / "paper.txt"
    second = tmp_path / "b" / "paper.txt"
    outdir = tmp_path / "out"
    reserved = outdir / "paper_translation.txt"
    for path, text in (
        (first, "The first paper discusses neural networks."),
        (second, "Different data is used by the second paper."),
        (reserved, "This source shares the name of an output."),
    ):
        path.parent.mkdir()
        path.write_text(text, encoding="utf-8")
    assert reserved.exists()

    job = {"status": "running", "percent": 0, "message": "",
           "log": [], "outputs": [], "cancel": threading.Event()}
    monkeypatch.setitem(webui.JOBS, "job", job)
    webui._run_job("job", [str(first), str(second), str(reserved)], {},
                   mock=True, outdir=str(outdir))

    assert job["status"] == "done"
    outputs = [Path(entry["file"]) for entry in job["outputs"]]
    assert [path.name for path in outputs] == [
        "paper_translation (1).txt", "paper_translation (2).txt",
        "paper_translation_translation.txt",
    ]
    assert all(path.is_file() for path in outputs)
    assert reserved.read_text(encoding="utf-8") == "This source shares the name of an output."


def test_benchmark_discovery_supports_new_and_legacy_locations(tmp_path, monkeypatch):
    monkeypatch.delenv(PAPER_ENV, raising=False)
    program = tmp_path / "app"
    legacy = tmp_path / PAPER_NAME
    legacy.touch()
    assert find_paper(program) == legacy

    current = tmp_path / "documents" / "originals" / PAPER_NAME
    current.parent.mkdir(parents=True)
    current.touch()
    assert find_paper(program) == current
    monkeypatch.setenv(PAPER_ENV, str(legacy))
    assert find_paper(program) == legacy


def test_config_loads_bom_and_prefers_saved_settings_over_environment(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_MODEL", "environment-model")
    config.CONFIG_PATH.write_text(json.dumps({"model": "saved-model"}), encoding="utf-8-sig")

    assert config.load_config().model == "saved-model"
    assert config.load_config(model="explicit-model").model == "explicit-model"


def test_config_ignores_non_object_and_does_not_save_cache_refresh():
    config.CONFIG_PATH.write_text('["unexpected"]', encoding="utf-8")
    assert config.load_config().batch_size == config.Config().batch_size

    config.save_config(config.Config(refresh_cache=True))
    assert "refresh_cache" not in json.loads(config.CONFIG_PATH.read_text(encoding="utf-8"))
    assert not config.load_config().refresh_cache
