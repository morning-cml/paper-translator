import json

import pytest

import build


@pytest.mark.parametrize("onefile", [False, True])
def test_windows_build_binary_sets_version_and_packaging_mode(tmp_path, monkeypatch, onefile):
    calls = []
    monkeypatch.setattr(build, "IS_MAC", False)
    monkeypatch.setattr(build, "IS_WIN", True)
    monkeypatch.setattr(build, "PLATFORM_TAG", "win")
    monkeypatch.setattr(build, "git_commit", lambda: "test-commit")
    monkeypatch.setattr(build, "git_dirty", lambda: False)
    monkeypatch.setattr(build, "make_icon", lambda output: None)
    monkeypatch.setattr(build, "run", lambda args, **kwargs: calls.append(args))

    info = build._build_binary("full", tmp_path / "work", tmp_path / "dist", onefile=onefile)

    metadata = json.loads(info.read_text(encoding="utf-8"))
    assert metadata["version"] == build.__version__
    assert metadata["layout"] == ("onefile" if onefile else "onedir")
    assert ("--onefile" in calls[0]) is onefile
    assert calls[0][calls[0].index("--name") + 1] == "paper-translator"
    assert "--collect-all" in calls[0] and "rapidocr_onnxruntime" in calls[0]
