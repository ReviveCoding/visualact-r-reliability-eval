from __future__ import annotations

import hashlib
import json
from pathlib import Path


def test_ci_covers_package_installs_and_both_hosted_os_paths() -> None:
    workflow = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "runs-on: ubuntu-latest" in workflow
    assert "runs-on: windows-latest" in workflow
    assert "workflow_dispatch:" in workflow
    assert "timeout-minutes:" in workflow
    assert "actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803" in workflow
    assert "actions/setup-python@ece7cb06caefa5fff74198d8649806c4678c61a1" in workflow
    assert "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9" in workflow
    assert "python -m pip check" in workflow
    assert "python -m build --sdist --wheel --outdir dist" in workflow
    assert "wheel_fixture" in workflow
    assert "sdist_fixture" in workflow
    assert "System.Management.Automation.Language.Parser" in workflow
    assert "persist-credentials: false" in workflow
    assert "PYTEST_DISABLE_PLUGIN_AUTOLOAD" in workflow
    assert "OPENBLAS_NUM_THREADS" in workflow
    assert "runtime-provenance" in workflow


def test_phase_a_script_integrity() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = root / "docs/manifests/visualact-r-phase-a-manifest.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    scripts = {item["name"]: item for item in entries if item["name"].endswith(".ps1")}
    assert set(scripts) == {
        "run_visualact_phase_a.ps1",
        "Start-VisualActR-PhaseA.ps1",
        "Verify-VisualActR-PhaseA.ps1",
    }
    for name, entry in scripts.items():
        path = root / "scripts/legacy" / name
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        assert entry["bytes"] == len(data), name
        assert entry["sha256"] == digest, name
        checksum = path.with_suffix(".ps1.sha256").read_text(encoding="utf-8")
        assert checksum.split() == [digest, name], name
