"""install.sh: option parsing, MDT checkout/deps checks, and unified KB builder wiring."""

import os
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Mapping
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
INSTALL_SH = REPO_ROOT / "install.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not available")


def _make_mdt_checkout(checkout: Path) -> Path:
    """Create a minimal MDT checkout layout accepted by install.sh."""
    common_dir = checkout / "src" / "document_to_fhir" / "common"
    common_dir.mkdir(parents=True, exist_ok=True)
    (common_dir / "llm_client.py").write_text("", encoding="utf-8")
    reqs = checkout / "requirements-core.txt"
    reqs.write_text("pydantic==2.0.0\n", encoding="utf-8")
    return reqs


def _make_python_shim(
    tmp_path: Path,
    *,
    mdt_imports_ok: bool = True,
    pip_log: Path | None = None,
) -> Path:
    """Create a Python shim that isolates check_mdt_imports without running real pip."""
    shim = tmp_path / "python_shim"
    lines = ["#!/usr/bin/env bash"]
    if pip_log is not None:
        lines.extend(
            [
                'if [[ "${1:-}" == "-m" && "${2:-}" == "pip" ]]; then',
                "  shift 2",
                '  if [[ "${1:-}" == "--version" ]]; then exit 0; fi',
                f'  printf "%s\\n" "$*" >> "{pip_log}"',
                "  exit 0",
                "fi",
            ]
        )
    else:
        lines.append('if [[ "${1:-}" == "-m" && "${2:-}" == "pip" ]]; then exit 1; fi')

    if mdt_imports_ok:
        lines.append('if [[ "${1:-}" == "-" && -n "${MDT_DIR:-}" ]]; then exit 0; fi')
    elif pip_log is not None:
        lines.extend(
            [
                'if [[ "${1:-}" == "-" && -n "${MDT_DIR:-}" ]]; then',
                f'  if [[ -f "{pip_log}" ]]; then exit 0; fi',
                "  exit 1",
                "fi",
            ]
        )
    else:
        lines.append('if [[ "${1:-}" == "-" && -n "${MDT_DIR:-}" ]]; then exit 1; fi')

    lines.append(f'exec "{sys.executable}" "$@"')
    shim.write_text("\n".join(lines) + "\n", encoding="utf-8")
    shim.chmod(0o755)
    return shim


def _run(
    *args: str,
    cwd: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    python_bin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHON": python_bin or sys.executable,
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "EDGE_MDT_CODING_DIR": "/nonexistent/medgemma-edge-test/mdt_coding",
    }
    for name in (
        "EDGE_MDT_PATH",
        "EDGE_MDT_CODING_CONFIG",
        "MDT_REPO_URL",
        "MDT_REPO_REF",
        "API_KEY",
        "GEMINI_API_KEY",
        "LOINC_CSV",
        "LOINC_ZIP",
        "RSNA_PLAYBOOK_CSV",
        "SNOMED_DRUG_DIR",
        "SNOMED_VACCINE_CSV",
        "MDT_KB_CLIENT_TYPE",
        "MDT_KB_MODEL",
        "MDT_KB_MAX_RANK",
        "MDT_KB_WORKERS",
        "MDT_KB_BATCH_SIZE",
        "MDT_KB_MAX_ATTEMPTS",
    ):
        env.pop(name, None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(INSTALL_SH), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        timeout=120,
        check=False,
    )


def test_script_is_executable_and_parses():
    assert os.access(INSTALL_SH, os.X_OK)
    result = subprocess.run(
        ["bash", "-n", str(INSTALL_SH)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_help_lists_every_option():
    result = _run("--help")
    assert result.returncode == 0
    for option in (
        "--mdt-dir",
        "--skip-mdt",
        "--skip-llm",
        "--skip-guidelines",
        "--skip-coding-kbs",
    ):
        assert option in result.stdout


def test_unknown_option_is_rejected():
    result = _run("--no-such-option")
    assert result.returncode == 2
    assert "Unknown option: --no-such-option" in result.stderr


def test_existing_checkout_is_reused_without_cloning(tmp_path: Path):
    checkout = tmp_path / "medical-data-toolkit"
    _make_mdt_checkout(checkout)
    shim = _make_python_shim(tmp_path)
    result = _run(
        "--mdt-dir", str(checkout), "--skip-llm", "--skip-guidelines", python_bin=str(shim)
    )
    assert result.returncode == 0, result.stderr
    assert f"Medical Data Toolkit already present: {checkout}" in result.stderr
    assert "Cloning" not in result.stderr
    assert "WARNING: Medical coding knowledge bases not built" in result.stderr
    assert f"export EDGE_MDT_PATH={checkout}" in result.stderr


def test_relative_mdt_dir_is_relative_to_the_callers_directory(tmp_path: Path):
    _make_mdt_checkout(tmp_path / "toolkit")
    shim = _make_python_shim(tmp_path)
    result = _run(
        "--mdt-dir",
        "toolkit",
        "--skip-llm",
        "--skip-guidelines",
        "--skip-coding-kbs",
        cwd=tmp_path,
        python_bin=str(shim),
    )
    assert result.returncode == 0, result.stderr
    assert f"Medical Data Toolkit already present: {tmp_path / 'toolkit'}" in result.stderr


def test_outdated_mdt_checkout_fails_with_actionable_error(tmp_path: Path):
    checkout = tmp_path / "medical-data-toolkit"
    (checkout / "src" / "document_to_fhir").mkdir(parents=True)
    shim = _make_python_shim(tmp_path)
    result = _run(
        "--mdt-dir", str(checkout), "--skip-llm", "--skip-guidelines", python_bin=str(shim)
    )
    assert result.returncode == 1
    assert "is outdated" in result.stderr
    assert "MDT_REPO_URL" in result.stderr


def test_unrelated_non_empty_directory_is_not_overwritten(tmp_path: Path):
    other = tmp_path / "something-else"
    other.mkdir()
    (other / "notes.txt").write_text("keep me", encoding="utf-8")
    result = _run("--mdt-dir", str(other), "--skip-llm", "--skip-guidelines")
    assert result.returncode == 1
    assert "is not a Medical Data Toolkit checkout" in result.stderr
    assert (other / "notes.txt").read_text(encoding="utf-8") == "keep me"


def test_reuses_existing_edge_mdt_coding_config_without_rebuilding(tmp_path: Path):
    checkout = tmp_path / "medical-data-toolkit"
    _make_mdt_checkout(checkout)
    prebuilt_yaml = tmp_path / "prebuilt_coding_config.yaml"
    prebuilt_yaml.write_text(
        "loinc_rsna_playbook_index_csv_path: /tmp/rsna.csv\n", encoding="utf-8"
    )
    playbook = tmp_path / "LoincRsnaRadiologyPlaybook.csv"
    playbook.write_text("LoincNumber\n", encoding="utf-8")
    shim = _make_python_shim(tmp_path)

    result = _run(
        "--mdt-dir",
        str(checkout),
        "--skip-llm",
        "--skip-guidelines",
        python_bin=str(shim),
        extra_env={
            "EDGE_MDT_CODING_CONFIG": str(prebuilt_yaml),
            "RSNA_PLAYBOOK_CSV": str(playbook),
        },
    )
    assert result.returncode == 0, result.stderr
    assert (
        f"Medical coding knowledge base config already configured: {prebuilt_yaml}" in result.stderr
    )
    assert "Building medical coding knowledge bases" not in result.stderr
    assert f"export EDGE_MDT_CODING_CONFIG={prebuilt_yaml}\n" in result.stderr


def test_missing_api_key_with_llm_coding_input_warns_and_skips(tmp_path: Path):
    checkout = tmp_path / "medical-data-toolkit"
    _make_mdt_checkout(checkout)
    mc_dir = checkout / "src/document_to_fhir/core/medical_coding"
    mc_dir.mkdir(parents=True)
    (mc_dir / "build_all_kbs.py").touch()
    loinc_csv = tmp_path / "Loinc.csv"
    loinc_csv.write_text("LOINC_NUM\n", encoding="utf-8")
    shim = _make_python_shim(tmp_path)

    result = _run(
        "--mdt-dir",
        str(checkout),
        "--skip-llm",
        "--skip-guidelines",
        python_bin=str(shim),
        extra_env={"LOINC_CSV": str(loinc_csv)},
    )
    assert result.returncode == 0, result.stderr
    assert "API_KEY is not set" in result.stderr
    assert "EDGE_MDT_CODING_CONFIG" not in result.stderr
    assert "==> Done." in result.stderr


def test_invokes_unified_build_all_kbs_when_deterministic_input_set(tmp_path: Path):
    checkout = tmp_path / "medical-data-toolkit"
    _make_mdt_checkout(checkout)
    pkg_dir = checkout / "src" / "document_to_fhir" / "core" / "medical_coding"
    pkg_dir.mkdir(parents=True)
    for rel in (
        "src/__init__.py",
        "src/document_to_fhir/__init__.py",
        "src/document_to_fhir/core/__init__.py",
        "src/document_to_fhir/core/medical_coding/__init__.py",
    ):
        (checkout / rel).touch()

    captured_argv = tmp_path / "argv.txt"
    coding_dir = tmp_path / "coding_out"
    (pkg_dir / "build_all_kbs.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        f"Path({str(captured_argv)!r}).write_text(' '.join(sys.argv[1:]), encoding='utf-8')\n"
        f"out = Path({str(coding_dir)!r})\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'coding_config.yaml').write_text("
        "'loinc_rsna_playbook_index_csv_path: /tmp/rsna.csv\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )

    playbook = tmp_path / "LoincRsnaRadiologyPlaybook.csv"
    playbook.write_text("LoincNumber\n", encoding="utf-8")

    shim = tmp_path / "python_shim"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-c" && "${2:-}" == *"pandas, yaml, tqdm"* ]]; then exit 0; fi\n'
        'if [[ "${1:-}" == "-" && -n "${MDT_DIR:-}" ]]; then exit 0; fi\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    result = _run(
        "--mdt-dir",
        str(checkout),
        "--skip-llm",
        "--skip-guidelines",
        python_bin=str(shim),
        extra_env={
            "EDGE_MDT_CODING_DIR": str(coding_dir),
            "RSNA_PLAYBOOK_CSV": str(playbook),
        },
    )
    assert result.returncode == 0, result.stderr
    argv_text = captured_argv.read_text(encoding="utf-8")
    assert f"--output_dir={coding_dir}" in argv_text
    assert "--skip_llm_without_api_key" in argv_text
    for flag in ("--max_rank=", "--workers=", "--batch_size=", "--max_attempts="):
        assert flag not in argv_text
    assert f"export EDGE_MDT_CODING_CONFIG={coding_dir / 'coding_config.yaml'}" in result.stderr


def test_forwards_llm_kb_tuning_env_vars_to_build_all_kbs(tmp_path: Path):
    checkout = tmp_path / "medical-data-toolkit"
    _make_mdt_checkout(checkout)
    pkg_dir = checkout / "src" / "document_to_fhir" / "core" / "medical_coding"
    pkg_dir.mkdir(parents=True)
    for rel in (
        "src/__init__.py",
        "src/document_to_fhir/__init__.py",
        "src/document_to_fhir/core/__init__.py",
        "src/document_to_fhir/core/medical_coding/__init__.py",
    ):
        (checkout / rel).touch()

    captured_argv = tmp_path / "argv.txt"
    coding_dir = tmp_path / "coding_out"
    (pkg_dir / "build_all_kbs.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        f"Path({str(captured_argv)!r}).write_text(' '.join(sys.argv[1:]), encoding='utf-8')\n"
        f"out = Path({str(coding_dir)!r})\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'coding_config.yaml').write_text("
        "'loinc_analaytes_index_csv_path: /tmp/a.csv\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )

    loinc_csv = tmp_path / "Loinc.csv"
    loinc_csv.write_text("LOINC_NUM\n", encoding="utf-8")

    shim = tmp_path / "python_shim"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-c" && "${2:-}" == *"pandas, yaml, tqdm"* ]]; then exit 0; fi\n'
        'if [[ "${1:-}" == "-" && -n "${MDT_DIR:-}" ]]; then exit 0; fi\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    result = _run(
        "--mdt-dir",
        str(checkout),
        "--skip-llm",
        "--skip-guidelines",
        python_bin=str(shim),
        extra_env={
            "EDGE_MDT_CODING_DIR": str(coding_dir),
            "LOINC_CSV": str(loinc_csv),
            "API_KEY": "fake-key",
            "MDT_KB_CLIENT_TYPE": "gemini",
            "MDT_KB_MODEL": "gemini-2.5-flash",
            "MDT_KB_MAX_RANK": "20000",
            "MDT_KB_WORKERS": "16",
            "MDT_KB_BATCH_SIZE": "10",
            "MDT_KB_MAX_ATTEMPTS": "100",
        },
    )
    assert result.returncode == 0, result.stderr
    argv_text = captured_argv.read_text(encoding="utf-8")
    for expected in (
        "--client_type=gemini",
        "--model_name=gemini-2.5-flash",
        "--max_rank=20000",
        "--workers=16",
        "--batch_size=10",
        "--max_attempts=100",
    ):
        assert expected in argv_text


def test_installs_kb_requirements_when_llm_client_dep_missing(tmp_path: Path):
    checkout = tmp_path / "medical-data-toolkit"
    _make_mdt_checkout(checkout)
    pkg_dir = checkout / "src" / "document_to_fhir" / "core" / "medical_coding"
    pkg_dir.mkdir(parents=True)
    for rel in (
        "src/__init__.py",
        "src/document_to_fhir/__init__.py",
        "src/document_to_fhir/core/__init__.py",
        "src/document_to_fhir/core/medical_coding/__init__.py",
    ):
        (checkout / rel).touch()
    kb_reqs = checkout / "requirements-kb.txt"
    kb_reqs.write_text("google-genai==1.73.1\n", encoding="utf-8")

    coding_dir = tmp_path / "coding_out"
    (pkg_dir / "build_all_kbs.py").write_text(
        "from pathlib import Path\n"
        f"out = Path({str(coding_dir)!r})\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'coding_config.yaml').write_text("
        "'loinc_analaytes_index_csv_path: /tmp/a.csv\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )

    loinc_csv = tmp_path / "Loinc.csv"
    loinc_csv.write_text("LOINC_NUM\n", encoding="utf-8")

    pip_log = tmp_path / "pip_calls.txt"
    shim = tmp_path / "python_shim"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-m" && "${2:-}" == "pip" ]]; then\n'
        "  shift 2\n"
        '  if [[ "${1:-}" == "--version" ]]; then exit 0; fi\n'
        f'  printf "%s\\n" "$*" >> "{pip_log}"\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "${1:-}" == "-" && -n "${MDT_DIR:-}" ]]; then exit 0; fi\n'
        'if [[ "${1:-}" == "-c" && "${2:-}" == *"google.genai"* ]]; then exit 1; fi\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    result = _run(
        "--mdt-dir",
        str(checkout),
        "--skip-llm",
        "--skip-guidelines",
        python_bin=str(shim),
        extra_env={
            "EDGE_MDT_CODING_DIR": str(coding_dir),
            "LOINC_CSV": str(loinc_csv),
            "API_KEY": "fake-key",
        },
    )
    assert result.returncode == 0, result.stderr
    assert f"-r {kb_reqs}" in pip_log.read_text(encoding="utf-8")


def test_litellm_kb_mode_runs_without_api_key_and_checks_litellm_deps(tmp_path: Path):
    checkout = tmp_path / "medical-data-toolkit"
    _make_mdt_checkout(checkout)
    pkg_dir = checkout / "src" / "document_to_fhir" / "core" / "medical_coding"
    pkg_dir.mkdir(parents=True)
    for d in (
        checkout / "src",
        checkout / "src" / "document_to_fhir",
        checkout / "src" / "document_to_fhir" / "core",
        pkg_dir,
    ):
        (d / "__init__.py").write_text("", encoding="utf-8")
    kb_reqs = checkout / "requirements-kb.txt"
    kb_reqs.write_text("litellm==1.0.0\ntenacity==9.0.0\n", encoding="utf-8")

    coding_dir = tmp_path / "coding_out"
    (pkg_dir / "build_all_kbs.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        f"out = Path({str(coding_dir)!r})\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'argv.txt').write_text(' '.join(sys.argv[1:]), encoding='utf-8')\n"
        "(out / 'coding_config.yaml').write_text("
        "'loinc_analaytes_index_csv_path: /tmp/a.csv\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )

    loinc_csv = tmp_path / "Loinc.csv"
    loinc_csv.write_text("LOINC_NUM\n", encoding="utf-8")

    pip_log = tmp_path / "pip_calls.txt"
    shim = tmp_path / "python_shim"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-m" && "${2:-}" == "pip" ]]; then\n'
        "  shift 2\n"
        '  if [[ "${1:-}" == "--version" ]]; then exit 0; fi\n'
        f'  printf "%s\\n" "$*" >> "{pip_log}"\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "${1:-}" == "-" && -n "${MDT_DIR:-}" ]]; then exit 0; fi\n'
        'if [[ "${1:-}" == "-c" && "${2:-}" == *"litellm, tenacity"* ]]; then exit 1; fi\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    result = _run(
        "--mdt-dir",
        str(checkout),
        "--skip-llm",
        "--skip-guidelines",
        python_bin=str(shim),
        extra_env={
            "EDGE_MDT_CODING_DIR": str(coding_dir),
            "LOINC_CSV": str(loinc_csv),
            "MDT_KB_CLIENT_TYPE": "LiteLLM",
        },
    )
    assert result.returncode == 0, result.stderr
    assert f"-r {kb_reqs}" in pip_log.read_text(encoding="utf-8")
    assert "--client_type=LiteLLM" in (coding_dir / "argv.txt").read_text(encoding="utf-8")
    assert f"export EDGE_MDT_CODING_CONFIG={coding_dir / 'coding_config.yaml'}\n" in result.stderr


def test_installs_core_requirements_when_mdt_imports_fail(tmp_path: Path):
    checkout = tmp_path / "medical-data-toolkit"
    reqs = _make_mdt_checkout(checkout)

    pip_log = tmp_path / "pip_calls.txt"
    shim = _make_python_shim(tmp_path, mdt_imports_ok=False, pip_log=pip_log)

    result = _run(
        "--mdt-dir",
        str(checkout),
        "--skip-llm",
        "--skip-guidelines",
        "--skip-coding-kbs",
        python_bin=str(shim),
    )
    assert result.returncode == 0, result.stderr
    calls = pip_log.read_text(encoding="utf-8")
    assert "google-fhir-core==0.11.0" in calls
    assert "google-fhir-r4==0.11.0" in calls
    assert f"-r {reqs}" in calls
    assert "WARNING:" not in result.stderr


def test_failing_pip_warns_and_continues_instead_of_exiting(tmp_path: Path):
    checkout = tmp_path / "medical-data-toolkit"
    _make_mdt_checkout(checkout)
    download_marker = tmp_path / "download_ran.txt"
    shim = tmp_path / "failing_pip_python"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-m" && "${2:-}" == "pip" ]]; then\n'
        '  if [[ "${3:-}" == "--version" ]]; then exit 0; fi\n'
        "  exit 1\n"
        "fi\n"
        'if [[ "${1:-}" == "-" && -n "${MDT_DIR:-}" ]]; then exit 1; fi\n'
        'if [[ "${1:-}" == "-" && -n "${MODEL_ACCESS_SKIP_LLM:-}" ]]; then exit 0; fi\n'
        'if [[ "${1:-}" == "-m" && "${2:-}" == "medgemma_edge" && "${3:-}" == "download" ]]; then\n'
        f'  printf "downloaded\\n" > "{download_marker}"\n'
        "  exit 0\n"
        "fi\n"
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    result = _run(
        "--mdt-dir",
        str(checkout),
        "--skip-guidelines",
        python_bin=str(shim),
    )
    assert result.returncode == 0, result.stderr
    assert "WARNING:" in result.stderr
    assert "Python 3.11+" in result.stderr
    assert download_marker.read_text(encoding="utf-8").strip() == "downloaded"


def test_existing_git_checkout_refreshes_sparse_paths_when_requirements_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    checkout = tmp_path / "medical-data-toolkit"
    (checkout / "src" / "document_to_fhir" / "common").mkdir(parents=True)
    (checkout / "src" / "document_to_fhir" / "common" / "llm_client.py").write_text(
        "", encoding="utf-8"
    )
    (checkout / ".git").mkdir()

    git_log = tmp_path / "git_args.txt"
    refresh_git = (
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{git_log}"\n'
        'if [ "$1" = "-C" ] && [ "$3" = "sparse-checkout" ]; then\n'
        '  printf "pydantic==2.0.0\\n" > "$2/requirements-core.txt"\n'
        "fi\n"
    )
    _put_on_path(monkeypatch, tmp_path / "bin", git=refresh_git)
    shim = _make_python_shim(tmp_path)

    result = _run(
        "--mdt-dir",
        str(checkout),
        "--skip-llm",
        "--skip-guidelines",
        python_bin=str(shim),
    )
    assert result.returncode == 0, result.stderr
    logged = git_log.read_text(encoding="utf-8")
    assert "sparse-checkout set --no-cone" in logged
    assert "/requirements-core.txt" in logged


# Stands in for git: `git clone ... DIR` creates the layout install.sh checks for.
_FAKE_GIT = """#!/bin/sh
if [ "$1" = clone ]; then
  for last; do :; done
  mkdir -p "$last/src/document_to_fhir/common"
  : > "$last/src/document_to_fhir/common/llm_client.py"
  printf 'pydantic==2.0.0\\n' > "$last/requirements-core.txt"
fi
"""


def _put_on_path(monkeypatch: pytest.MonkeyPatch, directory: Path, **commands: str) -> None:
    """Write each ``name=script`` as an executable in ``directory`` and put it first on PATH."""
    directory.mkdir()
    for name, script in commands.items():
        command = directory / name
        command.write_text(script, encoding="utf-8")
        command.chmod(0o755)
    monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")


def test_mdt_repo_url_env_override_is_passed_to_git_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Overriding MDT_REPO_URL alone clones that repo's default branch without --branch."""
    git_log = tmp_path / "git_args.txt"
    recording_git = (
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{git_log}"\n'
        'if [ "$1" = clone ]; then\n'
        "  for last; do :; done\n"
        '  mkdir -p "$last/src/document_to_fhir/common"\n'
        '  : > "$last/src/document_to_fhir/common/llm_client.py"\n'
        '  printf "pydantic==2.0.0\\n" > "$last/requirements-core.txt"\n'
        "fi\n"
    )
    _put_on_path(monkeypatch, tmp_path / "bin", git=recording_git)
    shim = _make_python_shim(tmp_path)
    target = tmp_path / "toolkit"
    custom_url = "https://example.invalid/custom/medical-data-toolkit.git"
    result = _run(
        "--mdt-dir",
        str(target),
        "--skip-llm",
        "--skip-guidelines",
        extra_env={"MDT_REPO_URL": custom_url},
        python_bin=str(shim),
    )
    assert result.returncode == 0, result.stderr
    logged = git_log.read_text(encoding="utf-8")
    assert custom_url in logged
    assert "--branch" not in logged


def test_default_mdt_clone_pins_v2_0_0_tag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Default GitHub clones pin to the v2.0.0 release tag when MDT_REPO_REF is unset."""
    git_log = tmp_path / "git_args.txt"
    recording_git = (
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{git_log}"\n'
        'if [ "$1" = clone ]; then\n'
        "  for last; do :; done\n"
        '  mkdir -p "$last/src/document_to_fhir/common"\n'
        '  : > "$last/src/document_to_fhir/common/llm_client.py"\n'
        '  printf "pydantic==2.0.0\\n" > "$last/requirements-core.txt"\n'
        "fi\n"
    )
    _put_on_path(monkeypatch, tmp_path / "bin", git=recording_git)
    shim = _make_python_shim(tmp_path)
    target = tmp_path / "toolkit"
    result = _run(
        "--mdt-dir",
        str(target),
        "--skip-llm",
        "--skip-guidelines",
        python_bin=str(shim),
    )
    assert result.returncode == 0, result.stderr
    logged = git_log.read_text(encoding="utf-8")
    assert "https://github.com/Google-Health/medical-data-toolkit.git" in logged
    assert "--branch v2.0.0" in logged


def test_mdt_repo_ref_env_override_is_passed_to_git_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Explicit MDT_REPO_REF passes --branch even when MDT_REPO_URL is overridden."""
    git_log = tmp_path / "git_args.txt"
    recording_git = (
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{git_log}"\n'
        'if [ "$1" = clone ]; then\n'
        "  for last; do :; done\n"
        '  mkdir -p "$last/src/document_to_fhir/common"\n'
        '  : > "$last/src/document_to_fhir/common/llm_client.py"\n'
        '  printf "pydantic==2.0.0\\n" > "$last/requirements-core.txt"\n'
        "fi\n"
    )
    _put_on_path(monkeypatch, tmp_path / "bin", git=recording_git)
    shim = _make_python_shim(tmp_path)
    target = tmp_path / "toolkit"
    custom_url = "https://example.invalid/custom/medical-data-toolkit.git"
    result = _run(
        "--mdt-dir",
        str(target),
        "--skip-llm",
        "--skip-guidelines",
        extra_env={"MDT_REPO_URL": custom_url, "MDT_REPO_REF": "v2.1.0"},
        python_bin=str(shim),
    )
    assert result.returncode == 0, result.stderr
    logged = git_log.read_text(encoding="utf-8")
    assert custom_url in logged
    assert "--branch v2.1.0" in logged


def test_trailing_slash_on_mdt_dir_is_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _put_on_path(monkeypatch, tmp_path / "bin", git=_FAKE_GIT)
    shim = _make_python_shim(tmp_path)
    target = tmp_path / "toolkit"
    result = _run(
        "--mdt-dir",
        f"{target}//",
        "--skip-llm",
        "--skip-guidelines",
        "--skip-coding-kbs",
        python_bin=str(shim),
    )
    assert result.returncode == 0, result.stderr
    assert (target / "src" / "document_to_fhir").is_dir()
    assert f"export EDGE_MDT_PATH={target}\n" in result.stderr
    assert not list(tmp_path.glob(".medical-data-toolkit.*"))


def test_failed_move_leaves_no_temporary_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _put_on_path(monkeypatch, tmp_path / "bin", git=_FAKE_GIT, mv="#!/bin/sh\nexit 1\n")
    shim = _make_python_shim(tmp_path)
    target = tmp_path / "toolkit"
    result = _run(
        "--mdt-dir",
        str(target),
        "--skip-llm",
        "--skip-guidelines",
        "--skip-coding-kbs",
        python_bin=str(shim),
    )
    assert result.returncode != 0
    assert not target.exists()
    assert not list(tmp_path.glob(".medical-data-toolkit.*"))


def test_auto_installs_medgemma_edge_in_venv(tmp_path: Path):
    pip_log = tmp_path / "pip_calls.txt"
    shim = tmp_path / "python_shim"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-m" && "${2:-}" == "pip" ]]; then\n'
        "  shift 2\n"
        '  if [[ "${1:-}" == "--version" ]]; then exit 0; fi\n'
        f'  printf "%s\\n" "$*" >> "{pip_log}"\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "${1:-}" == "-c" && "${2:-}" == "import medgemma_edge" ]]; then\n'
        f'  if [[ -f "{pip_log}" ]]; then exit 0; fi\n'
        "  exit 1\n"
        "fi\n"
        'if [[ "${1:-}" == "-c" && "${2:-}" == *"sys.base_prefix"* ]]; then exit 0; fi\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    result = _run(
        "--skip-mdt",
        "--skip-llm",
        "--skip-guidelines",
        "--skip-coding-kbs",
        python_bin=str(shim),
    )
    assert result.returncode == 0, result.stderr
    assert "install -e ." in pip_log.read_text(encoding="utf-8")

    # Without --skip-guidelines, requests .[guidelines-build] when docling/chonkie are missing.
    pip_log_guides = tmp_path / "pip_calls_guides.txt"
    shim_guides = tmp_path / "python_shim_guides"
    shim_guides.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-m" && "${2:-}" == "pip" ]]; then\n'
        "  shift 2\n"
        '  if [[ "${1:-}" == "--version" ]]; then exit 0; fi\n'
        f'  printf "%s\\n" "$*" >> "{pip_log_guides}"\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "${1:-}" == "-c" && "${2:-}" == *"import docling"* ]]; then exit 1; fi\n'
        'if [[ "${1:-}" == "-c" && "${2:-}" == *"sys.base_prefix"* ]]; then exit 0; fi\n'
        'if [[ "${1:-}" == "scripts/build_guideline_index.py" ]]; then exit 0; fi\n'
        'if [[ "${1:-}" == "-" ]]; then exit 0; fi\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    shim_guides.chmod(0o755)

    result_guides = _run(
        "--skip-mdt",
        "--skip-llm",
        "--skip-coding-kbs",
        python_bin=str(shim_guides),
    )
    assert result_guides.returncode == 0, result_guides.stderr
    assert "install -e .[guidelines-build]" in pip_log_guides.read_text(encoding="utf-8")


def test_refuses_auto_install_outside_venv(tmp_path: Path):
    shim = tmp_path / "python_shim"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-c" && "${2:-}" == "import medgemma_edge" ]]; then exit 1; fi\n'
        'if [[ "${1:-}" == "-c" && "${2:-}" == *"sys.base_prefix"* ]]; then exit 1; fi\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    result = _run(
        "--skip-mdt",
        "--skip-llm",
        "--skip-guidelines",
        "--skip-coding-kbs",
        python_bin=str(shim),
    )
    assert result.returncode == 1
    assert "not a virtual environment" in result.stderr


def test_skipping_everything_does_nothing():
    result = _run("--skip-mdt", "--skip-llm", "--skip-guidelines", "--skip-coding-kbs")
    assert result.returncode == 0, result.stderr
    assert "EDGE_MDT_PATH" not in result.stderr
    assert "EDGE_MDT_CODING_CONFIG" not in result.stderr


# Stands in for huggingface_hub in the model access check; FAKE_HF_* variables script it.
_FAKE_HF_INIT = textwrap.dedent("""\
    import os

    from huggingface_hub.errors import (
        EntryNotFoundError,
        GatedRepoError,
        HfHubHTTPError,
        RepositoryNotFoundError,
    )


    class _Response:
        def __init__(self, status_code):
            self.status_code = status_code


    def _error(error_type, status_code, message):
        error = error_type(message)
        error.response = _Response(status_code)
        error.server_message = message
        return error


    def get_token():
        return os.environ.get("FAKE_HF_TOKEN") or None


    def hf_hub_url(repo_id, filename):
        return f"{repo_id}/{filename}"


    def try_to_load_from_cache(repo_id, filename):
        if repo_id in os.environ.get("FAKE_HF_CACHED", "").split(","):
            return f"/cache/{filename}"
        return None


    def get_hf_file_metadata(url):
        with open(os.environ["FAKE_HF_LOG"], "a", encoding="utf-8") as log:
            log.write(url + "\\n")
        mode = os.environ.get("FAKE_HF_MODE", "ok")
        if mode == "unauthorized":
            raise _error(RepositoryNotFoundError, 401, "Invalid username or password.")
        if mode == "gated":
            raise _error(GatedRepoError, 403, "Access to this model is restricted.")
        if mode == "no_file":
            raise _error(EntryNotFoundError, 404, "Entry not found")
        if mode == "server_error":
            raise _error(HfHubHTTPError, 503, "Service unavailable")
        if mode == "offline":
            raise OSError("Network is unreachable")
        return object()
""")

_FAKE_HF_ERRORS = textwrap.dedent("""\
    class HfHubHTTPError(Exception):
        pass


    class RepositoryNotFoundError(HfHubHTTPError):
        pass


    class GatedRepoError(RepositoryNotFoundError):
        pass


    class EntryNotFoundError(Exception):
        pass
""")


def _run_model_access(
    tmp_path: Path,
    *args: str,
    mode: str = "ok",
    docling_installed: bool = True,
    extra_env: Mapping[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], list[str], str, bool]:
    """Run install.sh with a scripted huggingface_hub and no real pip, download or build.

    Args:
        tmp_path: Directory for the stand-in package, the Python shim and their logs.
        *args: Extra install.sh options, after ``--skip-mdt --skip-coding-kbs``.
        mode: How the stand-in Hugging Face answers a file lookup (``FAKE_HF_MODE``).
        docling_installed: Whether the guideline-index build packages appear installed.
        extra_env: Environment variables that override the defaults set here.

    Returns:
        The completed process, the files the access check asked Hugging Face about, the
        logged pip arguments, and whether the download/build step ran.
    """
    fake_hub = tmp_path / "fake_site" / "huggingface_hub"
    fake_hub.mkdir(parents=True)
    (fake_hub / "__init__.py").write_text(_FAKE_HF_INIT, encoding="utf-8")
    (fake_hub / "errors.py").write_text(_FAKE_HF_ERRORS, encoding="utf-8")
    hub_log = tmp_path / "hub_calls.txt"
    pip_log = tmp_path / "pip_calls.txt"
    download_marker = tmp_path / "download_ran.txt"
    shim = tmp_path / "model_access_python"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-m" && "${2:-}" == "pip" ]]; then\n'
        "  shift 2\n"
        '  if [[ "${1:-}" == "--version" ]]; then exit 0; fi\n'
        f'  printf "%s\\n" "$*" >> "{pip_log}"\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "${1:-}" == "-c" && "${2:-}" == *"import docling"* ]]; then\n'
        f"  exit {0 if docling_installed else 1}\n"
        "fi\n"
        'if [[ "${1:-}" == "-c" && "${2:-}" == *"sys.base_prefix"* ]]; then exit 0; fi\n'
        'if [[ "${1:-}" == "-m" && "${2:-}" == "medgemma_edge" && "${3:-}" == "download" ]] ||\n'
        '  [[ "${1:-}" == "scripts/build_guideline_index.py" ]]; then\n'
        f'  printf "ran\\n" > "{download_marker}"\n'
        "  exit 0\n"
        "fi\n"
        # Other inline scripts (the guideline index check) pass; only the model
        # access check, marked by MODEL_ACCESS_SKIP_LLM, runs for real.
        'if [[ "${1:-}" == "-" && -z "${MODEL_ACCESS_SKIP_LLM:-}" ]]; then exit 0; fi\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    env = {
        "PYTHONPATH": f"{fake_hub.parent}{os.pathsep}{REPO_ROOT / 'src'}",
        "FAKE_HF_MODE": mode,
        "FAKE_HF_LOG": str(hub_log),
        "FAKE_HF_TOKEN": "",
        "FAKE_HF_CACHED": "",
        "EDGE_MODEL_REPO": "example/llm",
        "EDGE_MODEL_FILE": "llm.litertlm",
        "EDGE_MODEL_PATH": "",
        "EDGE_EMBED_MODEL_REPO": "example/embedder",
        "EDGE_EMBED_MODEL_FILE": "embedder.litertlm",
        "EDGE_EMBED_MODEL_PATH": "",
        **(extra_env or {}),
    }
    result = _run("--skip-mdt", "--skip-coding-kbs", *args, extra_env=env, python_bin=str(shim))
    asked = hub_log.read_text(encoding="utf-8").split() if hub_log.exists() else []
    pip_calls = pip_log.read_text(encoding="utf-8") if pip_log.exists() else ""
    return result, asked, pip_calls, download_marker.exists()


def test_unreachable_model_stops_before_the_guideline_build_install(tmp_path: Path):
    result, asked, pip_calls, downloaded = _run_model_access(
        tmp_path, mode="unauthorized", docling_installed=False
    )
    assert result.returncode == 1
    assert asked == ["example/llm/llm.litertlm"]
    assert "Cannot access the LLM repository example/llm" in result.stderr
    assert "HTTP 401: Invalid username or password." in result.stderr
    assert "No Hugging Face access token is configured." in result.stderr
    assert "EDGE_MODEL_REPO" in result.stderr
    assert "export HF_TOKEN=<token>" in result.stderr
    assert "guidelines-build" not in pip_calls
    assert not downloaded


@pytest.mark.parametrize(
    ("mode", "token", "expected"),
    [
        ("unauthorized", "hf_set", "Hugging Face did not accept it"),
        ("gated", "", "The LLM repository example/llm is gated"),
        ("no_file", "", "has no file named llm.litertlm"),
    ],
)
def test_model_access_failures_name_the_cause(tmp_path: Path, mode: str, token: str, expected: str):
    result, _, _, downloaded = _run_model_access(
        tmp_path, "--skip-guidelines", mode=mode, extra_env={"FAKE_HF_TOKEN": token}
    )
    assert result.returncode == 1
    assert expected in result.stderr
    assert "hf_set" not in result.stderr
    assert not downloaded


@pytest.mark.parametrize("mode", ["ok", "server_error", "offline"])
def test_reachable_or_uncheckable_models_do_not_stop_the_install(tmp_path: Path, mode: str):
    result, asked, _, downloaded = _run_model_access(tmp_path, "--skip-guidelines", mode=mode)
    assert result.returncode == 0, result.stderr
    assert asked == ["example/llm/llm.litertlm", "example/embedder/embedder.litertlm"]
    assert ("WARNING: could not check example/llm/llm.litertlm" in result.stderr) == (mode != "ok")
    assert downloaded


@pytest.mark.parametrize(
    ("args", "extra_env"),
    [
        (["--skip-llm"], {}),
        (["--skip-guidelines"], {"FAKE_HF_CACHED": "example/llm"}),
        (["--skip-guidelines"], {"EDGE_MODEL_PATH": "/models/llm.litertlm"}),
    ],
)
def test_model_access_check_covers_only_files_this_run_downloads(
    tmp_path: Path, args: list[str], extra_env: dict[str, str]
):
    result, asked, _, _ = _run_model_access(tmp_path, *args, extra_env=extra_env)
    assert result.returncode == 0, result.stderr
    assert asked == ["example/embedder/embedder.litertlm"]


def test_broken_pip_explains_how_to_repair_it(tmp_path: Path):
    shim = tmp_path / "broken_pip_python"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "-m" && "${2:-}" == "pip" ]]; then\n'
        '  echo "No module named pip" >&2\n'
        "  exit 1\n"
        "fi\n"
        'if [[ "${1:-}" == "-c" && "${2:-}" == "import medgemma_edge" ]]; then exit 1; fi\n'
        'if [[ "${1:-}" == "-c" && "${2:-}" == *"sys.base_prefix"* ]]; then exit 0; fi\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    result = _run(
        "--skip-mdt",
        "--skip-llm",
        "--skip-guidelines",
        "--skip-coding-kbs",
        extra_env={"VIRTUAL_ENV": "/work/venv"},
        python_bin=str(shim),
    )
    assert result.returncode == 1
    assert "-m pip' does not work" in result.stderr
    assert "pip reported: No module named pip" in result.stderr
    assert "python3 -m venv --clear /work/venv" in result.stderr
    assert "-m ensurepip --upgrade" in result.stderr
