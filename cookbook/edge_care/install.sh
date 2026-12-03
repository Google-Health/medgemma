#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Installs what `pip install` does not bring. Run it after pip, from any directory.

set -euo pipefail

DEFAULT_MDT_REPO_URL="https://github.com/Google-Health/medical-data-toolkit.git"
MDT_REPO_URL="${MDT_REPO_URL:-${DEFAULT_MDT_REPO_URL}}"
# Pin the default GitHub repo to a release tag for reproducible installs; leave custom
# MDT_REPO_URL overrides on their default branch unless MDT_REPO_REF is explicitly set.
if [[ -z "${MDT_REPO_REF+x}" ]]; then
  if [[ "${MDT_REPO_URL}" == "${DEFAULT_MDT_REPO_URL}" ]]; then
    MDT_REPO_REF="v2.0.0"
  else
    MDT_REPO_REF=""
  fi
fi
MDT_SPARSE_PATHS=(
  "/src/__init__.py"
  "/src/document_to_fhir/"
  "/requirements-core.txt"
  "/requirements-kb.txt"
  "/LICENSE"
  "/*_ip_notices.md" # The toolkit's third-party IP notices file.
)

usage() {
  cat <<'EOF'
Usage: ./install.sh [options]

Installs medgemma_edge and the parts pip does not bring:
  0. medgemma_edge itself (`pip install -e .`), a check that the model files can be reached on
     Hugging Face, then the guideline-index build packages
     (`pip install -e ".[guidelines-build]"`, not with `--skip-guidelines`), into the active
     virtual environment if not yet installed
  1. a sparse checkout of Google-Health/medical-data-toolkit (src/document_to_fhir plus
     requirements-core.txt / requirements-kb.txt and license files), plus MDT runtime packages
  2. the LLM and embedder model bundles (4.69 GB + 165 MB, into the Hugging Face cache)
  3. the guideline SQLite index (downloads the handbook PDF and indexes it locally)
  4. optional LOINC / SNOMED medical coding knowledge bases via MDT's unified builder
     (`build_all_kbs`), emitted as coding_config.yaml for EDGE_MDT_CODING_CONFIG

Activate a virtual environment first, then run `./install.sh`. Steps that are already done are
skipped, so re-running is safe.

Options:
  --mdt-dir DIR       where to clone the Medical Data Toolkit
                      (default: $EDGE_MDT_PATH, else ~/medical-data-toolkit)
  --skip-mdt          do not clone or install the Medical Data Toolkit
  --skip-llm          do not download the 4.69 GB LLM bundle
  --skip-guidelines   do not build the guideline SQLite index
  --skip-coding-kbs   do not build the MDT LOINC / SNOMED medical coding knowledge bases
  -h, --help          show this help

Environment:
  PYTHON              Python interpreter to use (default: python, else python3)
  MDT_REPO_URL        optional git URL override for the Medical Data Toolkit repository
  MDT_REPO_REF        optional git tag/branch override for the Medical Data Toolkit repository
  EDGE_*              the same settings as medgemma_edge (see .env.example)
  EDGE_MDT_CODING_DIR where to build coding KBs (default: ~/.cache/medgemma_edge/mdt_coding)
  API_KEY             LLM API key (or GEMINI_API_KEY) for Lab LOINC and SNOMED Vaccine KBs
  LOINC_CSV           path to Loinc.csv for Lab LOINC KB
  LOINC_ZIP           path to manually downloaded LOINC release ZIP (Lab + Radiology LOINC)
  RSNA_PLAYBOOK_CSV   path to LoincRsnaRadiologyPlaybook.csv for Radiology LOINC KB
  SNOMED_DRUG_DIR     directory of 6 SNOMED-CT Drug Master .txt files
  SNOMED_VACCINE_CSV  CSV of SNOMED vaccine codes and terms
  MDT_KB_CLIENT_TYPE   LLM client type for build_all_kbs (default: gemma)
  MDT_KB_MODEL         LLM model name for build_all_kbs (default: gemma-4-26b-a4b-it)
  MDT_KB_MAX_RANK      max LOINC COMMON_TEST_RANK for Lab LOINC KB (default: 2000; e.g. 20000)
  MDT_KB_WORKERS       parallel worker threads for Lab LOINC LLM builders (default: 10)
  MDT_KB_BATCH_SIZE    LOINC rows per LLM request in Lab Analyte KB builder (default: 5)
  MDT_KB_MAX_ATTEMPTS  max LLM retry attempts per batch/stage (default: 4; recommended: 100
                       for 20K LOINC builds so transient errors leave zero LOINC rows failed)
EOF
}

log() { printf '==> %s\n' "$*" >&2; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

mdt_dir=""
skip_mdt=0
skip_llm=0
skip_guidelines=0
skip_coding_kbs=0
coding_config=""

while (($#)); do
  case "$1" in
    --mdt-dir)
      (($# >= 2)) || { usage >&2; exit 2; }
      mdt_dir="$2"
      shift 2
      ;;
    --mdt-dir=*)
      mdt_dir="${1#*=}"
      shift
      ;;
    --skip-mdt)
      skip_mdt=1
      shift
      ;;
    --skip-llm)
      skip_llm=1
      shift
      ;;
    --skip-guidelines)
      skip_guidelines=1
      shift
      ;;
    --skip-coding-kbs)
      skip_coding_kbs=1
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\n\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

# A relative --mdt-dir is relative to where the user ran the script.
if [[ -n "${mdt_dir}" && "${mdt_dir}" != /* && "${mdt_dir}" != "~"* ]]; then
  mdt_dir="${PWD}/${mdt_dir}"
fi

# The data/ paths and the optional .env file are resolved relative to this folder.
cd "$(dirname "${BASH_SOURCE[0]}")"

python_bin="${PYTHON:-}"
if [[ -z "${python_bin}" ]]; then
  if command -v python >/dev/null 2>&1; then
    python_bin=python
  else
    python_bin=python3
  fi
fi
command -v "${python_bin}" >/dev/null 2>&1 || die "Python interpreter '${python_bin}' not found."

is_in_venv() {
  "${python_bin}" -c \
    'import os, sys; sys.exit(0 if (sys.prefix != sys.base_prefix or os.environ.get("CONDA_PREFIX")) else 1)'
}

# Stops with what pip reported and how to repair it when `python -m pip` does not work.
require_pip() {
  local what="$1"
  local pip_error
  if pip_error="$("${python_bin}" -m pip --version 2>&1)"; then
    return 0
  fi
  local venv_dir="${VIRTUAL_ENV:-<venv-dir>}"
  die "'${python_bin} -m pip' does not work, so ${what} cannot be installed.
  Interpreter: $(command -v "${python_bin}")
  pip reported: ${pip_error##*$'\n'}
  Fix it with one of these, then re-run ./install.sh:
    1. Recreate the virtual environment from scratch. A venv created over a directory that
       already existed (an old or partly deleted venv) keeps its broken packages:
         deactivate
         python3 -m venv --clear ${venv_dir}
         source ${venv_dir}/bin/activate
    2. Install pip into this environment:
         ${python_bin} -m ensurepip --upgrade
       If ensurepip is missing (Debian/Ubuntu), first run: sudo apt install python3-venv"
}

# Installs `pip install -e SPEC` into the active virtual environment.
pip_install_editable() {
  local install_spec="$1"
  if ! is_in_venv; then
    die "medgemma_edge (${install_spec}) is not installed for '${python_bin}', and '${python_bin}' is not a virtual environment.
  Activate a venv and re-run ./install.sh (or run: pip install -e \"${install_spec}\")."
  fi
  require_pip "${install_spec}"
  log "Installing medgemma_edge (${install_spec}) into the active environment"
  "${python_bin}" -m pip install -e "${install_spec}"
}

# Stops before the large installs and downloads when a model file that this run would download
# cannot be reached on Hugging Face (wrong name, gated or private repository, missing or
# rejected access token). Files already in the Hugging Face cache are not checked again.
check_model_access() {
  if ((skip_llm && skip_guidelines)); then
    return 0
  fi
  log "Checking access to the model files on Hugging Face"
  MODEL_ACCESS_SKIP_LLM="${skip_llm}" "${python_bin}" - <<'EOF'
import os
import sys

from huggingface_hub import get_hf_file_metadata, get_token, hf_hub_url, try_to_load_from_cache
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)

from medgemma_edge.config import Settings

settings = Settings.from_env()
targets = []
if os.environ["MODEL_ACCESS_SKIP_LLM"] != "1" and not settings.model_path:
    targets.append(("LLM", settings.model_repo, settings.model_file, "EDGE_MODEL"))
if not settings.embed_model_path:
    targets.append(
        ("embedder", settings.embed_model_repo, settings.embed_model_file, "EDGE_EMBED_MODEL")
    )


def answer(error):
    """Returns what Hugging Face replied, for the error message."""
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    message = (getattr(error, "server_message", None) or "").strip()
    reply = f"HTTP {status}" if status else type(error).__name__
    return f"{reply}: {message}" if message else reply


def token_steps(repo):
    """Returns the part of an error message that says how to get access to `repo`.

    The first line states whether an access token is configured at all, so the reader knows
    whether to replace a token that Hugging Face rejected or to create a first one. The
    numbered steps after it are the same in both cases: accept the terms on the repository
    page, create a token, and give that token to this shell.

    Args:
        repo: Hugging Face repository ID; links to the page where the terms are accepted.

    Returns:
        Indented text without a trailing newline, to append to an "ERROR:" message.
    """
    if get_token():
        state = (
            "An access token is configured, but Hugging Face did not accept it for this\n"
            "  repository: it may be expired or revoked, or belong to an account without access."
        )
    else:
        state = "No Hugging Face access token is configured."
    return f"""  {state}
  To fix it:
    1. Sign in to an account that can see this page, and accept the terms there if it asks:
       https://huggingface.co/{repo}
    2. Create an access token for that account (read access is enough):
       https://huggingface.co/settings/tokens
    3. Give the token to this shell with either of:
         hf auth login
         export HF_TOKEN=<token>
       An HF_TOKEN in the environment takes precedence over a stored login, so replace or
       unset an old value.
  Then re-run ./install.sh."""


def fail(text):
    print(f"ERROR: {text}", file=sys.stderr)
    sys.exit(1)


for label, repo, filename, env_prefix in targets:
    if isinstance(try_to_load_from_cache(repo, filename), str):
        print(f"    ok {repo}/{filename} (already downloaded)", file=sys.stderr)
        continue
    local_file_hint = (
        f"  To use a file you already have instead, set {env_prefix}_PATH=/path/to/{filename}."
    )
    try:
        get_hf_file_metadata(hf_hub_url(repo, filename))
    except GatedRepoError as e:
        fail(
            f"The {label} repository {repo} is gated and this run has no access to it.\n"
            f"  Hugging Face answered {answer(e)}\n{token_steps(repo)}\n{local_file_hint}"
        )
    except RepositoryNotFoundError as e:
        fail(
            f"Cannot access the {label} repository {repo} on Hugging Face.\n"
            f"  Hugging Face answered {answer(e)}\n"
            "  It answers this way when the repository name is wrong, and also when the\n"
            "  repository is private or gated and the request carries no valid access token.\n"
            f"  Check the name ({env_prefix}_REPO in the environment or .env) first.\n"
            f"{token_steps(repo)}\n{local_file_hint}"
        )
    except EntryNotFoundError as e:
        fail(
            f"The {label} repository {repo} has no file named {filename}.\n"
            f"  Hugging Face answered {answer(e)}\n"
            f"  Check {env_prefix}_FILE (in the environment or .env) against the files listed on\n"
            f"  https://huggingface.co/{repo}/tree/main, then re-run ./install.sh."
        )
    except HfHubHTTPError as e:
        # Not an access problem (rate limit, server error): the download step reports it.
        print(f"WARNING: could not check {repo}/{filename}: {answer(e)}", file=sys.stderr)
    except Exception as e:  # noqa: BLE001 - e.g. no network; the download step reports it.
        print(
            f"WARNING: could not check {repo}/{filename}: {type(e).__name__}: {e}",
            file=sys.stderr,
        )
    else:
        print(f"    ok {repo}/{filename}", file=sys.stderr)
EOF
}

# Installs the small core package first, so the model access check runs before the
# guideline-index build dependencies (docling and what it brings) are downloaded.
ensure_medgemma_edge_installed() {
  if ! "${python_bin}" -c 'import medgemma_edge' 2>/dev/null; then
    pip_install_editable "."
  fi
  check_model_access
  if ((!skip_guidelines)) && ! "${python_bin}" -c 'import docling, chonkie, pypdf' 2>/dev/null; then
    pip_install_editable ".[guidelines-build]"
  fi
}
ensure_medgemma_edge_installed

if [[ -z "${mdt_dir}" ]]; then
  # Ask medgemma_edge so EDGE_MDT_PATH from the environment or .env is honoured.
  mdt_dir="$("${python_bin}" -c \
    'from medgemma_edge.config import Settings; print(Settings.from_env().mdt_path or "")')"
fi
mdt_dir="${mdt_dir:-${HOME}/medical-data-toolkit}"
mdt_dir="${mdt_dir/#\~/${HOME}}"
# Some `mv` implementations refuse a destination that ends in a slash and does not exist.
while [[ "${mdt_dir}" == */ && "${mdt_dir}" != "/" ]]; do
  mdt_dir="${mdt_dir%/}"
done

# --- 1. Medical Data Toolkit checkout & core deps ------------------------------------------

# Clones only what `medgemma_edge mdt` imports (the document_to_fhir package and the licence
# files), not the toolkit's REST server and Docker setup. Clones into a temporary sibling
# directory first, so a failed clone avoids leaving a partial checkout at ${mdt_dir}. The EXIT trap removes
# that temporary directory however the script stops (a failed clone, a failed move, Ctrl-C).
clone_tmp_dir=""
remove_clone_tmp_dir() {
  if [[ -n "${clone_tmp_dir}" ]]; then
    rm -rf "${clone_tmp_dir}"
  fi
}
trap remove_clone_tmp_dir EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

check_mdt_imports() {
  MDT_DIR="${mdt_dir}" "${python_bin}" - <<'EOF'
import dataclasses
import os
import sys

from medgemma_edge.config import Settings
from medgemma_edge.mdt import MdtUnavailableError, load_mdt

try:
    load_mdt(dataclasses.replace(Settings.from_env(), mdt_path=os.environ["MDT_DIR"]))
except MdtUnavailableError as exc:
    print(f"    {type(exc.__cause__).__name__}: {exc.__cause__}", file=sys.stderr)
    sys.exit(1)
EOF
}

clone_mdt() {
  local parent
  parent="$(dirname "${mdt_dir}")"
  mkdir -p "${parent}"
  clone_tmp_dir="$(mktemp -d "${parent}/.medical-data-toolkit.XXXXXX")"
  local -a clone_args=(--depth 1 --filter=blob:none --sparse)
  if [[ -n "${MDT_REPO_REF}" ]]; then
    clone_args+=(--branch "${MDT_REPO_REF}")
  fi
  if git clone "${clone_args[@]}" "${MDT_REPO_URL}" "${clone_tmp_dir}" &&
    git -C "${clone_tmp_dir}" sparse-checkout set --no-cone \
      "${MDT_SPARSE_PATHS[@]}" &&
    [[ -d "${clone_tmp_dir}/src/document_to_fhir" ]]; then
    if [[ -d "${mdt_dir}" ]]; then
      rmdir "${mdt_dir}" # Empty: checked by the caller.
    fi
    mv "${clone_tmp_dir}" "${mdt_dir}"
    clone_tmp_dir="" # Moved into place; no temporary directory remains to remove.
    chmod "$(umask -S)" "${mdt_dir}" # mktemp made it private; use the normal permissions.
  else
    local ref_note=""
    if [[ -n "${MDT_REPO_REF}" ]]; then
      ref_note="ref: ${MDT_REPO_REF}; "
    fi
    die "Could not clone ${MDT_REPO_URL} (${ref_note}sparse checkouts need git 2.25 or newer)."
  fi
}

install_mdt() {
  if [[ -d "${mdt_dir}/src/document_to_fhir" ]]; then
    log "Medical Data Toolkit already present: ${mdt_dir}"
  elif [[ -e "${mdt_dir}" && -n "$(ls -A "${mdt_dir}" 2>/dev/null)" ]]; then
    die "${mdt_dir} exists but is not a Medical Data Toolkit checkout.
  Move it away, or pass --mdt-dir DIR."
  elif [[ -e "${mdt_dir}" && ! -d "${mdt_dir}" ]]; then
    die "${mdt_dir} exists and is not a directory. Pass --mdt-dir DIR."
  else
    command -v git >/dev/null 2>&1 || die "git is required to clone the Medical Data Toolkit."
    if [[ -n "${MDT_REPO_REF}" ]]; then
      log "Cloning the Medical Data Toolkit (${MDT_REPO_REF}, src/document_to_fhir) into ${mdt_dir}"
    else
      log "Cloning the Medical Data Toolkit (src/document_to_fhir) into ${mdt_dir}"
    fi
    clone_mdt
  fi

  local llm_client_py="${mdt_dir}/src/document_to_fhir/common/llm_client.py"
  local core_reqs="${mdt_dir}/requirements-core.txt"
  if [[ (! -f "${llm_client_py}" || ! -f "${core_reqs}") && -d "${mdt_dir}/.git" ]] &&
    command -v git >/dev/null 2>&1; then
    log "Refreshing sparse-checkout paths in ${mdt_dir}"
    git -C "${mdt_dir}" sparse-checkout set --no-cone "${MDT_SPARSE_PATHS[@]}" 2>/dev/null || true
  fi
  if [[ ! -f "${llm_client_py}" || ! -f "${core_reqs}" ]]; then
    die "Medical Data Toolkit checkout at ${mdt_dir} is outdated (missing decoupled core runtime or requirements-core.txt).
  Remove ${mdt_dir} and re-run ./install.sh to re-clone a newer revision, or override MDT_REPO_URL / MDT_REPO_REF / --mdt-dir."
  fi

  if ! check_mdt_imports; then
    if "${python_bin}" -m pip --version >/dev/null 2>&1; then
      log "Installing Medical Data Toolkit core runtime packages from ${core_reqs}"
      if ! (
        "${python_bin}" -m pip install --ignore-requires-python --no-deps \
          "google-fhir-core==0.11.0" "google-fhir-r4==0.11.0" &&
        "${python_bin}" -m pip install -r "${core_reqs}"
      ); then
        warn "Automatic installation of Medical Data Toolkit core runtime packages failed (Python 3.11+ is required for requirements-core.txt)."
      fi
    fi
    if ! check_mdt_imports; then
      warn "The checkout is in place, but the Python packages for \`mdt\` are missing (requires Python 3.11+). Run:
  pip install --ignore-requires-python --no-deps \"google-fhir-core==0.11.0\" \"google-fhir-r4==0.11.0\"
  pip install -r ${core_reqs}"
    fi
  fi
}

# --- 2. Model bundles and 3. guideline SQLite index ----------------------------------------

install_models_and_guidelines() {
  if ((skip_llm)); then
    if ((skip_guidelines)); then
      return
    fi
    # Builds the index with the embedder only; the LLM bundle is not needed for it.
    log "Downloading the embedder and building the guideline SQLite index"
    "${python_bin}" scripts/build_guideline_index.py --download
  elif ((skip_guidelines)); then
    log "Downloading the model bundles"
    "${python_bin}" -m medgemma_edge download --skip-guidelines
  else
    log "Downloading the model bundles and building the guideline SQLite index"
    "${python_bin}" -m medgemma_edge download
  fi
}

verify_guideline_indexes() {
  log "Checking the guideline SQLite index"
  "${python_bin}" - <<'EOF'
import contextlib
import sqlite3
import sys

from medgemma_edge import guideline_index
from medgemma_edge.config import Settings

guideline_dir = guideline_index.resolve_guideline_dir(Settings.from_env())
failed = False
for corpus in guideline_index.load_manifest().corpora:
    path = guideline_dir / corpus.file
    if not path.is_file():
        print(f"    MISSING {path}", file=sys.stderr)
        failed = True
        continue
    uri = f"file:{path}?mode=ro&immutable=1"
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as db:
        chunks = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        vectors = db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    ok = chunks > 0 and chunks == vectors
    failed = failed or not ok
    status = "ok" if ok else "INCOMPLETE"
    print(f"    {status} {path} ({chunks} chunks, {vectors} vectors)", file=sys.stderr)
sys.exit(1 if failed else 0)
EOF
}

# --- 4. Unified MDT medical coding knowledge bases -----------------------------------------
# Builds optional LOINC and SNOMED medical coding knowledge bases (KBs) to be used to
# identify standardized medical codes in unstructured clinical text.

install_coding_kbs() {
  local configured_yaml
  configured_yaml="$("${python_bin}" -c \
    'from medgemma_edge.config import Settings; print(Settings.from_env().mdt_coding_config or "")')"
  configured_yaml="${configured_yaml/#\~/${HOME}}"
  if [[ -n "${configured_yaml}" && -s "${configured_yaml}" ]] &&
    grep -qE '^[a-zA-Z0-9_]+:' "${configured_yaml}"; then
    coding_config="${configured_yaml}"
    log "Medical coding knowledge base config already configured: ${coding_config}"
    return
  fi

  local coding_dir="${EDGE_MDT_CODING_DIR:-${HOME}/.cache/medgemma_edge/mdt_coding}"
  coding_dir="${coding_dir/#\~/${HOME}}"
  local config_out="${coding_dir}/coding_config.yaml"

  local has_det=0
  local has_llm=0
  if [[ -n "${LOINC_ZIP:-}" || -n "${RSNA_PLAYBOOK_CSV:-}" || -n "${SNOMED_DRUG_DIR:-}" ]]; then
    has_det=1
  fi
  if [[ -n "${LOINC_CSV:-}" || -n "${LOINC_ZIP:-}" || -n "${SNOMED_VACCINE_CSV:-}" ]]; then
    has_llm=1
  fi
  local has_api_key=0
  if [[ -n "${API_KEY:-}" || -n "${GEMINI_API_KEY:-}" ]]; then
    has_api_key=1
  fi

  if ((has_det == 0 && has_llm == 0)); then
    if [[ -s "${config_out}" ]] && grep -qE '^[a-zA-Z0-9_]+:' "${config_out}"; then
      coding_config="${config_out}"
      log "Medical coding knowledge base config already present: ${coding_config}"
      return
    fi
    warn "Medical coding knowledge bases not built: no licensed terminology inputs set.
  \`medgemma_edge mdt\` will still produce valid FHIR R4 Bundles without terminology codes.
  To build knowledge bases into ${coding_dir}, set any of:
    LOINC_CSV=/path/to/Loinc.csv (or LOINC_ZIP=/path/to/Loinc.zip) + API_KEY=<key>
    RSNA_PLAYBOOK_CSV=/path/to/LoincRsnaRadiologyPlaybook.csv
    SNOMED_DRUG_DIR=/path/to/snomed_drug_masters
    SNOMED_VACCINE_CSV=/path/to/vaccines.csv + API_KEY=<key>
  For large LLM KB builds (e.g., top-20K LOINC), also override the LLM tuning env vars so
  transient errors do not leave LOINC rows failed:
    MDT_KB_MAX_RANK=20000 MDT_KB_MAX_ATTEMPTS=100 (optional: MDT_KB_WORKERS, MDT_KB_BATCH_SIZE,
    MDT_KB_CLIENT_TYPE, MDT_KB_MODEL)
  Then re-run: ./install.sh --skip-mdt --skip-llm --skip-guidelines"
    return
  fi

  local client_type
  client_type="$(
    printf '%s' "${MDT_KB_CLIENT_TYPE:-gemma}" |
      tr '[:upper:]' '[:lower:]' |
      sed 's/^[[:space:]]*//;s/[[:space:]]*$//'
  )"
  local llm_needs_api_key=0
  if [[ "${client_type}" == "gemini" || "${client_type}" == "gemma" ]]; then
    llm_needs_api_key=1
  fi
  local can_run_llm=0
  if ((has_llm == 1)) && ((llm_needs_api_key == 0 || has_api_key == 1)); then
    can_run_llm=1
  fi

  if ((has_det == 0 && has_llm == 1 && can_run_llm == 0)); then
    warn "Medical coding knowledge bases requiring an LLM not built: API_KEY is not set.
  Set API_KEY (or GEMINI_API_KEY) and re-run to build Lab LOINC / SNOMED Vaccine KBs;
  \`medgemma_edge mdt\` will run without terminology codes until then."
    return
  fi

  local builder_py="${mdt_dir}/src/document_to_fhir/core/medical_coding/build_all_kbs.py"
  if [[ ! -f "${builder_py}" ]]; then
    die "Medical Data Toolkit checkout at ${mdt_dir} does not contain ${builder_py}."
  fi

  local kb_imports="pandas, yaml, tqdm, google.auth, google.genai, litellm, tenacity, requests"
  if ! "${python_bin}" -c "import ${kb_imports}" 2>/dev/null; then
    local kb_reqs="${mdt_dir}/requirements-kb.txt"
    if [[ -f "${kb_reqs}" ]] && "${python_bin}" -m pip --version >/dev/null 2>&1; then
      log "Installing MDT knowledge-base dependencies from ${kb_reqs}"
      "${python_bin}" -m pip install -r "${kb_reqs}"
    else
      die "Missing KB dependencies (${kb_imports}). Run: pip install -r ${kb_reqs}"
    fi
  fi

  log "Building medical coding knowledge bases via MDT build_all_kbs into ${coding_dir}"
  if ((can_run_llm == 1)) && [[ -z "${MDT_KB_MAX_ATTEMPTS:-}" ]]; then
    log "Tip: for large LLM KB builds (e.g., MDT_KB_MAX_RANK=20000), set MDT_KB_MAX_ATTEMPTS=100 (and optionally MDT_KB_WORKERS, MDT_KB_BATCH_SIZE, MDT_KB_CLIENT_TYPE, MDT_KB_MODEL) so transient errors do not leave LOINC rows failed."
  fi
  local -a cmd=(
    "${python_bin}" -m src.document_to_fhir.core.medical_coding.build_all_kbs
    "--output_dir=${coding_dir}"
    --skip_llm_without_api_key
  )
  if [[ -n "${MDT_KB_CLIENT_TYPE:-}" ]]; then
    cmd+=("--client_type=${MDT_KB_CLIENT_TYPE}")
  fi
  if [[ -n "${MDT_KB_MODEL:-}" ]]; then
    cmd+=("--model_name=${MDT_KB_MODEL}")
  fi
  if [[ -n "${MDT_KB_MAX_RANK:-}" ]]; then
    cmd+=("--max_rank=${MDT_KB_MAX_RANK}")
  fi
  if [[ -n "${MDT_KB_WORKERS:-}" ]]; then
    cmd+=("--workers=${MDT_KB_WORKERS}")
  fi
  if [[ -n "${MDT_KB_BATCH_SIZE:-}" ]]; then
    cmd+=("--batch_size=${MDT_KB_BATCH_SIZE}")
  fi
  if [[ -n "${MDT_KB_MAX_ATTEMPTS:-}" ]]; then
    cmd+=("--max_attempts=${MDT_KB_MAX_ATTEMPTS}")
  fi

  PYTHONPATH="${mdt_dir}${PYTHONPATH:+:${PYTHONPATH}}" "${cmd[@]}" ||
    die "Building medical coding knowledge bases failed. Re-run to resume, or pass --skip-coding-kbs."

  if [[ -s "${config_out}" ]] && grep -qE '^[a-zA-Z0-9_]+:' "${config_out}"; then
    coding_config="${config_out}"
    log "Medical coding knowledge bases ready: ${coding_config}"
  fi
}

if ((!skip_mdt)); then
  install_mdt
fi
install_models_and_guidelines
if ((!skip_guidelines)); then
  verify_guideline_indexes || die "The guideline SQLite index is missing or incomplete."
fi
if ((!skip_coding_kbs)); then
  install_coding_kbs
fi

log "Done."
if ((!skip_mdt)) || [[ -n "${coding_config}" ]]; then
  printf '\nTo use `python -m medgemma_edge mdt`, set (or add to .env):\n' >&2
  if ((!skip_mdt)); then
    printf '  export EDGE_MDT_PATH=%q\n' "${mdt_dir}" >&2
  fi
  if [[ -n "${coding_config}" ]]; then
    printf '  export EDGE_MDT_CODING_CONFIG=%q\n' "${coding_config}" >&2
  fi
fi
