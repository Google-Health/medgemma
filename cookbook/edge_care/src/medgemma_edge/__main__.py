# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Command line: ``python -m medgemma_edge {download|chat|ask|extract|mdt|transcribe}``.

download [--medasr] [--skip-guidelines]
                              fetch the model and embedder bundles, then download and index the
                              configured clinical guidelines locally (--medasr also fetches MedASR)
chat                          interactive multi-turn chat (Ctrl-D or "exit" to quit)
ask "<prompt>" [--image F] [--verbose]
                              one prompt; --verbose also prints the tool calls
extract --document F [--page N]
                              paper record (PNG/JPEG, or PDF with the [pdf] extra) -> JSON
mdt <file> [--out DIR] [--json]
                              clinical document -> MDT Pydantic JSON + ABDM FHIR R4 Bundle
transcribe F.wav [--json]     English dictation (16 kHz mono WAV) -> MedASR transcript
                              ([medasr] extra); confirm it, then pass the text to ask/chat
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from medgemma_edge.config import DEFAULT_CHAT_THINKING_BUDGET, Settings

if TYPE_CHECKING:
    from medgemma_edge.agent import ToolCall

HAI_DEF_TERMS = "https://developers.google.com/health-ai-developer-foundations/terms"


@dataclasses.dataclass(frozen=True)
class _CommandDefaults:
    """Default token limits and thinking budget for a CLI subcommand."""

    max_num_tokens: int
    max_output_tokens: int
    thinking_budget: int


_COMMAND_DEFAULTS: Mapping[str, _CommandDefaults] = types.MappingProxyType(
    {
        "chat": _CommandDefaults(
            max_num_tokens=4096,
            max_output_tokens=2048,
            thinking_budget=DEFAULT_CHAT_THINKING_BUDGET,
        ),
        "ask": _CommandDefaults(
            max_num_tokens=4096,
            max_output_tokens=2048,
            thinking_budget=DEFAULT_CHAT_THINKING_BUDGET,
        ),
        "extract": _CommandDefaults(
            max_num_tokens=4096,
            max_output_tokens=2048,
            thinking_budget=0,
        ),
        "mdt": _CommandDefaults(
            max_num_tokens=8192,
            max_output_tokens=4096,
            thinking_budget=0,
        ),
    }
)


def _settings_for_command(command: str) -> Settings:
    """Build ``Settings`` with subcommand defaults unless overridden in env."""
    env = dict(Settings.load_env())
    defaults = _COMMAND_DEFAULTS.get(command)
    if defaults is not None:
        if not env.get("EDGE_MAX_NUM_TOKENS"):
            env["EDGE_MAX_NUM_TOKENS"] = str(defaults.max_num_tokens)
        if not env.get("EDGE_MAX_OUTPUT_TOKENS"):
            env["EDGE_MAX_OUTPUT_TOKENS"] = str(defaults.max_output_tokens)
        if not env.get("EDGE_THINKING_BUDGET"):
            env["EDGE_THINKING_BUDGET"] = str(defaults.thinking_budget)
    return Settings.from_env(env=env)


def _banner(settings: Settings) -> None:
    """Print the active model and backend banner to stderr so stdout stays the answer.

    Args:
        settings: Runtime configuration settings.
    """
    model = settings.model_path or f"{settings.model_repo} / {settings.model_file}"
    print(f"model:   {model}", file=sys.stderr)
    print(
        f"backend: {settings.backend}   thinking budget: {settings.thinking_budget}",
        file=sys.stderr,
    )


def _print_tool_calls(calls: Sequence[ToolCall]) -> None:
    """Print each recorded ``ToolCall`` name, arguments, and result to stdout.

    Args:
        calls: Sequence of recorded tool invocations for a turn.
    """
    for call in calls:
        print(f"[tool] {call.name}({json.dumps(call.args)})")
        print(f"       -> {json.dumps(call.result, default=str)}")


def cmd_download(settings: Settings, args: argparse.Namespace) -> None:
    """Download the models and build local clinical guideline indexes in the cache.

    Args:
        settings: Runtime configuration settings.
        args: Parsed command-line arguments containing ``medasr`` and ``skip_guidelines``.
    """
    from medgemma_edge.model import ensure_embed_model, ensure_model

    _banner(settings)
    print(ensure_model(settings))
    print(ensure_embed_model(settings))
    if not args.skip_guidelines:
        from medgemma_edge.guideline_index import (
            MissingBuildDepsError,
            ensure_guideline_indexes,
        )

        try:
            for index_path in ensure_guideline_indexes(settings):
                print(index_path)
        except MissingBuildDepsError as e:
            print(f"Guideline index build failed: {e}", file=sys.stderr)
            raise SystemExit(1) from e
    if args.medasr:
        from medgemma_edge.transcribe import GATED_HINT, ensure_asr_model

        print(
            f"asr:     {settings.asr_model_path or settings.asr_model_repo} "
            f"(Health AI Developer Foundations terms of use: {HAI_DEF_TERMS})",
            file=sys.stderr,
        )
        try:
            print(ensure_asr_model(settings))
        except Exception as e:  # noqa: BLE001 - report any download failure with the fix.
            print(f"MedASR download failed: {type(e).__name__}: {e}", file=sys.stderr)
            print(GATED_HINT, file=sys.stderr)
            raise SystemExit(1) from e


def cmd_transcribe(settings: Settings, args: argparse.Namespace) -> None:
    """Transcribe an English dictation with MedASR and print the transcript on stdout.

    Writes no transcript to stdout when transcription fails; the error and its fix go to stderr
    and the exit code is 1.

    Args:
        settings: Runtime configuration settings.
        args: Parsed command-line arguments containing ``audio`` and ``json``.
    """
    from medgemma_edge.transcribe import asr_model_source, transcribe

    print(f"asr:     {asr_model_source(settings)} (English only)", file=sys.stderr)
    started = time.perf_counter()
    result = transcribe(args.audio, settings)
    elapsed = time.perf_counter() - started
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif result["status"] == "success":
        print(result["transcript"])
    if result["status"] != "success":
        print(f"error ({result['error_code']}): {result['error']}", file=sys.stderr)
        if "hint" in result:
            print(f"hint: {result['hint']}", file=sys.stderr)
        print(result["note"], file=sys.stderr)
        raise SystemExit(1)
    print(
        f"\n[{elapsed:.1f}s for {result['audio_duration_seconds']} s of audio]\n"
        f"{result['note']}\n{result['disclaimer']}",
        file=sys.stderr,
    )


def cmd_extract(settings: Settings, args: argparse.Namespace) -> None:
    """Extract structured JSON from a paper health record image or PDF.

    Args:
        settings: Runtime configuration settings.
        args: Parsed command-line arguments containing ``document`` and ``page``.
    """
    from medgemma_edge.documents import extract_document
    from medgemma_edge.model import make_engine

    _banner(settings)
    engine = make_engine(settings)
    started = time.perf_counter()
    record = extract_document(engine, settings, args.document, page=args.page)
    print(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"[{time.perf_counter() - started:.1f}s]", file=sys.stderr)
    engine.close()


def cmd_mdt(settings: Settings, args: argparse.Namespace) -> None:
    """Run the 4-stage Medical Data Toolkit pipeline (document -> ABDM FHIR R4 Bundle).

    Args:
        settings: Runtime configuration settings.
        args: Parsed command-line arguments containing ``file``, ``document_flag``, ``out``,
            and ``json``.
    """
    from medgemma_edge.mdt import load_mdt, process_document
    from medgemma_edge.model import make_engine
    from medgemma_edge.tools.common import TOOL_DISCLAIMER

    doc_path = args.file or args.document_flag
    if not doc_path:
        raise SystemExit("mdt: specify a document path (e.g. `python -m medgemma_edge mdt F`)")

    mdt = load_mdt(settings)
    _banner(settings)
    engine = make_engine(settings)
    try:
        started = time.perf_counter()
        result = process_document(engine, settings, doc_path, mdt=mdt)
        payload = result.model_dump(mode="json")
        payload["disclaimer"] = TOOL_DISCLAIMER
        if args.out:
            out_dir = Path(args.out)
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(doc_path).stem
            (out_dir / f"{stem}_mdt_result.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            for idx, doc in enumerate(payload.get("standardized_medical_documents", ()), start=1):
                fhir_bundle = doc.get("fhir_bundle")
                if fhir_bundle is not None:
                    doc_label = str(doc["document_type"]).lower()
                    bundle_name = f"{stem}_segment_{idx}_{doc_label}_bundle.json"
                    (out_dir / bundle_name).write_text(
                        json.dumps(fhir_bundle, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"[{time.perf_counter() - started:.1f}s]", file=sys.stderr)
        docs = payload.get("standardized_medical_documents") or []
        supported_types = frozenset(
            doc_type.value for doc_type in mdt.schema_factory.ABDM_DOCUMENT_TYPE_MAPPING
        )
        failed_segments = [
            doc
            for doc in docs
            if doc.get("error")
            or (doc.get("document_type") in supported_types and doc.get("medical_document") is None)
        ]
        if not docs:
            print("mdt: error: classification produced no document segments.", file=sys.stderr)
            raise SystemExit(1)
        if failed_segments:
            details = ", ".join(
                f"{doc.get('document_type')} (p.{doc.get('start_page')}..{doc.get('end_page')})"
                + (f": {doc['error']}" if doc.get("error") else "")
                for doc in failed_segments
            )
            print(
                f"mdt: error: {len(failed_segments)} segment(s) failed standardization: {details}",
                file=sys.stderr,
            )
            raise SystemExit(1)
    finally:
        engine.close()


def cmd_ask(settings: Settings, args: argparse.Namespace) -> None:
    """Run a single prompt (with an optional image attachment) and print the answer.

    Args:
        settings: Runtime configuration settings.
        args: Parsed command-line arguments containing ``prompt``, ``image`` and ``verbose``.
    """
    from medgemma_edge.agent import Chat
    from medgemma_edge.model import make_engine

    _banner(settings)
    started = time.perf_counter()
    engine = make_engine(settings)
    print(f"engine loaded in {time.perf_counter() - started:.1f}s\n", file=sys.stderr)

    chat = Chat(engine, settings)
    started = time.perf_counter()
    turn = chat.send(
        args.prompt,
        image=args.image,
        on_text=lambda t: print(t, end="", flush=True),
    )
    print(f"\n\n[{time.perf_counter() - started:.1f}s]", file=sys.stderr)
    if args.verbose:
        _print_tool_calls(turn.tool_calls)
    chat.close()
    engine.close()


def cmd_chat(settings: Settings, args: argparse.Namespace) -> None:
    """Start an interactive multi-turn chat loop on stdin/stdout.

    Args:
        settings: Runtime configuration settings.
        args: Parsed command-line arguments containing ``verbose``.
    """
    from medgemma_edge.agent import Chat
    from medgemma_edge.model import make_engine

    _banner(settings)
    engine = make_engine(settings)
    chat = Chat(engine, settings)
    print("Type a message (Ctrl-D or 'exit' to quit).\n")
    try:
        while True:
            try:
                prompt = input(">>> ").strip()
            except EOFError:
                break
            if prompt.lower() in {"exit", "quit"}:
                break
            if not prompt:
                continue
            turn = chat.send(prompt, on_text=lambda t: print(t, end="", flush=True))
            print("\n")
            if args.verbose:
                _print_tool_calls(turn.tool_calls)
    finally:
        chat.close()
        engine.close()


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and dispatch to the selected subcommand.

    Args:
        argv: Optional command-line argument sequence; defaults to ``sys.argv[1:]`` when ``None``.
    """
    parser = argparse.ArgumentParser(
        prog="medgemma_edge", description=(__doc__ or "").split("\n\n")[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="download models and build local guideline indexes")
    download.add_argument(
        "--medasr",
        action="store_true",
        help="also download MedASR (gated: accept the HAI-DEF terms, then `hf auth login`)",
    )
    download.add_argument(
        "--skip-guidelines",
        action="store_true",
        help="download models only without fetching and indexing clinical guidelines",
    )

    chat = sub.add_parser("chat", help="interactive chat")
    chat.add_argument("--verbose", action="store_true", help="print tool calls")

    ask = sub.add_parser("ask", help="answer one prompt")
    ask.add_argument("prompt")
    ask.add_argument("--image", help="JPEG or PNG file to attach (WebP is not supported)")
    ask.add_argument("--verbose", action="store_true", help="print tool calls")

    extract = sub.add_parser("extract", help="paper record image/PDF -> structured JSON")
    extract.add_argument("--document", required=True, help="PNG/JPEG image, or PDF ([pdf] extra)")
    extract.add_argument("--page", type=int, default=1, help="PDF page to read (default 1)")

    mdt = sub.add_parser("mdt", help="clinical document -> MDT Pydantic JSON + ABDM FHIR R4 Bundle")
    mdt.add_argument("file", nargs="?", help="PNG/JPEG image or PDF document")
    mdt.add_argument("--document", dest="document_flag", help="alias for the positional file path")
    mdt.add_argument("--out", help="optional directory to write JSON and FHIR Bundle files")
    mdt.add_argument("--json", action="store_true", help="print JSON output to stdout (default)")

    asr = sub.add_parser(
        "transcribe", help="English dictation -> MedASR transcript ([medasr] extra)"
    )
    asr.add_argument("audio", help="16 kHz mono 16-bit PCM WAV file")
    asr.add_argument("--json", action="store_true", help="print the full result as JSON")

    args = parser.parse_args(list(argv) if argv is not None else None)
    settings = _settings_for_command(args.command)
    if args.command == "download":
        cmd_download(settings, args)
    elif args.command == "chat":
        cmd_chat(settings, args)
    elif args.command == "extract":
        cmd_extract(settings, args)
    elif args.command == "mdt":
        cmd_mdt(settings, args)
    elif args.command == "transcribe":
        cmd_transcribe(settings, args)
    else:
        cmd_ask(settings, args)


if __name__ == "__main__":
    main()
