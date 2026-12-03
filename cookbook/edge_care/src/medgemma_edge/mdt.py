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

"""Medical Data Toolkit (document_to_fhir) adapter for LiteRT-LM: document -> FHIR R4 Bundle.

Connects the local LiteRT-LM engine (``medgemma-2-e4b-it.litertlm``) and edge-sized compact JSON
prompts to the modular pipeline in ``https://github.com/Google-Health/medical-data-toolkit``
(``CompositeDocumentStandardizer``, ``MultiDocumentClassifier``, ``AbdmDocumentConfig``, and
``mapper_factory``) returning ``StandardizedCompositeMedicalDocumentWithContext`` objects.

Each model call opens a fresh ``litert_lm.Conversation`` and closes it in ``finally`` so no
context leaks across classification or extraction segments.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Protocol, runtime_checkable

import litert_lm
from medgemma_edge.config import Settings
from medgemma_edge.model import open_conversation


MDT_SYSTEM_PROMPT = (
    "You are an on-device clinical document specialist. Read the attached medical document "
    "page image(s), follow the extraction instructions, and output ONLY a single valid JSON "
    "object matching the target schema - no prose, no markdown code fences. Research use only."
)

EDGE_EXTRACTION_RULES = (
    "Additional rules:\n"
    "- Copy values faithfully as printed on the document; never invent values.\n"
    "- If an optional object section (such as service_provider, practitioner, address, "
    "contact, identifiers, or dosage_instructions) is not present on the document, set that "
    "field to null (never return an object whose required name field is null).\n"
    "- In laboratory tables that include a LOINC or code column next to a RESULT column, "
    "put only the measured number or text in 'result' (never the LOINC code, and omit flags "
    "like HIGH/LOW/H/L or units from 'result'), and put the unit in 'unit'.\n"
    "- In immunization records, extract only vaccines that were actually administered "
    "(with a date or dose given); omit rows under 'NOT YET RECEIVED' or marked as due.\n"
    "Return ONLY a JSON object matching the target shape - no prose, no code fences."
)

_IMAGE_MIME_TYPES: Mapping[str, str] = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


class MdtUnavailableError(RuntimeError):
    """Raised when ``Google-Health/medical-data-toolkit`` or ``google-fhir-r4`` is missing."""


@dataclass(frozen=True)
class MdtNamespace:
    """Lazy-loaded ``src.document_to_fhir`` and ``google.fhir.r4`` modules.

    Attributes:
        llm_client: ``src.document_to_fhir.common.llm_client`` module.
        llm_util: ``src.document_to_fhir.common.llm_util`` module.
        document_types: ``src.document_to_fhir.common.schema.document_types`` module.
        composite_schema: ``standardized_composite_medical_document`` module.
        resources: ``src.document_to_fhir.common.schema.resources`` module.
        abdm_medical_documents: ``src.document_to_fhir.common.schema.abdm.abdm_medical_documents``.
        schema_factory: ``src.document_to_fhir.core.orchestrator.schema_factory`` module.
        classifier_lib: ``src.document_to_fhir.core.classification.classifier`` module.
        medical_document_standardizer: ``medical_document_standardizer`` module.
        composite_document_standardizer: ``composite_document_standardizer`` module.
        json_format: ``google.fhir.r4.json_format`` module.
    """

    llm_client: Any
    llm_util: Any
    document_types: Any
    composite_schema: Any
    resources: Any
    abdm_medical_documents: Any
    schema_factory: Any
    classifier_lib: Any
    medical_document_standardizer: Any
    composite_document_standardizer: Any
    json_format: Any


def load_mdt(settings: Settings | None = None) -> MdtNamespace:
    """Import ``src.document_to_fhir`` and ``google.fhir.r4`` lazily.

    Args:
        settings: Optional runtime settings; defaults to ``Settings.from_env()`` when ``None``.

    Returns:
        Populated ``MdtNamespace`` with schemas, utilities, and pipeline orchestrators.

    Raises:
        MdtUnavailableError: If ``src.document_to_fhir`` or ``google.fhir.r4`` cannot be imported.
    """
    if settings is None:
        settings = Settings.from_env()
    if settings.mdt_path:
        resolved = str(Path(settings.mdt_path).expanduser().resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
    importlib.invalidate_caches()
    existing_src = sys.modules.get("src")
    if existing_src is not None and not existing_src.__dict__.get("__file__"):
        sys.modules.pop("src", None)

    try:
        from google.fhir.r4 import json_format
        from src.document_to_fhir.common import llm_client, llm_util
        from src.document_to_fhir.common.schema import (
            document_types,
            resources,
            standardized_composite_medical_document,
        )
        from src.document_to_fhir.common.schema.abdm import abdm_medical_documents
        from src.document_to_fhir.core.classification import classifier as classifier_lib
        from src.document_to_fhir.core.orchestrator import (
            composite_document_standardizer,
            medical_document_standardizer,
            schema_factory,
        )
    except ImportError as exc:
        raise MdtUnavailableError(
            "Medical Data Toolkit (src.document_to_fhir) or google-fhir-r4 is not installed.\n"
            "Run `./install.sh` to set it up, or install manually:\n"
            "  git clone --depth 1 --branch v2.0.0 "
            "https://github.com/Google-Health/medical-data-toolkit.git ~/medical-data-toolkit\n"
            "  pip install --ignore-requires-python --no-deps "
            '"google-fhir-core==0.11.0" "google-fhir-r4==0.11.0"\n'
            "  pip install -r ~/medical-data-toolkit/requirements-core.txt\n"
            "  export EDGE_MDT_PATH=~/medical-data-toolkit"
        ) from exc

    llm_client.LLMClient.register(LiteRTLMClient)
    return MdtNamespace(
        llm_client=llm_client,
        llm_util=llm_util,
        document_types=document_types,
        composite_schema=standardized_composite_medical_document,
        resources=resources,
        abdm_medical_documents=abdm_medical_documents,
        schema_factory=schema_factory,
        classifier_lib=classifier_lib,
        medical_document_standardizer=medical_document_standardizer,
        composite_document_standardizer=composite_document_standardizer,
        json_format=json_format,
    )


def _simplify_schema_node(node: Mapping[str, Any], defs: Mapping[str, Any]) -> Any:
    """Recursively flatten a JSON Schema node and its ``$defs`` into a compact skeleton."""
    if "$ref" in node:
        ref_name = str(node["$ref"]).rsplit("/", 1)[-1]
        return _simplify_schema_node(defs.get(ref_name, {}), defs)
    if "enum" in node:
        return "|".join(str(v) for v in node["enum"])
    if "anyOf" in node:
        branches = [b for b in node["anyOf"] if b.get("type") != "null"]
        has_null = any(b.get("type") == "null" for b in node["anyOf"])
        if len(branches) == 1:
            inner = _simplify_schema_node(branches[0], defs)
            if isinstance(inner, str) and has_null:
                return f"{inner}|null"
            return inner
        return [_simplify_schema_node(b, defs) for b in branches]
    kind = node.get("type")
    if kind == "object" or "properties" in node:
        props = node.get("properties", {})
        return {k: _simplify_schema_node(v, defs) for k, v in props.items()}
    if kind == "array":
        return [_simplify_schema_node(node.get("items", {}), defs)]
    fmt = node.get("format")
    if fmt in ("date", "date-time"):
        return fmt
    return kind or "any"


def compact_schema(model_cls: type[Any]) -> str:
    """Build a concise JSON skeleton from a Pydantic model without raw ``$defs`` bloat.

    Args:
        model_cls: Pydantic ``BaseModel`` subclass to summarize.

    Returns:
        Formatted JSON string showing the schema fields and their nested shapes or primitive types.
    """
    raw = model_cls.model_json_schema()
    defs = raw.get("$defs", {})
    return json.dumps(_simplify_schema_node(raw, defs), indent=2)


def build_edge_classification_prompt(mdt: MdtNamespace, page_count: int) -> str:
    """Build the edge-sized classification prompt with a compact ``CompositeDocument`` schema."""
    base_prompt = mdt.classifier_lib.MultiDocumentClassifier.get_default_prompt()
    schema_text = compact_schema(mdt.composite_schema.CompositeDocument)
    return (
        f"{base_prompt}\n\n"
        f"There are {page_count} page(s), numbered 1..{page_count} in the order attached.\n"
        "Classify referral slips, medical certificates, and general clinic cards as "
        "HEALTH_DOCUMENT_RECORD (not LABORATORY_REPORT, PRESCRIPTION, or IMMUNIZATION, even if "
        "they mention past lab results, medications, or vaccines in referral notes).\n"
        f"Target JSON shape:\n{schema_text}\n"
        "Return ONLY a JSON object matching the target shape - no prose, no code fences."
    )


def build_edge_extraction_prompt(base_prompt: str, schema_cls: type[Any]) -> str:
    """Build an edge-sized extraction prompt embedding a compact schema skeleton."""
    schema_text = compact_schema(schema_cls)
    return f"{base_prompt}\n\nTarget JSON shape:\n{schema_text}\n{EDGE_EXTRACTION_RULES}"


def _to_litert_contents(
    contents: Sequence[str | Any],
    media_part_cls: type[Any],
) -> litert_lm.Contents:
    """Convert SDK-agnostic ``str`` and ``MediaPart`` items into ``litert_lm.Contents``."""
    litert_parts: list[str | litert_lm.Content] = []
    pending_text: list[str] = []

    def _flush_text() -> None:
        if pending_text:
            litert_parts.append("".join(pending_text))
            pending_text.clear()

    for item in contents:
        if isinstance(item, str):
            if item:
                pending_text.append(item)
        elif isinstance(item, media_part_cls):
            _flush_text()
            litert_parts.append(litert_lm.Content.ImageBytes(item.data))
        else:
            raise TypeError(f"Unsupported LiteRTLMClient content item type: {type(item).__name__}")
    _flush_text()
    return litert_lm.Contents.of(*litert_parts)


_THOUGHT_BLOCK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<thought>.*?</thought>", re.DOTALL),
    re.compile(r"<unused94>thought.*?<unused95>", re.DOTALL),
    re.compile(r"<ctrl94>thought.*?<ctrl95>", re.DOTALL),
)


def _strip_inline_thoughts(text: str) -> str:
    """Remove inline LiteRT/Gemma reasoning blocks from a model response string."""
    cleaned = text
    for pattern in _THOUGHT_BLOCK_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    for end_tag in ("<unused95>", "<ctrl95>"):
        if end_tag in cleaned:
            cleaned = cleaned[cleaned.find(end_tag) + len(end_tag) :]
    return cleaned.strip()


@runtime_checkable
class _ValidationErrorLike(Protocol):
    """Structural protocol for Pydantic ``ValidationError`` without importing pydantic."""

    def errors(self) -> Sequence[Mapping[str, Any]]: ...


def _format_validation_errors(exc: Exception, max_errors: int = 8) -> str:
    """Format Pydantic or generic validation errors into a concise repair-prompt summary."""
    if not isinstance(exc, _ValidationErrorLike):
        return f"{type(exc).__name__}: {exc}"
    errors = list(exc.errors())
    if not errors:
        return f"{type(exc).__name__}: {exc}"
    formatted: list[str] = []
    for err in errors[:max_errors]:
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        msg = err.get("msg", "validation error")
        err_type = err.get("type", "unknown")
        formatted.append(f"{loc}: {msg} ({err_type})")
    if len(errors) > max_errors:
        formatted.append(f"... (+{len(errors) - max_errors} more)")
    return "; ".join(formatted)


class LiteRTLMClient:
    """In-process ``llm_client.LLMClient`` adapter backed by ``litert_lm.Engine``."""

    def __init__(
        self,
        engine: litert_lm.Engine,
        settings: Settings,
        mdt: MdtNamespace,
        *,
        system_prompt: str = MDT_SYSTEM_PROMPT,
        max_repair_turns: int = 1,
        verbose: bool = False,
    ) -> None:
        """Initialize a sequential LiteRT-LM client for MDT classification and extraction."""
        if max_repair_turns < 0:
            raise ValueError("max_repair_turns must be non-negative.")
        self.verbose = verbose
        self._engine = engine
        self._settings = settings
        self._mdt = mdt
        self._system_prompt = system_prompt
        self._max_repair_turns = max_repair_turns

    @property
    def supports_pdf(self) -> bool:
        """Return ``False`` because LiteRT-LM accepts rendered page images, not raw PDFs."""
        return False

    def _parse_reply(
        self,
        raw_reply: str,
        schema: Any,
        post_process: Callable[[Any], Any] | None,
    ) -> tuple[str, Any]:
        cleaned = _strip_inline_thoughts(raw_reply)
        json_text = str(
            self._mdt.llm_util.extract_json_from_llm_response(cleaned, raise_on_missing=False)
        )
        if schema is None:
            return json_text, None
        if post_process is not None:
            parsed_obj = post_process(json.loads(json_text))
            return json_text, schema.model_validate(parsed_obj)
        return json_text, schema.model_validate_json(json_text)

    def generate_content(
        self,
        contents: Sequence[str | Any],
        schema: Any = None,
        config: Mapping[str, Any] | None = None,
        post_process: Callable[[Any], Any] | None = None,
    ) -> Any:
        """Run one isolated LiteRT-LM conversation with optional schema validation repair.

        Args:
            contents: Sequence of text strings and ``MediaPart`` items sent to the model.
            schema: Optional Pydantic model class used to validate the JSON reply. When ``None``,
                skips schema validation and returns ``parsed=None``.
            config: Optional generation config mapping accepted for ``LLMClient`` compatibility.
            post_process: Optional callable transforming the decoded JSON dict prior to Pydantic
                validation. When ``None``, validates the raw JSON text directly against ``schema``.

        Returns:
            An MDT ``MockResponse`` carrying the cleaned JSON ``text`` and schema-parsed ``parsed``
            model (or ``None`` when ``schema`` is ``None``).
        """
        del config
        litert_contents = _to_litert_contents(contents, self._mdt.llm_client.MediaPart)
        conversation = open_conversation(
            self._engine, self._settings, system_prompt=self._system_prompt
        )
        try:
            reply = str(conversation.send_message(litert_contents))
            for attempt in range(self._max_repair_turns + 1):
                try:
                    json_text, parsed = self._parse_reply(reply, schema, post_process)
                    return self._mdt.llm_client.MockResponse(text=json_text, parsed=parsed)
                except Exception as exc:
                    summary = _format_validation_errors(exc, max_errors=5)
                    if attempt >= self._max_repair_turns:
                        raise ValueError(
                            f"JSON validation failed after repair: {summary}"
                        ) from None
                    repair_prompt = (
                        f"Your JSON failed validation: {summary}\n"
                        "If an optional object section (such as practitioner, service_provider, "
                        "address, contact, identifiers, or dosage_instructions) is absent on the "
                        "document, set that field to null rather than an object with null fields. "
                        "Return ONLY the corrected JSON object."
                    )
                    reply = str(conversation.send_message(repair_prompt))
        finally:
            conversation.close()


def build_mapper_registry(yaml_path: str | Path | None) -> dict[type[Any], Any] | None:
    """Build a partial-capable terminology mapper registry from YAML via ``mapper_factory``.

    Imports ``mapper_factory`` (and thus ``pandas``/``yaml``) lazily so running without a coding
    config requires only ``requirements-core.txt`` + ``google-fhir-r4``.

    Args:
        yaml_path: Path to a coding-KB YAML file. Passing ``None`` (or an empty path) disables
            terminology coding and returns ``None`` without importing ``mapper_factory``.

    Returns:
        A dict mapping MDT ``MedicalData`` classes to initialized terminology mappers, or ``None``
        when ``yaml_path`` is ``None`` or empty.
    """
    if not yaml_path:
        return None
    from src.document_to_fhir.core.medical_coding.mapper import mapper_factory

    registry: dict[type[Any], Any] = dict(
        mapper_factory.get_medical_coding_mapper_registry_from_yaml(
            str(yaml_path), allow_partial=True
        )
    )
    return registry


def build_edge_standardizer(
    engine: litert_lm.Engine,
    settings: Settings,
    *,
    mdt: MdtNamespace | None = None,
    mapper_registry: Mapping[type[Any], Any] | None = None,
    dpi: int | None = None,
    record_timings: bool = False,
) -> Any:
    """Assemble a sequential ``CompositeDocumentStandardizer`` for LiteRT-LM and E4B prompts.

    Args:
        engine: Loaded LiteRT-LM inference engine.
        settings: Runtime edge configuration (token limits, max pages, DPI, and coding config path).
        mdt: Pre-loaded ``MdtNamespace``. When ``None``, loads MDT via ``load_mdt(settings)``.
        mapper_registry: Optional terminology mapper registry passed to each document standardizer.
            When ``None``, builds one from ``settings.mdt_coding_config`` if configured, else
            leaves terminology coding disabled.
        dpi: Optional resolution override when rasterizing PDF pages to PNG images; defaults to
            ``settings.mdt_dpi``.
        record_timings: Whether to attach per-stage timing metadata to the standardizer output.

    Returns:
        A configured MDT ``CompositeDocumentStandardizer`` instance ready for ``standardize()``.
    """
    if mdt is None:
        mdt = load_mdt(settings)
    if mapper_registry is None and settings.mdt_coding_config:
        mapper_registry = build_mapper_registry(settings.mdt_coding_config)

    client = LiteRTLMClient(engine, settings, mdt, max_repair_turns=1)
    classifier = mdt.classifier_lib.MultiDocumentClassifier(
        client,
        prompt=lambda page_count: build_edge_classification_prompt(mdt, page_count),
        split_into_chunks=False,
        max_workers=1,
        normalize_segments=True,
    )
    standardizers: dict[Any, Any] = {}
    for doc_type, doc_cfg in mdt.schema_factory.ABDM_DOCUMENT_TYPE_MAPPING.items():
        prompt = build_edge_extraction_prompt(
            doc_cfg.extractor_class.get_default_prompt(),
            doc_cfg.schema,
        )
        extractor = doc_cfg.instantiate_extractor(client, prompt=prompt)
        standardizers[doc_type] = mdt.medical_document_standardizer.MedicalDocumentStandardizer(
            extractor=extractor,
            mapper_registry=mapper_registry,
            fhir_generator=doc_cfg.instantiate_fhir_generator(),
        )

    effective_dpi = settings.mdt_dpi if dpi is None else dpi
    config = mdt.composite_document_standardizer.CompositeStandardizerConfig(
        pdf_to_image_dpi=effective_dpi,
        max_pdf_pages=settings.mdt_max_pages,
        pdf_conversion_workers=1,
        max_workers=1,
        fail_on_segment_error=False,
        return_metadata=record_timings,
        log_metrics=False,
    )
    return mdt.composite_document_standardizer.CompositeDocumentStandardizer(
        classifier=classifier,
        standardizers=standardizers,
        config=config,
    )


def process_document(
    engine: litert_lm.Engine,
    settings: Settings,
    path: str | Path,
    *,
    mdt: MdtNamespace | None = None,
    mapper_registry: Mapping[type[Any], Any] | None = None,
    dpi: int | None = None,
    record_timings: bool = False,
) -> Any:
    """Run the 4-stage Medical Data Toolkit pipeline on ``path`` without raising per segment.

    Args:
        engine: Loaded LiteRT-LM engine (with context window >= ``settings.max_num_tokens``,
            recommend 8192 with max_output_tokens=4096 for MDT).
        settings: Runtime configuration settings.
        path: Path to a PNG/JPEG image or a single/multi-page PDF document.
        mdt: Optional pre-loaded ``MdtNamespace``; loaded via ``load_mdt(settings)`` when ``None``.
        mapper_registry: Optional terminology mapper registry; built lazily from
            ``settings.mdt_coding_config`` when ``None`` and a config path is set.
        dpi: Optional rendering DPI override for PDF inputs; defaults to ``settings.mdt_dpi``.
        record_timings: Whether to populate ``result.metadata`` with stage timings.

    Returns:
        A ``StandardizedCompositeMedicalDocumentWithContext`` instance.
    """
    source = Path(path)
    mime_type = _IMAGE_MIME_TYPES.get(source.suffix.lower())
    if mime_type is None:
        raise ValueError(f"{source.name}: expected a PNG/JPEG image or a PDF")
    data = source.read_bytes()
    standardizer = build_edge_standardizer(
        engine,
        settings,
        mdt=mdt,
        mapper_registry=mapper_registry,
        dpi=dpi,
        record_timings=record_timings,
    )
    return standardizer.standardize(data, mime_type=mime_type)
