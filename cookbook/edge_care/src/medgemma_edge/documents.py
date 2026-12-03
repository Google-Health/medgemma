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

"""Document understanding: a photographed or scanned paper record -> structured JSON, on-device.

    engine = make_engine(settings)
    record = extract_document(engine, settings, "data/documents/health_card_1001.png")
    # Illustrative example shape (actual model outputs vary and are unreviewed):
    # record["patient"]["name"]            -> "Amara Osei"
    # record["entries"][0]["label"]        -> "HIV-positive (B20)"

The model's vision input does the reading; this module defines a target output shape
(``DOCUMENT_SCHEMA``), prompts the model to copy printed values as shown, and parses the JSON.
No FHIR, no coding lookups, no server - the structured record is an example shape a device app
could store or sync later. For ABDM FHIR R4 Bundle generation over laboratory reports,
prescriptions, radiology reports, and immunization records, see ``mdt.py``.

PDF inputs are rendered to PNG images first via ``render_pages`` / ``render_pdf_page``, which
needs the optional ``pypdfium2`` dependency (``pip install "medgemma-edge[pdf]"``); PNG/JPEG
inputs do not require that extra.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import types
from pathlib import Path
from typing import Any

import litert_lm

from medgemma_edge.config import Settings
from medgemma_edge.model import open_conversation

DOCUMENT_SCHEMA: types.MappingProxyType[str, Any] = types.MappingProxyType(
    {
        "document_type": (
            "string or null, e.g. health card, referral slip, immunization card, "
            "TB treatment card, lab report"
        ),
        "issuer": "string or null (facility / ministry / laboratory printed on the document)",
        "patient": {
            "name": "string|null",
            "identifier": "string|null",
            "dob": "string|null",
            "sex": "string|null",
        },
        "dates": [{"label": "string", "date": "string"}],
        "entries": [
            {
                "section": "string|null",
                "label": "string",
                "value": "string|null",
                "unit": "string|null",
                "flag": "string|null",
                "date": "string|null",
            }
        ],
        "free_text_notes": "string or null",
    }
)

DOCUMENT_PROMPT = (
    "Read this photographed or scanned health document and return ONLY a JSON "
    "object with exactly these keys and shapes:\n"
    f"{json.dumps(dict(DOCUMENT_SCHEMA), indent=2)}\n"
    "Rules: copy every value exactly as printed (do not normalise, translate, expand or infer); "
    "put each printed line item (diagnosis, medication, vaccine, result, reason, outcome) in "
    '"entries" with its section heading; in a table with a LOINC/code column, put the measured '
    'RESULT column (not the code) in "value"; keep a printed flag such as L or H in "flag"; use '
    "null for anything absent or unreadable. Return JSON only - no prose, no code fences."
)

SYSTEM_PROMPT = (
    "You transcribe paper health records into JSON for a health worker's device app. Research "
    "use only. You never add information that is not printed on the document."
)

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})


# Caps longest rendered side to prevent /MediaBox OOM bombs while keeping full
# 300 DPI for standard Letter (3300 px), A4 (3508 px) and Legal (4200 px) pages.
MAX_RENDER_SIDE_PX = 4500
_PDF_POINTS_PER_INCH = 72


def _bounded_render_scale(page: Any, dpi: int) -> float:
    """Return a PDFium render scale for ``dpi`` capped to ``MAX_RENDER_SIDE_PX``.

    Args:
        page: PDF page object.
        dpi: Desired resolution in dots per inch.

    Returns:
        Render scale factor.

    Raises:
        ValueError: If ``dpi`` is not positive.
    """
    if dpi <= 0:
        raise ValueError(f"dpi must be > 0, got {dpi}")
    scale = dpi / _PDF_POINTS_PER_INCH
    width_pt, height_pt = page.get_size()
    longest_pt = max(width_pt, height_pt)
    if longest_pt > 0:
        scale = min(scale, MAX_RENDER_SIDE_PX / longest_pt)
    return scale


def _load_pdfium() -> tuple[Any, Any]:
    """Import ``pypdfium2`` and ``PIL.Image`` on demand for PDF rendering.

    Returns:
        A ``(pypdfium2, PIL.Image)`` module pair.

    Raises:
        RuntimeError: If ``pypdfium2`` or ``Pillow`` is not installed.
    """
    try:
        import pypdfium2 as pdfium
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "PDF input requires pypdfium2 and Pillow; install the PDF extra "
            "(pip install 'medgemma-edge[pdf]') or pass a PNG/JPEG of the page instead"
        ) from exc
    return pdfium, Image


def render_pdf_page(pdf_path: Path, page: int = 1, dpi: int = 150) -> Path:
    """Render one PDF page to a temporary PNG (requires the ``[pdf]`` extra).

    Args:
        pdf_path: Path to the source PDF file.
        page: 1-based page number to render.
        dpi: Resolution in dots per inch for rendering.

    Returns:
        Path to the rendered PNG file inside a newly created temporary directory.

    Raises:
        RuntimeError: If ``pypdfium2`` or ``Pillow`` is not installed.
        ValueError: If ``page`` is outside the valid ``1..len(doc)`` range.
    """
    pdfium, _ = _load_pdfium()
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        total_pages = len(doc)
        if page < 1 or page > total_pages:
            raise ValueError(
                f"page must be between 1 and {total_pages} for {pdf_path.name}, got {page}"
            )
        pdf_page = doc[page - 1]
        pil_image = pdf_page.render(scale=_bounded_render_scale(pdf_page, dpi)).to_pil()
    finally:
        doc.close()

    out = Path(tempfile.mkdtemp(prefix="medgemma_edge_")) / f"{pdf_path.stem}_p{page}.png"
    pil_image.save(out)
    return out


def render_pages(path: str | Path, *, dpi: int = 150, max_pages: int | None = None) -> list[Path]:
    """Return page image paths for a PNG/JPEG file or a multi-page PDF.

    For a PNG/JPEG file, returns ``[Path(path)]`` without copying. For a PDF, renders all
    pages into a single temporary directory (``pages[0].parent``) at ``dpi`` so the caller
    can remove ``pages[0].parent`` in a ``finally`` block.

    Args:
        path: Path to a PNG/JPEG image or a PDF document.
        dpi: Resolution in dots per inch when rendering PDF pages.
        max_pages: Optional cap on the number of PDF pages allowed.

    Returns:
        Ordered list of ``Path`` objects (1-based page order).

    Raises:
        RuntimeError: If ``path`` is a PDF and ``pypdfium2``/``Pillow`` is not installed.
        ValueError: If the file extension is unsupported or the PDF exceeds ``max_pages``.
    """
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        if max_pages is not None and max_pages < 1:
            raise ValueError(f"max_pages must be >= 1, got {max_pages}")
        return [source]
    if suffix != ".pdf":
        raise ValueError(f"{source.name}: expected a PNG/JPEG image or a PDF")

    pdfium, _ = _load_pdfium()
    doc = pdfium.PdfDocument(str(source))
    try:
        total_pages = len(doc)
        if total_pages < 1:
            raise ValueError(f"{source.name}: PDF has no pages")
        if max_pages is not None and total_pages > max_pages:
            raise ValueError(
                f"{source.name} has {total_pages} pages, exceeding max_pages={max_pages}"
            )
        tmp_dir = Path(tempfile.mkdtemp(prefix="medgemma_edge_"))
        pages: list[Path] = []
        for index in range(total_pages):
            out = tmp_dir / f"{source.stem}_p{index + 1}.png"
            pdf_page = doc[index]
            pdf_page.render(scale=_bounded_render_scale(pdf_page, dpi)).to_pil().save(out)
            pages.append(out)
        return pages
    finally:
        doc.close()


def parse_json_reply(text: str) -> dict[str, Any]:
    """Parse the model's reply as a JSON object, tolerating optional markdown code fences.

    Args:
        text: Raw text returned by the model.

    Returns:
        ``{"ok": True, ...}`` with the parsed keys when ``text`` is a JSON object, or
        ``{"ok": False, "raw": text}`` if parsing fails.
    """
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        record = json.loads(cleaned)
    except json.JSONDecodeError:
        return {"ok": False, "raw": text}
    if not isinstance(record, dict):
        return {"ok": False, "raw": text}
    return {"ok": True, **record}


def extract_document(
    engine: litert_lm.Engine, settings: Settings, path: str | Path, *, page: int = 1
) -> dict[str, Any]:
    """Return the structured record for one document image or PDF page.

    Args:
        engine: Loaded LiteRT-LM engine with vision support.
        settings: Runtime configuration settings.
        path: Path to a PNG/JPEG image or a PDF document.
        page: 1-based page number to render when ``path`` is a PDF.

    Returns:
        Dictionary with ``"ok"``, ``"source_file"``, and the extracted ``DOCUMENT_SCHEMA`` fields.

    Raises:
        RuntimeError: If ``path`` is a PDF and the ``[pdf]`` extra is not installed.
        ValueError: If the file extension is unsupported or ``page`` is out of bounds.
    """
    path = Path(path)
    is_pdf = path.suffix.lower() == ".pdf"
    image = render_pdf_page(path, page) if is_pdf else path
    try:
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"{path.name}: expected a PNG/JPEG image or a PDF")

        conversation = open_conversation(engine, settings, system_prompt=SYSTEM_PROMPT)
        try:
            reply = conversation.send_message(
                litert_lm.Contents.of(DOCUMENT_PROMPT, litert_lm.Content.ImageFile(str(image)))
            )
        finally:
            conversation.close()
    finally:
        if is_pdf:
            shutil.rmtree(image.parent, ignore_errors=True)
    record = parse_json_reply(str(reply))
    record["source_file"] = str(path)
    return record
