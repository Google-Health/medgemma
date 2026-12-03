# Architecture

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

> [!CAUTION]
> **Educational starting points, not a complete or verified solution.** This
> codebase shows software techniques for narrow technical problems. The code is
> not production-grade nor validated for clinical use. To use the code, you need
> to set up your runtime environment, adapt it to your programming language (it
> is written in Python), and run it against your own instance of HAI-DEF models
> that you have separately fine-tuned, localized, and evaluated according to
> your requirements. The code in this repository is licensed under Apache 2.0,
> while use of MedGemma or other HAI-DEF model weights remains governed by the
> [HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms)
> and
> [Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy).
> See the [full disclaimer](../README.md#disclaimer).

One process, two `.litertlm` model bundles (4.69 GB LLM + 165 MB embedder),
four tools, a flat-JSON document extractor (`documents.py`), a 4-stage Medical
Data Toolkit document-to-FHIR R4 pipeline (`mdt.py`), and MedASR speech
recognition in front of the LLM. This page outlines the illustrative reference
scaffolding.

## Process view

```
┌────────────────────────────── python -m medgemma_edge ───────────────────────────────┐
│                                                                                      │
│  __main__.py   argparse: download [--medasr] [--skip-guidelines] | chat | ask |      │
│                extract | mdt | transcribe                                            │
│       │                                                                              │
│  config.py     Settings.from_env()  ── EDGE_MODEL_* / EDGE_EMBED_MODEL_* /           │
│       │        EDGE_GUIDELINE_DIR / EDGE_MDT_*  ·  MODEL_REPO / DEFAULT_MODEL_FILE   │
│       │                                                                              │
│  model.py      ensure_model() / ensure_embed_model()  →  ~/.cache/huggingface/...    │
│                make_engine()    →  litert_lm.Engine(backend, vision)                 │
│                make_embedder()  →  litert_lm.EmbeddingEngine(backend)                │
│                open_conversation(engine, system_prompt, tools, handler)              │
│       │                                                                              │
│  agent.py      Chat.send(prompt, image=, on_text=) → Turn(text, tool_calls)          │
│                _ToolRecorder (litert_lm.ToolEventHandler)                            │
│  documents.py  render_pages() · extract_document(engine, settings, path) → dict      │
│  mdt.py        process_document(engine, settings, path)                              │
│                  → StandardizedCompositeMedicalDocumentWithContext (FHIR R4 Bundle)  │
│  transcribe.py transcribe(wav, settings) → dict  ([medasr] extra: MedASR via         │
│                transformers; stdlib wave; error_code + no transcript on failure)     │
│       │                                                                              │
│  guideline_index.py  download_and_verify_pdf() · repair_table_9_p54() · chunk · embed│
│  tools/        calculate_bmi · calculate_egfr · check_general_wellbeing ·            │
│                search_guidelines                                                     │
│                     └── EmbeddingGemma 2 cosine over local cache/*.sqlite            │
│                                                                                      │
│  LiteRT-LM runtime (C++ via litert_lm Python bindings): tokeniser, MedGemma 2 E4B     │
│  weights (int4), vision encoder, EmbeddingGemma 2 (270M), tool dispatch              │
└──────────────────────────────────────────────────────────────────────────────────────┘
          no network after download · no other processes · no GPU required
```

## One turn, step by step

```mermaid
sequenceDiagram
    participant U as user / CLI
    participant C as Chat.send
    participant L as LiteRT-LM Conversation
    participant T as tool function (Python)
    U->>C: prompt or reviewed transcript (+ image path)
    C->>L: send_message_async(Contents.of(text, ImageFile?))
    L->>L: model generates a tool call
    L->>C: approve_tool_call(name, args)  (recorded)
    L->>T: name(**args)
    T-->>L: dict result
    L->>C: process_tool_response(result)  (recorded)
    L->>L: model generates the answer
    L-->>C: streamed text chunks
    C-->>U: Turn(text, tool_calls)
```

LiteRT-LM owns the tool loop: it builds each tool's JSON schema from the Python signature
and docstring, parses the model's call, runs the function, and feeds the result back. The
agent code only (a) declares the tools, (b) writes the system prompt, and (c) records what
happened through the `ToolEventHandler` hooks.

## Medical Data Toolkit (`mdt.py`) 4-stage pipeline

When invoked via `python -m medgemma_edge mdt <file>`, `process_document` delegates to
Medical Data Toolkit's `CompositeDocumentStandardizer` wired to `LiteRTLMClient` (`max_workers=1`,
fresh `litert_lm.Conversation` per model turn):

1. **Page rendering (`pdf_util.convert_pdf_pages_to_png_images`):** renders
   PDF pages at `EDGE_MDT_DPI` (default 300; up to `EDGE_MDT_MAX_PAGES=10`) or
   passes a PNG/JPEG byte payload directly.
2. **Classification & segmentation (`MultiDocumentClassifier`):** sends all page images in a
   single chunk (`split_into_chunks=False`) with the Medical Data Toolkit classification
   prompt and a compact `CompositeDocument` schema skeleton (`compact_schema`), clamping
   contiguous `1..N` page ranges (`normalize_segments=True`).
3. **Per-segment extraction (`AbdmDocumentConfig.instantiate_extractor`):** extracts schema-checked
   ABDM Pydantic documents (`AbdmLabReport`, `AbdmPrescription`, `AbdmRadiologyReport`,
   `AbdmImmunizationRecord`) for the four supported types using compact schema skeletons and up to
   one validation-repair turn (`LiteRTLMClient(..., max_repair_turns=1)`); unsupported types pass
   through in
   `standardized_medical_documents` with `fhir_bundle: null`, and segment failures are logged and
   left unstandardized without aborting the document (`CompositeStandardizerConfig(fail_on_segment_error=False)`).
4. **Terminology enrichment & FHIR R4 serialization (`MedicalDocumentStandardizer`):** lazily
   loads LOINC/SNOMED terminology mappers via `mapper_factory.get_medical_coding_mapper_registry_from_yaml(..., allow_partial=True)`
   when `EDGE_MDT_CODING_CONFIG` is configured and generates an HL7 FHIR R4 Document `Bundle` JSON
   via each `AbdmDocumentConfig`'s FHIR generator, returning a
   `StandardizedCompositeMedicalDocumentWithContext` (`__main__.py` adds `"disclaimer"` at the CLI boundary).

## Guideline RAG architecture

Offline guideline lookup splits into two phases that share the same `EmbeddingGemma 2 270M`
bundle (`litert-community/embeddinggemma-2-text-270m-litert-lm`): a **local index build**
([`scripts/build_guideline_index.py`](../scripts/build_guideline_index.py), run on the user's
machine during setup from the SHA-256-checked NHSRC PDF with the `[guidelines-build]`
extra) and an
**on-device query path** ([`src/medgemma_edge/tools/guidelines.py`](../src/medgemma_edge/tools/guidelines.py),
pure Python + LiteRT-LM in-process with zero extra runtime dependencies).

### Offline index build pipeline

```mermaid
flowchart TB
    subgraph PDF_PATH["Local build from SHA-256-checked PDF (setup / --pdf, guidelines-build extra)"]
        PDF["Download &amp; Check NHSRC PDF<br/>check source_sha256 in MANIFEST.json"]
        EXT["Extract, exclude, normalise &amp; repair<br/>Docling (do_table_structure=True) → pdftotext → pypdf<br/>exclude 1-12, 112-116 · normalise · repair Table 9"]
        CHUNK["Semantic chunking &amp; size guard<br/>chonkie.SemanticChunker (0.70) + LiteRTChonkieEmbeddings<br/>prefix: task: sentence similarity | ≤ 512 words · evidence grade"]
        PDF --> EXT --> CHUNK
    end

    subgraph FAST_PATH["In-place re-embed (--reembed, base deps only)"]
        REEMBED["Existing *.sqlite<br/>chunks + corpus_meta"]
    end

    EMBED["LiteRT-LM passage embedding (embed_all)<br/>EmbeddingGemma 2 270M (768-d, L2-normalised)<br/>prefix: title: &lt;title&gt; | text: &lt;chunk&gt;"]

    subgraph OUTPUTS["Local user cache (~/.cache/medgemma_edge/guidelines/)"]
        SQLITE[("asha_hbyc.sqlite (not committed)<br/>schema_version · corpus_meta<br/>chunks · embeddings")]
        CARD["asha_hbyc.CARD.md<br/>local source metadata &amp; rebuild cmd"]
        MANIFEST["data/guidelines/MANIFEST.json (committed)<br/>NHSRC URL · source_sha256 · build recipe"]
    end

    CHUNK --> EMBED
    REEMBED --> EMBED
    EMBED --> SQLITE
    CHUNK -.->|"write_card()"| CARD
    MANIFEST -.->|"drives download &amp; check"| PDF
```

### On-device query pipeline

```mermaid
flowchart TB
    USER["User prompt → Chat.send<br/>LiteRT-LM Conversation (MedGemma 2 E4B)"]
    INDEX[("Local *.sqlite (cache or data/guidelines)<br/>immutable=1 · check schema_version<br/>&amp; embedder ID parity")]

    subgraph TOOL["search_guidelines() — offline in-process retrieval"]
        QEMB["Query embedding &amp; dense cosine (~0.09 s CPU)<br/>EmbeddingGemma 2 270M · task: search result | query:<br/>pure-Python dot product · drop score &lt; 0.74 before sort"]
        GATE{"Any passage<br/>≥ 0.74?"}
        ABSTAIN["No (out of scope)<br/>results: []<br/>note: do not answer from memory"]
        BUDGET["Yes (top ≤ 5 passages)<br/>word-clip ≤ 1300 chars · same-page ±300 context<br/>response cap ≤ 4800 chars (fits 4K KV cache)"]

        QEMB --> GATE
        GATE -->|"No"| ABSTAIN
        GATE -->|"Yes"| BUDGET
    end

    SYNTH["LLM grounded synthesis → Turn(text, tool_calls)<br/>cited excerpts with (p.N) references or abstention<br/>+ research-use disclaimer"]

    USER -->|"search_guidelines(query, corpus, max_results)"| QEMB
    INDEX -->|"cached Passage tuples"| QEMB
    ABSTAIN --> SYNTH
    BUDGET -->|"printed_page, text, context"| SYNTH
```

| Stage | EmbeddingGemma 2 prefix / invariant | Purpose |
|---|---|---|
| Semantic chunking (`--pdf`) | `task: sentence similarity \| query: ` | Symmetric window comparison in `chonkie.SemanticChunker` (`threshold=0.70`, `"\n\n"` delimiter) |
| Passage indexing (`--pdf`, `--reembed`) | `title: <title> \| text: <chunk>` | Asymmetric document vectors stored as float32 BLOBs (`768-d`, L2-normalised) |
| Runtime query (`search_guidelines`) | `task: search result \| query: ` | Asymmetric query vector scored against all chunks by pure-Python dot product |
| Relevance floor & KV-cache budget | `ABSTAIN_THRESHOLD = 0.74`; `1300` / `±300` / `4800` chars | Drops weak hits before sorting; clips passages and same-page neighbour context to fit the 4K-token KV cache |
## Why these pieces

| Decision | Reason |
|---|---|
| LiteRT-LM Python API, in-process | It is the same runtime and the same `.litertlm` files used on Android/iOS/desktop, so the reference shows the real on-device path rather than a server stand-in. |
| CPU backend by default | Works on standard laptops and dev boxes; GPU (OpenCL/Metal) is one env var when the device has it. |
| Per-command thinking budget | `chat`/`ask` default to `512` reasoning tokens for more consistent tool-calling turns; `extract`/`mdt` default to `0` (off) for lower CPU latency and direct JSON output. `EDGE_THINKING_BUDGET` overrides all commands. |
| Deterministic tools for arithmetic and rule-table lookups | A 4B model should not do arithmetic or rule lookups in its head; the rule tables and formulas are code, tested with sample values. |
| Dense RAG via `litert_lm.EmbeddingEngine` (`EmbeddingGemma 2 270M`) | Same runtime as the LLM (165 MB `.litertlm`, ~0.09 s per query on CPU); pre-computed 768-d vectors in SQLite are ranked with a pure-Python dot product (no `numpy` or `torch` needed), gated per passage by `ABSTAIN_THRESHOLD = 0.74`, and augmented at query time with bounded same-page neighbour context. |
| Two document commands (`extract` and `mdt`) | `extract` (`documents.py`) turns document images into flat app JSON with zero extra dependencies; `mdt` (`mdt.py`) produces schema-checked ABDM Pydantic models and HL7 FHIR R4 Document Bundles for lab reports, prescriptions, radiology reports, and immunization records using compact schema skeletons (`< 2.5 KB`) that fit comfortably in an 8,192-token on-device context window. |
| `dict` tool results and `StandardizedCompositeMedicalDocumentWithContext` JSON | JSON-serializable, self-describing outputs (with `"disclaimer"` included on tool dicts and at the `mdt` CLI boundary). |
| Frozen dataclass settings, lazy imports | Two base runtime dependencies total (`litert-lm-api` + `huggingface_hub`); `pypdfium2`, `pydantic`, `google-fhir-r4`, and `pandas` load only when their commands are used. |
| Vision executor enabled by default | The bundle ships the vision encoder; enabling it costs load time only when a prompt uses an image. |
| Separate ASR (`MedASR`) in front of the LLM | MedGemma 2 supports native audio, and some use cases benefit from it. Putting MedASR in front of MedGemma inserts a human-in-the-loop verification step before text reaches the LLM, and is more cost-effective when speech-to-text needs heavy fine-tuning (for example, adapting to a new accent or adding a new language, optionally chained as `audio signal → Internationalized MedASR → text → English Translator Model → MedGemma`; see [`recipes/medical_audio_transcription.md`](../recipes/medical_audio_transcription.md)). MedASR needs the `[medasr]` extra (`torch` + `transformers`), so the base install stays two packages. |

## Resource profile (this reference box: 12-core x86_64, CPU)

| | |
|---|---|
| Model files | 4.69 GB (`medgemma-2-e4b-it.litertlm`, weights + encoders) + 165 MB (`embeddinggemma-2-text-270m.litertlm`) |
| Peak RSS | ~5 GB (weights are memory-mapped) |
| Engine load | ~14 s cold, < 1 s with a warm OS file cache (plus an XNNPACK cache written next to the model on first run); embedder load ~0.6 s |
| Text turn with tools | 20-60 s end to end (prefill of the ~1.2K-token system prompt + schemas dominates) |
| 512-px image turn / 1241×1754 card extraction | 25-75 s / 60-95 s |
| Single-page MDT classification + extraction + FHIR Bundle | 80-150 s |
| Answer from a reviewed dictation transcript | ~36 s on an 8-core CPU (text-only turn) |
| Context | 4096 tokens by default (`EDGE_MAX_NUM_TOKENS`) — enough for the prompt, 5 guideline passages and a multi-turn chat; 8192 tokens for `mdt` |

The LiteRT-LM model card lists ~17 tok/s decode on an Arm laptop CPU and ~90 tok/s on an
RTX 4090; phone NPUs/GPUs sit in between. The default bundle serves CPU and GPU on devices;
`medgemma-2-e4b-it-gpu.litertlm` (`EDGE_MODEL_FILE`) is the Web/WebGPU build.

## Taking it to a device

1. Copy the two `.litertlm` files onto the device (or download them there) and set
   `EDGE_MODEL_PATH` and `EDGE_EMBED_MODEL_PATH`.
2. Adapt `tools/` and `documents.py` logic as a starting point: they are plain
   functions over numbers, images, and SQLite files.
3. Port `SYSTEM_PROMPT` and the conversation setup to the LiteRT-LM
   Kotlin/Swift API. The tool schemas carry over, while the app dispatches tool
   calls itself rather than relying on the Python automatic tool loop.
4. Speech: MedASR runs here with PyTorch/`transformers`. There is no official
   LiteRT export of MedASR, so a phone build needs its own conversion of the
   model; keep the same contract (16 kHz mono input, English only, error and
   no transcript on failure, a person reviews the text before the LLM sees
   it).
