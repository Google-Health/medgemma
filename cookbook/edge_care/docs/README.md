# Docs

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

Design notes for `edge_care`. Start with the [top-level README](../README.md);
read these when you want to know how the pieces fit together or why they are
built this way.

[`architecture.md`](architecture.md) covers:

- **Process view:** one Python process, which module does what, and what the
  LiteRT-LM runtime handles.
- **One turn, step by step:** how a prompt becomes tool calls and an answer.
- **Medical Data Toolkit pipeline:** the four stages behind `mdt`.
- **Guideline retrieval:** how the local index is built at setup and queried
  on the device, with diagrams.
- **Design decisions and resource profile:** why each piece was chosen, model
  sizes, memory and latency on a CPU.
- **Taking it to a device:** what carries over to the Kotlin and Swift
  LiteRT-LM APIs.
