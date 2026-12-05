# MedGemma notebooks

## Quickstart

| Notebook | Description |
| --- | --- |
| [Quick start with Hugging Face](quick_start_with_hugging_face.ipynb) | Example of generating responses from medical text and images by running the model locally with Hugging Face. |
| [Quick start with Model Garden](quick_start_with_model_garden.ipynb) | Example of serving the model on [Gemini Enterprise Agent Platform](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions) and using Agent Platform APIs to generate responses from medical text and images in online workflows. |

## Inference

| Notebook | Description |
| --- | --- |
| [Chest X-ray anatomy localization with Hugging Face](cxr_anatomy_localization_with_hugging_face.ipynb) | Illustrates how to perform a localization task using Hugging Face libraries and running the model locally. |
| [Chest X-ray longitudinal comparison with Hugging Face](cxr_longitudinal_comparison_with_hugging_face.ipynb) | Walks through how to perform longitudinal comparison of chest X-ray (CXR) images using Hugging Face libraries and running the model locally. |
| [Lab report concept extraction with Hugging Face](lab_report_concept_extraction_with_hugging_face.ipynb) | Standalone single-document example illustrating how to prompt MedGemma 2 using Hugging Face libraries to extract structured clinical concepts (metadata, panels, lab tests, specimens, methods, and reference ranges) from a Laboratory Report. |

## Fine-tuning

| Notebook | Description |
| --- | --- |
| [Supervised fine-tuning with Hugging Face](supervised_fine_tuning_with_hugging_face.ipynb) | Example of fine-tuning the model with Supervised Fine-tuning (SFT) and Low-Rank Adaptation (LoRA) using Hugging Face libraries. |
| [Reinforcement learning with Hugging Face](reinforcement_learning_with_hugging_face.ipynb) | Example of fine-tuning the model using reinforcement learning, a tuning method that is effective at learning complex tasks without compromising existing model abilities. |

## Demos

| Notebook | Description |
| --- | --- |
| [Clinical literature retrieval and grounding](clinical_literature_retrieval_and_grounding.ipynb) | Example of retrieving peer-reviewed PubMed Central Open Access literature with EmbeddingGemma and synthesizing grounded clinical answers with inline citations. |
| [Agentic FHIR question answering with the FHIR MCP Server](fhir_agent_with_mcp_and_hugging_face.ipynb) | Example of letting MedGemma 2 answer questions about patient records by calling read-only FHIR tools through the open-source FHIR MCP Server, started from the notebook, against any FHIR R4 server. |

## Evaluation

| Notebook | Description |
| --- | --- |
| [Evaluate on medical question answering (MedQA)](evaluate_on_medqa.ipynb) | Demonstrates how to evaluate the model on the MedQA dataset using vLLM. |

## On-device with LiteRT-LM

| Notebook | Description |
| --- | --- |
| [Fine-tune on a multimodal task and convert to LiteRT-LM](fine_tune_multimodal_and_convert_to_litert_lm.ipynb) | Example of fine-tuning the model on a multimodal vision-text task with LoRA SFT and converting the custom model to `.litertlm` format. |
| [Fine-tune on a text task and convert to LiteRT-LM](fine_tune_text_and_convert_to_litert_lm.ipynb) | Example of fine-tuning the model on a text task with LoRA SFT or RL and converting the custom model to `.litertlm` format. |
| [Test fine-tuned model inference with LiteRT-LM](test_inference_with_litert_lm.ipynb) | Test a custom `.litertlm` model tuned with the [multimodal fine-tuning notebook](fine_tune_multimodal_and_convert_to_litert_lm.ipynb) using the LiteRT-LM CLI, a local OpenAI-compatible server, an in-notebook playground, and the LiteRT-LM web chat demo. |
| [Convert a fine-tuned model to LiteRT-LM for Google Tensor G6 NPU](convert_to_litert_lm_for_npu.ipynb) | Export a fine-tuned model to LiteRT, compile it ahead of time (AOT) for the Google Tensor G6 NPU, and package it into a `.litertlm` bundle for on-device deployment on Pixel 11. |

## MedGemma 1.5 notebooks

| Notebook | Description |
| --- | --- |
| [Analyze Computed Tomography (CT) images with Hugging Face](1.5/high_dimensional_ct_hugging_face.ipynb) | Explores how to use 3D representations of computed tomography (CT) imaging to prompt a locally running MedGemma 1.5 using the Hugging Face libraries. |
| [Analyze Computed Tomography (CT) images with Model Garden](1.5/high_dimensional_ct_model_garden.ipynb) | Showcases how to use 3D representations of computed tomography (CT) imaging to prompt MedGemma 1.5 running on Vertex AI. |
| [Analyze Whole Slide Digital Pathology images with Hugging Face](1.5/high_dimensional_pathology_hugging_face.ipynb) | Demonstrates how to use digital pathology whole slide images to prompt a locally running MedGemma 1.5 using the Hugging Face libraries. |
| [Analyze Whole Slide Digital Pathology images with Model Garden](1.5/high_dimensional_pathology_model_garden.ipynb) | Presents how to use digital pathology whole slide images to prompt MedGemma 1.5 running on Vertex AI. |
