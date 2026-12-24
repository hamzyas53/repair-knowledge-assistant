---
title: Repair Knowledge Assistant
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: space.py
startup_duration_timeout: 30m
short_description: Evidence-linked lookup for fictional printer documentation
models:
  - sentence-transformers/all-MiniLM-L6-v2
  - cross-encoder/ms-marco-MiniLM-L6-v2
  - Qwen/Qwen2.5-1.5B-Instruct
preload_from_hub:
  - sentence-transformers/all-MiniLM-L6-v2 model.safetensors,config.json,config_sentence_transformers.json,modules.json,1_Pooling/config.json,sentence_bert_config.json,tokenizer.json,tokenizer_config.json,special_tokens_map.json,vocab.txt 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
  - cross-encoder/ms-marco-MiniLM-L6-v2 model.safetensors,config.json,tokenizer.json,tokenizer_config.json,special_tokens_map.json,vocab.txt 233902d25c440f23af6f7d6e94d2946bac0bee0a
  - Qwen/Qwen2.5-1.5B-Instruct model.safetensors,config.json,generation_config.json,tokenizer.json,tokenizer_config.json,vocab.json,merges.txt 8ee93c2720648b8ffbb4942ceed829eb72978c29
---

# Repair Knowledge Assistant

Look up user-facing printer codes and settings in three fictional guides and inspect the cited pages and fictional incident tickets. Keep customer information, serial numbers and private tickets out of questions.

**Recorded examples** show saved answers without running a model. **Run live** sends the ID of one fixed synthetic example from this Space's server to a Supabase Edge Function, which asks a free model through OpenRouter and checks each claim against its cited passage. It uses no Space GPU time and shares a small daily limit.

This package has two main startup paths. **Fixture preview** runs on loopback with fixed examples and an original sample label. **Live mode** requires the explicitly configured free personal ZeroGPU Space. It runs the shared retrieval and answer pipeline with the three pinned upstream models. The public workspace accepts text questions. Shared GPU time is quota-limited and a sleeping Space can take time to wake. Check the underlying citations before relying on a claim.

The source bundle includes original synthetic fixtures. The three pinned pretrained models are Apache-2.0 and are downloaded from their upstream repositories in the hosted runtime. The model weights and held-out evaluation files are outside this bundle. [ZeroGPU limits](https://huggingface.co/docs/hub/en/spaces-zerogpu)
