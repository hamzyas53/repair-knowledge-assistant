---
title: Repair Knowledge Assistant
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: space.py
suggested_hardware: cpu-basic
short_description: Evidence-linked lookup for fictional printer documentation
---

# Repair Knowledge Assistant

Open recorded answers about three fictional printers and inspect the cited manual page. When the lookup service is configured, **Run live** sends the ID of one fixed example from this Space's server to a Supabase Edge Function. The function selects approved synthetic passages, asks a free model through OpenRouter, and checks each claim against its cited passages. Live runs share a small daily limit. Recorded answers keep working when the service is unavailable.

This package loads no model weights and requests no GPU. It accepts no visitor text, images, or documents. The source bundle contains original synthetic fixtures. Check the cited passages before relying on a claim.
