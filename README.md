# Enterprise Java & Website Production Support — Prompt Registry & Evaluation Harness (Part B)

## Overview
Versioned YAML Prompt Registry (4,968 tokens), Pydantic v2 schema contracts, 22-case production support golden set, and multi-model evaluation harness across Qwen, DeepSeek-R1, and gpt-oss-20b.

## Repository Structure
- registry/prompts/: 5 YAML prompt templates (log_extractor v1.0.0, incident_triage v1.0.0 & v1.1.0, policy_validator v1.0.0, rca_generator v1.0.0)
- registry/registry.py: Jinja2 prompt loader with model-specific runtime parameter resolution
- schemas/prod_support.py: Pydantic v2 input/output contracts with Enum, Field bounds, and @model_validator business rules
- data/golden_set.jsonl: 22 ground-truth cases (17 standard + 5 adversarial/edge cases)
- eval/evaluate.py: One-command multi-model evaluation harness with two-stage JSON repair
- results/: summary_metrics.csv, per_case_evaluation_logs.csv, triage_v1_0_0_logs.csv
- token_count.py: Registry token audit script (4,968 tokens verified)

## Quickstart (One-Command Reproduction)
    pip install -r requirements.txt
    python repo/token_count.py
    python repo/eval/evaluate.py --all
