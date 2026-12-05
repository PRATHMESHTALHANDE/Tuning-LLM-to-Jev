---
name: egm-workflow
description: >-
  Entry guide for using Google's Elephant-Goldfish Model (EGM) plugin installed in
  .agents/plugins/egm/ for brainstorming, spec drafting, fresh-context Goldfish
  reviews, deficiency resolution, and drift reporting in this project.
---

# Elephant-Goldfish Model (EGM) Workflow Guide

The complete Google EGM plugin is installed at `.agents/plugins/egm/`.

> **"Design with an elephant. Review with a goldfish."**

## Available EGM Plugin Skills (`.agents/plugins/egm/skills/`)

1. **`egm-brainstorm`**: Turn rough ideas into a clear concept brief through structured questioning and adversarial review.
2. **`egm-draft`**: Draft technical specifications and implementation plans section-by-section (reading `.agents/plugins/egm/resources/execution_instructions.md`).
3. **`egm-review`**: Run fresh-context Goldfish subagent reviews across multiple lenses (zoom-out, comprehension, design critique, implementation readiness) against `.agents/plugins/egm/agents/*.md`.
4. **`egm-review-loop`**: Automated multi-agent review loop for plans, notebooks, and docs.
5. **`egm-resolve`**: Interpret Goldfish deficiency reports and resolve specification flaws cleanly.
6. **`egm-lite`**: Fast 5-step dual-persona protocol for smaller edits and bug fixes.
7. **`egm-drift-report`**: Compare design docs (`Agent.md`, `plan.md`, `docs/`) against live code to catch drift.
8. **`egm-bootstrap`**: Audit codebase conventions and initialize EGM docs.

## Critical Rule for Goldfish Isolation

Never perform a Goldfish review inside the same conversation context that drafted the spec or code. Always spawn a fresh isolated subagent (`invoke_subagent`) pointing to the persona files in `.agents/plugins/egm/agents/` and shared constraints in `.agents/plugins/egm/resources/execution_instructions.md`.
