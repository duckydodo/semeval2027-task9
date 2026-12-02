# SemEval-2027 Task 9: Multimodal Framing Analysis

Repository for SemEval-2027 Task 9 (Multimodal Framing Analysis across `BG`, `EN`, `PT`, and `RU`).

## Directory Layout

- `src/` — Core scripts:
  - `audit_trial.py`: Trial data audit, character/byte offset verification, and Subtask 1/2 statistics.
  - `scorer.py`: Official Subtask 1 & Subtask 2 multi-label Micro-F1 / Macro-F1 evaluator and format validator.
- `notebooks/` — Exploratory analysis and experiment notebooks.
- `docs/` — Task notes, error analysis, and system design docs.
- `trialdataSemEval2027Task9/` — Local trial data (git-ignored).

## GitHub Sync Workflow

Remote target: `duckydodo/semeval2027-task9`

```bash
git status
git add .gitignore README.md src/
git commit -m "Describe changes"
git push -u origin main
```
