# Missing pypdf Error

## Error Name

`MISSING_PYPDF_ERROR`

## Symptom

Running `python -m src.task3_convert_markdown` failed while converting research PDFs:

```text
ModuleNotFoundError: No module named 'pypdf'
RuntimeError: Can cai pypdf de extract PDF that: pip install pypdf
```

The active `python` executable was resolved from a sibling virtualenv and did not provide `pip`:

```text
No module named pip
```

## Root Cause

The repository lists `pypdf` in `requirements.txt`, but the active interpreter is not a fully provisioned project environment. PDF extraction cannot rely on installing dependencies during restricted execution.

## Verified Solution

Keep `pypdf` as the preferred extraction backend when installed, but make conversion degrade to `markitdown` or a deterministic placeholder Markdown when PDF text extraction dependencies are unavailable. This lets indexing, retrieval, and tests proceed while making the missing extraction quality explicit in the standardized Markdown.

## Paths To Avoid

- Do not repeatedly run `python -m src.task3_convert_markdown` without changing the conversion fallback or installing dependencies.
- Do not assume `python -m pip` exists in this environment.
- Do not silently write binary PDF bytes as Markdown.

## Follow-Up

For production-quality PDF extraction, create a clean virtualenv and install `requirements.txt`, or configure the Mistral OCR pilot and compare extraction quality before replacing the baseline converter.
