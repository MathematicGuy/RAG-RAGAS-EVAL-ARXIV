# Scientific Paper RAG + RAGAS Clean Architecture Workflow

## Purpose

This project now treats local scientific PDFs as the default corpus. v1 ingests papers from `data/landing/research`, converts them to Markdown under `data/standardized/research`, builds a local JSON index, retrieves evidence chunks, generates cited answers, and evaluates groundedness with RAGAS when available.

The public task interfaces stay stable:

- `convert_all()`
- `semantic_search(...)`
- `lexical_search(...)`
- `retrieve(...)`
- `generate_with_citation(...)`
- `compare_configs(...)`

The internal domain language is paper-oriented: `PaperDocument`, `PaperMetadata`, `PaperSection`, `EvidenceChunk`, `ScientificQuestion`, `EvalCase`, `EvalRun`, and `PipelineConfig`.

## Layers

### Corpus Layer

Owns raw paper files. v1 uses local PDFs in `data/landing/research`; the implementation also tolerates PDFs that were placed in `data/standardized/research` before this refactor.

Main seam: corpus source. Local PDFs are the active adapter. arXiv URL ingestion is a later adapter and must not leak into retrieval, prompt, UI, or tests.

### Standardization Layer

Converts PDFs to Markdown and normalizes paper metadata: title, authors, year, DOI, arXiv ID, citation label, and source file. The deep interface is `src/research_corpus.py`; task-level conversion remains in `src/task3_convert_markdown.py`.

Main seam: PDF-to-Markdown extraction. Baseline extraction uses `pypdf`/`markitdown`; OCR can be compared later without changing retrieval or generation contracts.

### Indexing Layer

Reads standardized Markdown, classifies `data/standardized/research/*.md` as `type="research"`, splits papers into section-aware chunks, embeds chunks, and saves a local JSON index.

Main seam: chunking. Recursive chunking is the fallback; section-aware paper chunking adds `section` metadata; Jina late chunking remains optional through `CHUNKING_METHOD=jina_late`.

### Retrieval Layer

Runs dense retrieval, lexical retrieval, fusion, and reranking. The router defaults scientific questions to `{"type": "research"}` and expands research terms such as abstract, method, dataset, experiment, result, limitation, citation, author, year, DOI, and arXiv.

Main seam: retriever. Dense, BM25/TF-IDF, hybrid fusion, PageIndex fallback, and rerankers remain interchangeable behind `retrieve(...)`.

### Generation Layer

Builds an answer from retrieved `EvidenceChunk`s only. Each factual claim must cite a paper-style label such as `[Author et al., Year]` or `[Paper Title]`. If evidence is missing, the answer states what cannot be verified from the current papers and suggests checking the PDF, DOI, arXiv record, or relevant paper section.

Main seam: generation policy. Citation and graceful-degradation rules live in the generation prompt and fallback answer, not in UI code.

### Evaluation Layer

Uses RAGAS metrics focused on groundedness: faithfulness, answer relevancy, context precision, and context recall. If RAGAS or judge credentials are unavailable, local overlap metrics provide a deterministic fallback. `golden_dataset.json` keeps the compatible fields `question`, `expected_answer`, and `expected_context`, with optional paper diagnostic metadata.

Main seam: evaluator. RAGAS and local fallback share the same row schema, so config comparison and UI rendering stay unchanged.

### UI Layer

Streamlit exposes chat, golden Q&A generation, RAGAS evaluation, latency comparison, and PDF quality diagnostics. UI text describes paper evidence and paper configs; it does not encode retrieval routing or generation policy.

## Workflow Diagrams

### Ingestion

```text
Local PDFs
data/landing/research/*.pdf
        |
        v
convert_research_papers()
        |
        v
PDF text extraction + PaperMetadata normalization
        |
        v
data/standardized/research/*.md
        |
        v
read_markdown_documents(type="research")
        |
        v
section-aware chunks + embeddings
        |
        v
data/index/chunks*.json
```

### Chat

```text
ScientificQuestion
        |
        v
rag_tool_router()
filters={"type": "research"}
        |
        v
query variants + research synonyms
        |
        v
dense search + lexical search
        |
        v
fusion + rerank
        |
        v
EvidenceChunk[]
        |
        v
generate_with_citation()
        |
        v
cited scientific answer or unverifiable-answer fallback
```

### RAGAS Evaluation

```text
EvalCase[]
golden_dataset.json
        |
        v
PipelineConfig A/B/C
        |
        v
generate_with_citation()
        |
        v
answer + contexts + timings
        |
        v
RAGAS metrics if available
        |
        +----> local overlap fallback if unavailable
        |
        v
EvalRun summary + rows
results.md + ragas_results.json
```

## Module Depth, Leverage, And Locality

The corpus source seam is deep because future arXiv ingestion should only add a new adapter that returns local paper files or standardized paper records. Retrieval, generation, and evaluation should not know whether a paper came from a local PDF or an arXiv URL.

The chunking seam is deep because the rest of the pipeline consumes `EvidenceChunk` metadata. Switching from recursive chunks to section-aware chunks or Jina late chunking should change chunk creation and embedding metadata only.

The retriever seam is deep because `retrieve(...)` hides dense, sparse, fusion, fallback, and reranking choices. UI and generation only need ranked evidence.

The evaluator seam is deep because `compare_configs(...)` returns the same summary/row shape whether metrics come from RAGAS or local overlap fallback.

The generation seam is intentionally local: citation style, unverifiable-answer language, and prompt-injection handling live in `task10_generation.py`, so scientific-answer policy does not spread into tests or Streamlit pages.

## Later Feature: arXiv Adapter

arXiv URL ingestion is not implemented in v1. The later adapter should:

1. Accept arXiv URLs or IDs.
2. Resolve metadata through the arXiv API.
3. Download the PDF into the corpus layer.
4. Reuse the existing standardization, indexing, retrieval, generation, and evaluation layers.

The adapter should not introduce arXiv-specific conditionals into `retrieve(...)`, `generate_with_citation(...)`, or Streamlit pages. It should produce the same `PaperDocument`/`PaperMetadata` shape as local PDFs.
