# Day 08 RAG Pipeline - Project Notes

## Goal

Finish the individual RAG pipeline, group chatbot/evaluation deliverables, and bonus items with minimum changes to the existing skeleton code.

## Data Sources

### Legal documents

### News articles

## Implementation Choices

- Keep public functions from the assignment unchanged.
- Use local JSON cache in `data/index/chunks.json` instead of requiring Docker/Weaviate.
- Use `sentence-transformers/all-MiniLM-L6-v2` when available; otherwise use deterministic hashing embeddings.
- Use BM25 as default lexical search and TF-IDF as the bonus lexical alternative.
- Use hybrid retrieval: dense semantic search plus sparse BM25 search.
- Use RRF fusion by default; optional alpha weighting is available through `FUSION_METHOD=alpha` and `FUSION_ALPHA=0.5`.
- Use metadata pre-filtering for legal/news/criminal-law queries.
- Use PageIndex when `PAGEINDEX_API_KEY` and `PAGEINDEX_INDEX_ID` are configured; otherwise use a local fallback marked as `source="pageindex"`.
- Use OpenRouter through OpenAI-compatible client when `OPENROUTER_API_KEY` is configured; otherwise return an extractive citation fallback.
- HyDE query expansion is available with `HYDE_ENABLED=1`; it uses OpenRouter to create a short hypothetical document before semantic retrieval.
- Multi-Query and rule-based Query Expansion are implemented in `src/task9_retrieval_pipeline.py`.
- Self-correction runs before answers are shown to users. The UI displays a safe `<thought_process>` summary, not raw private chain-of-thought.

## Runbook

```bash
python -m src.task1_collect_legal_docs
python -m src.task2_crawl_news
python -m src.task3_convert_markdown
python -m src.task4_chunking_indexing
python -m pytest tests/test_individual.py -v
streamlit run app.py
```

## Bonus Checklist

- TF-IDF lexical search implemented in `src/task6_lexical_search.py`.
- HyDE implemented in `src/task9_retrieval_pipeline.py` and enabled by `HYDE_ENABLED=1`.
- Conversation memory target: Streamlit app keeps chat history in session state.
- UI/UX target: show answer, sources, scores, and snippets.
- Deploy target: Hugging Face Spaces with `OPENROUTER_API_KEY` and PageIndex secrets.