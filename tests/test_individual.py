"""Research-paper RAG pipeline tests."""

import json
import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"
sys.path.insert(0, str(PROJECT_DIR))


class TestTask1ResearchCorpus(unittest.TestCase):
    def test_landing_research_dir_exists(self):
        research_dir = DATA_DIR / "landing" / "research"
        self.assertTrue(research_dir.exists(), f"Thư mục không tồn tại: {research_dir}")

    def test_has_local_research_pdfs(self):
        research_dir = DATA_DIR / "landing" / "research"
        pdfs = [path for path in research_dir.iterdir() if path.suffix.lower() == ".pdf"]
        self.assertGreaterEqual(len(pdfs), 2, f"Cần tối thiểu 2 PDF research, hiện có {len(pdfs)}")
        for path in pdfs:
            self.assertGreater(path.stat().st_size, 1024, f"File {path.name} quá nhỏ")


class TestTask2CompatibilityCollectors(unittest.TestCase):
    def test_legacy_collectors_still_import(self):
        from src.task1_collect_legal_docs import collect_legal_docs
        from src.task2_crawl_news import crawl_all

        self.assertTrue(callable(collect_legal_docs))
        self.assertTrue(callable(crawl_all))


class TestTask3Conversion(unittest.TestCase):
    def test_convert_research_papers_function_exists(self):
        from src.task3_convert_markdown import convert_all, convert_research_papers

        self.assertTrue(callable(convert_research_papers))
        self.assertTrue(callable(convert_all))

    def test_standardized_research_markdown_exists(self):
        std_dir = DATA_DIR / "standardized" / "research"
        self.assertTrue(std_dir.exists(), f"Thư mục không tồn tại: {std_dir}")
        md_files = list(std_dir.glob("*.md"))
        if not md_files:
            self.skipTest("Chưa có markdown research; chạy convert_all() để tạo.")
        for path in md_files[:2]:
            self.assertGreater(len(path.read_text(encoding="utf-8")), 200)


class TestTask4Chunking(unittest.TestCase):
    def _import_task4(self):
        from src.task4_chunking_indexing import CHUNK_OVERLAP, CHUNK_SIZE, chunk_documents, load_documents

        return load_documents, chunk_documents, CHUNK_SIZE, CHUNK_OVERLAP

    def test_config_documented(self):
        _, _, chunk_size, chunk_overlap = self._import_task4()
        self.assertGreater(chunk_size, 0)
        self.assertGreater(chunk_overlap, 0)
        self.assertLess(chunk_overlap, chunk_size)

    def test_load_documents_classifies_research(self):
        load_documents, _, _, _ = self._import_task4()
        docs = load_documents()
        if not docs:
            self.skipTest("Không có documents để test")
        self.assertTrue(any(doc["metadata"].get("type") == "research" for doc in docs))

    def test_research_chunks_have_metadata(self):
        load_documents, chunk_documents, _, _ = self._import_task4()
        docs = [doc for doc in load_documents() if doc["metadata"].get("type") == "research"]
        if not docs:
            self.skipTest("Không có research documents")
        chunks = chunk_documents(docs[:1])
        self.assertGreater(len(chunks), 0)
        meta = chunks[0]["metadata"]
        self.assertEqual(meta.get("type"), "research")
        self.assertIn("source_label", meta)
        self.assertIn("chunk_index", meta)


class TestTask5SemanticSearch(unittest.TestCase):
    def test_semantic_search_returns_ranked_results(self):
        from src.task5_semantic_search import semantic_search

        results = semantic_search("ReAct reasoning actions", top_k=3, filters={"type": "research"})
        self.assertIsInstance(results, list)
        self.assertLessEqual(len(results), 3)
        if len(results) >= 2:
            self.assertEqual([r["score"] for r in results], sorted([r["score"] for r in results], reverse=True))
        for result in results:
            self.assertEqual(result["metadata"].get("type"), "research")


class TestTask6LexicalSearch(unittest.TestCase):
    def test_lexical_search_returns_research_results(self):
        from src.task6_lexical_search import lexical_search

        results = lexical_search("RAGAS faithfulness context precision", top_k=3, filters={"type": "research"})
        self.assertIsInstance(results, list)
        self.assertLessEqual(len(results), 3)
        for result in results:
            self.assertIn("content", result)
            self.assertIn("score", result)
            self.assertEqual(result["metadata"].get("type"), "research")


class TestTask7Reranking(unittest.TestCase):
    def test_rerank_returns_scores(self):
        from src.task7_reranking import rerank

        candidates = [
            {"content": "ReAct combines reasoning and acting.", "score": 0.8, "metadata": {}},
            {"content": "RAGAS evaluates faithfulness.", "score": 0.6, "metadata": {}},
            {"content": "Unrelated document.", "score": 0.4, "metadata": {}},
        ]
        results = rerank("reasoning actions", candidates, top_k=2)
        self.assertLessEqual(len(results), 2)
        if results:
            self.assertIn("score", results[0])


class TestTask8PageIndexFallback(unittest.TestCase):
    def test_pageindex_search_returns_list(self):
        from src.task8_pageindex_vectorless import pageindex_search

        results = pageindex_search("research method", top_k=2, filters={"type": "research"})
        self.assertIsInstance(results, list)
        if results:
            self.assertEqual(results[0].get("source"), "pageindex")


class TestTask9RetrievalPipeline(unittest.TestCase):
    def test_router_defaults_to_research_filter(self):
        from src.task9_retrieval_pipeline import rag_tool_router

        plan = rag_tool_router("What method does ReAct use?")
        self.assertTrue(plan["use_rag"])
        self.assertEqual(plan["filters"], {"type": "research"})
        self.assertTrue(plan["domain"].startswith("research"))

    def test_retrieve_returns_research_results(self):
        from src.task9_retrieval_pipeline import retrieve

        results = retrieve("ReAct reasoning actions", top_k=3, score_threshold=0.0)
        self.assertIsInstance(results, list)
        self.assertLessEqual(len(results), 3)
        for result in results:
            self.assertIn("content", result)
            self.assertIn("score", result)
            self.assertIn(result.get("source"), ["hybrid", "pageindex"])
            self.assertEqual(result["metadata"].get("type"), "research")


class TestTask10Generation(unittest.TestCase):
    def test_format_context_includes_paper_metadata(self):
        from src.task10_generation import format_context

        chunks = [
            {
                "content": "ReAct combines reasoning and actions.",
                "score": 0.9,
                "metadata": {
                    "source": "ReAct.md",
                    "source_label": "Yao et al., 2023",
                    "type": "research",
                    "title": "ReAct",
                    "section": "Abstract",
                },
            }
        ]
        context = format_context(chunks)
        self.assertIn("Yao et al., 2023", context)
        self.assertIn("Section: Abstract", context)

    def test_generate_returns_answer_dict(self):
        from src.task10_generation import generate_with_citation

        result = generate_with_citation("ReAct paper dùng phương pháp gì?")
        self.assertIsInstance(result, dict)
        self.assertIn("answer", result)
        self.assertIsInstance(result["answer"], str)
        self.assertGreater(len(result["answer"]), 0)


class TestGoldenDataset(unittest.TestCase):
    def test_golden_dataset_schema(self):
        path = PROJECT_DIR / "group_project" / "evaluation" / "golden_dataset.json"
        dataset = json.loads(path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(dataset), 15)
        for item in dataset:
            self.assertLessEqual({"question", "expected_answer", "expected_context"}, set(item))
            self.assertTrue(item["question"])
            self.assertTrue(item["expected_answer"])
            self.assertTrue(item["expected_context"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
