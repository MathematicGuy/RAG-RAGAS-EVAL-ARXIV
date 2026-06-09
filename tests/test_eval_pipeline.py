import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from group_project.evaluation import eval_pipeline as ep


def _sample_item() -> dict:
    return {
        "question": "ReAct kết hợp những năng lực nào?",
        "expected_answer": "ReAct kết hợp reasoning traces với actions.",
        "expected_context": "ReAct paper, Abstract",
    }


def _sample_source(content: str = "ReAct combines reasoning traces and task-specific actions.") -> dict:
    return {
        "content": content,
        "metadata": {"source": "fake.md", "timings": {"retrieve_ms": 12.0}},
        "score": 0.9,
    }


def _install_fake_ragas(monkeypatch, metric_rows=None, evaluate_error=None):
    datasets_mod = types.ModuleType("datasets")

    class FakeDataset:
        @staticmethod
        def from_list(rows):
            return rows

    datasets_mod.Dataset = FakeDataset

    ragas_mod = types.ModuleType("ragas")

    class FakePandasRow:
        def __init__(self, row):
            self._row = row

        def to_dict(self):
            return dict(self._row)

    class FakeILoc:
        def __init__(self, rows):
            self._rows = rows

        def __getitem__(self, idx):
            return FakePandasRow(self._rows[idx])

    class FakeFrame:
        def __init__(self, rows):
            self._rows = rows
            self.iloc = FakeILoc(rows)

        def __len__(self):
            return len(self._rows)

    class FakeResult:
        def to_pandas(self):
            return FakeFrame(metric_rows or [])

    def fake_evaluate(dataset, metrics):
        if evaluate_error:
            raise evaluate_error
        return FakeResult()

    ragas_mod.evaluate = fake_evaluate

    metrics_mod = types.ModuleType("ragas.metrics")
    metrics_mod.faithfulness = object()
    metrics_mod.answer_relevancy = object()
    metrics_mod.context_precision = object()
    metrics_mod.context_recall = object()
    ragas_mod.__path__ = []
    ragas_mod.metrics = metrics_mod

    monkeypatch.setitem(sys.modules, "datasets", datasets_mod)
    monkeypatch.setitem(sys.modules, "ragas", ragas_mod)
    monkeypatch.setitem(sys.modules, "ragas.metrics", metrics_mod)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(ep, "_patch_mistralai_top_level_export", lambda: None)


def test_load_golden_dataset_returns_required_schema():
    dataset = ep.load_golden_dataset()

    assert isinstance(dataset, list)
    assert dataset
    assert len(dataset) >= 15
    for item in dataset:
        assert {"question", "expected_answer", "expected_context"} <= set(item)
        assert item["question"]
        assert item["expected_answer"]
        assert item["expected_context"]


def test_overlap_score_handles_empty_inputs():
    assert ep._overlap_score("", "") == 0.0
    assert ep._overlap_score("abc", "xyz") == 0.0

    score = ep._overlap_score("reasoning actions", "reasoning traces")
    assert 0.0 < score < 1.0


def test_local_score_case_returns_all_metrics():
    scores = ep._local_score_case(_sample_item(), "ReAct uses reasoning and actions", [_sample_source()])

    expected = {"faithfulness", "answer_relevance", "context_recall", "context_precision", "average"}
    assert expected == set(scores)
    for value in scores.values():
        assert isinstance(value, float)
        assert 0.0 <= value <= 1.0


def test_temporary_env_restores_values(monkeypatch):
    monkeypatch.setenv("PAGEINDEX_FALLBACK_ENABLED", "original")
    monkeypatch.delenv("RAG_QUERY_MAX_VARIANTS", raising=False)

    with ep.temporary_env({"PAGEINDEX_FALLBACK_ENABLED": "0", "RAG_QUERY_MAX_VARIANTS": "1"}):
        assert os.getenv("PAGEINDEX_FALLBACK_ENABLED") == "0"
        assert os.getenv("RAG_QUERY_MAX_VARIANTS") == "1"

    assert os.getenv("PAGEINDEX_FALLBACK_ENABLED") == "original"
    assert os.getenv("RAG_QUERY_MAX_VARIANTS") is None


def test_compare_configs_uses_all_supplied_configs(monkeypatch):
    configs = [{"name": "a", "env": {}}, {"name": "b", "env": {}}]

    def fake_evaluate_config(dataset, config, use_ragas=True):
        return {"name": config["name"], "rows": dataset, "evaluator": str(use_ragas)}

    monkeypatch.setattr(ep, "evaluate_config", fake_evaluate_config)

    result = ep.compare_configs(golden_dataset=[_sample_item()], configs=configs, use_ragas=False)

    assert set(result) == {"a", "b"}
    assert result["a"]["evaluator"] == "False"
    assert result["b"]["evaluator"] == "False"


def test_pageindex_disabled_in_default_configs():
    configs = [ep.BASELINE_CONFIG, ep.OPTIMIZED_CONFIG, ep.HYDE_CONFIG, ep.JINA_LATE_CHUNKING_CONFIG]

    for config in configs:
        assert config["env"]["PAGEINDEX_FALLBACK_ENABLED"] == "0"


def test_run_pipeline_case_with_generation(monkeypatch):
    def fake_generate_with_citation(query, top_k=5):
        return {
            "answer": "Câu trả lời có trích dẫn.",
            "sources": [_sample_source()],
            "timings": {"llm_ms": 25.0},
        }

    monkeypatch.setattr(ep, "generate_with_citation", fake_generate_with_citation)

    row = ep._run_pipeline_case(_sample_item(), top_k=3, generate=True)

    assert row["question"] == _sample_item()["question"]
    assert row["answer"] == "Câu trả lời có trích dẫn."
    assert row["contexts"] == [_sample_source()["content"]]
    assert row["ground_truth"] == _sample_item()["expected_answer"]
    assert row["sources"] == [_sample_source()]
    assert row["latency_ms"] >= 0.0
    assert row["timings"] == {"llm_ms": 25.0}


def test_run_pipeline_case_without_generation(monkeypatch):
    sources = [_sample_source("Nguồn đầu tiên."), _sample_source("Nguồn thứ hai.")]
    monkeypatch.setattr(ep, "retrieve", lambda query, top_k=5: sources)

    row = ep._run_pipeline_case(_sample_item(), top_k=2, generate=False)

    assert row["answer"] == "Nguồn đầu tiên."
    assert row["contexts"] == ["Nguồn đầu tiên.", "Nguồn thứ hai."]
    assert row["sources"] == sources
    assert row["timings"] == {"retrieve_ms": 12.0}


def test_ragas_unavailable_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    assert ep._ragas_available() is False
    assert ep.RAGAS_IMPORT_ERROR == "missing_openai_or_openrouter_api_key"


def test_ragas_unavailable_missing_langchain_community(monkeypatch):
    original_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "ragas" or name.startswith("ragas."):
            raise ModuleNotFoundError("No module named 'langchain_community.chat_models.vertexai'")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("builtins.__import__", fake_import)

    rows = [{"question": "q", "answer": "a", "contexts": [], "ground_truth": "g"}]
    scored, evaluator = ep._evaluate_rows_with_ragas(rows)

    assert evaluator.startswith("ragas_unavailable:")
    assert "langchain_community.chat_models.vertexai" in scored[0]["ragas_error"]


def test_mistralai_patch_does_not_crash(monkeypatch):
    monkeypatch.delitem(sys.modules, "mistralai", raising=False)
    monkeypatch.delitem(sys.modules, "mistralai.client", raising=False)
    ep._patch_mistralai_top_level_export()

    mistralai_mod = types.ModuleType("mistralai")
    client_mod = types.ModuleType("mistralai.client")

    class Mistral:
        pass

    client_mod.Mistral = Mistral
    monkeypatch.setitem(sys.modules, "mistralai", mistralai_mod)
    monkeypatch.setitem(sys.modules, "mistralai.client", client_mod)

    ep._patch_mistralai_top_level_export()

    assert mistralai_mod.Mistral is Mistral


def test_ragas_runtime_error_falls_back(monkeypatch):
    _install_fake_ragas(monkeypatch, evaluate_error=RuntimeError("judge failed"))

    rows = [{"question": "q", "answer": "a", "contexts": ["c"], "ground_truth": "g"}]
    scored, evaluator = ep._evaluate_rows_with_ragas(rows)

    assert evaluator.startswith("ragas_error:RuntimeError")
    assert scored[0]["ragas_error"] == "RuntimeError"


def test_evaluate_rows_with_ragas_success_maps_metrics(monkeypatch):
    _install_fake_ragas(
        monkeypatch,
        metric_rows=[
            {
                "faithfulness": 0.8,
                "answer_relevancy": 0.7,
                "context_precision": 0.6,
                "context_recall": 0.5,
            }
        ],
    )

    rows = [{"question": "q", "answer": "a", "contexts": ["c"], "ground_truth": "g"}]
    scored, evaluator = ep._evaluate_rows_with_ragas(rows)

    assert evaluator == "ragas"
    assert scored[0]["answer_relevance"] == 0.7
    assert scored[0]["average"] == pytest.approx((0.8 + 0.7 + 0.6 + 0.5) / 4)


def test_evaluate_config_summary(monkeypatch):
    items = [_sample_item(), _sample_item()]

    def fake_run_pipeline_case(item, top_k=5, generate=True):
        return {
            "question": item["question"],
            "answer": "answer",
            "contexts": ["context"],
            "ground_truth": item["expected_answer"],
            "expected_context": item["expected_context"],
            "sources": [_sample_source()],
            "latency_ms": 100.0,
            "timings": {},
        }

    def fake_evaluate_rows_with_ragas(rows):
        for row in rows:
            row.update(
                {
                    "faithfulness": 1.0,
                    "answer_relevance": 0.5,
                    "context_recall": 0.25,
                    "context_precision": 0.75,
                    "average": 0.625,
                }
            )
        return rows, "ragas"

    monkeypatch.setattr(ep, "_run_pipeline_case", fake_run_pipeline_case)
    monkeypatch.setattr(ep, "_evaluate_rows_with_ragas", fake_evaluate_rows_with_ragas)

    result = ep.evaluate_config(items, {"name": "test_config", "env": {"PAGEINDEX_FALLBACK_ENABLED": "0"}}, use_ragas=True)

    assert result["name"] == "test_config"
    assert result["env"] == {"PAGEINDEX_FALLBACK_ENABLED": "0"}
    assert result["evaluator"] == "ragas"
    assert result["summary"]["faithfulness"] == 1.0
    assert result["summary"]["answer_relevance"] == 0.5
    assert result["summary"]["context_recall"] == 0.25
    assert result["summary"]["context_precision"] == 0.75
    assert result["summary"]["average"] == 0.625
    assert result["summary"]["latency_ms"] == 100.0
    assert len(result["rows"]) == 2


def test_export_results_writes_markdown_and_json(monkeypatch, tmp_path):
    results_path = tmp_path / "results.md"
    raw_path = tmp_path / "ragas_results.json"
    monkeypatch.setattr(ep, "RESULTS_PATH", results_path)
    monkeypatch.setattr(ep, "RAW_RESULTS_PATH", raw_path)

    comparison = {
        "baseline": {
            "summary": {
                "faithfulness": 0.1,
                "answer_relevance": 0.2,
                "context_recall": 0.3,
                "context_precision": 0.4,
                "average": 0.25,
                "latency_ms": 12.0,
            },
            "evaluator": "local_overlap",
            "rows": [
                {
                    "question": "Q?",
                    "faithfulness": 0.1,
                    "answer_relevance": 0.2,
                    "context_recall": 0.3,
                    "context_precision": 0.4,
                    "latency_ms": 12.0,
                    "average": 0.25,
                }
            ],
        }
    }

    ep.export_results(comparison)

    assert results_path.exists()
    assert raw_path.exists()
    assert json.loads(raw_path.read_text(encoding="utf-8")) == comparison

    markdown = results_path.read_text(encoding="utf-8")
    assert "# RAG Evaluation Results" in markdown
    assert "baseline" in markdown
    assert "## Evaluator" in markdown
    assert "## Worst Performers" in markdown
    assert "PageIndex is not part of the default evaluation configs" in markdown


@pytest.mark.integration
def test_eval_pipeline_main_smoke_no_ragas():
    if os.getenv("RUN_EVAL_PIPELINE_INTEGRATION") != "1":
        pytest.skip("Set RUN_EVAL_PIPELINE_INTEGRATION=1 to run the full eval_pipeline CLI smoke test.")

    project_dir = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    env.pop("OPENROUTER_API_KEY", None)
    env["PAGEINDEX_FALLBACK_ENABLED"] = "0"

    result = subprocess.run(
        [sys.executable, "group_project/evaluation/eval_pipeline.py"],
        cwd=project_dir,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (project_dir / "group_project/evaluation/results.md").exists()
    assert (project_dir / "group_project/evaluation/ragas_results.json").exists()
