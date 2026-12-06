"""Unit tests for the multi-model Q&A router demo.

Everything runs with stub LLMs and stub agents — no GEMINI_API_KEY and no
live network calls are needed. Run:  pytest -q
"""

import os
import sys

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import router_demo
from router_demo import (
    DOMAINS,
    ROUTER_SYSTEM_PROMPT,
    SYNTHESIS_SYSTEM_PROMPT,
    Classification,
    RouterOutput,
    build_graph,
    get_llm,
    run_question,
    wikipedia_search,
)


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

class StubLLM:
    """Fake LLM: structured output returns fixed classifications, invoke()
    returns a canned synthesis text."""

    def __init__(self, classifications, synthesis_text):
        self._classifications = classifications
        self._synthesis_text = synthesis_text

    def with_structured_output(self, schema):
        assert schema is RouterOutput
        return RunnableLambda(
            lambda _: RouterOutput(classifications=self._classifications)
        )

    def invoke(self, messages):
        return AIMessage(content=self._synthesis_text)


def stub_agent_factory(answers, calls=None):
    """Return a factory producing stub agents that answer with canned text.

    `answers`: dict domain -> answer text. `calls` (optional list) records
    which domains were actually invoked.
    """

    def factory(llm, domain, system_prompt):
        class StubAgent:
            def invoke(self, state):
                if calls is not None:
                    calls.append(domain)
                return {"messages": [AIMessage(content=answers[domain])]}

        return StubAgent()

    return factory


# ---------------------------------------------------------------------------
# Routing / graph behaviour
# ---------------------------------------------------------------------------

def test_routing_invokes_only_relevant_specialists():
    calls = []
    llm = StubLLM(
        classifications=[
            Classification(domain="sports", sub_question="من فاز بكأس العالم 2022؟"),
            Classification(domain="history", sub_question="تاريخ كأس العالم"),
        ],
        synthesis_text="الإجابة النهائية: الأرجنتين.\nالمصادر: الكورة.\nالثقة: عالية.",
    )
    answers = {
        "sports": "فازت الأرجنتين بكأس العالم 2022.",
        "history": "أُقيمت البطولة في قطر عام 2022.",
    }
    graph = build_graph(llm, agent_factory=stub_agent_factory(answers, calls))
    state = run_question(graph, "من فاز بكأس العالم 2022؟")

    assert sorted(calls) == ["history", "sports"]
    assert state["consulted"] == ["الكورة", "التاريخ"]
    assert "الأرجنتين" in state["final_answer"]
    sources = [r["source"] for r in state["results"]]
    assert sources == ["الكورة", "التاريخ"] or sorted(sources) == ["التاريخ", "الكورة"]


def test_no_relevant_domain_goes_straight_to_synthesis():
    calls = []
    llm = StubLLM(
        classifications=[],
        synthesis_text="unused",
    )
    graph = build_graph(
        llm, agent_factory=stub_agent_factory({}, calls)
    )
    state = run_question(graph, "كيف أصلح سيارتي؟")

    assert calls == []
    assert state["consulted"] == []
    assert state["results"] == []
    assert "لم أجد مجالًا متخصصًا" in state["final_answer"]


def test_duplicate_domains_are_deduped():
    calls = []
    llm = StubLLM(
        classifications=[
            Classification(domain="science", sub_question="ما هو الجاذبية؟"),
            Classification(domain="science", sub_question="اشرح الجاذبية"),
        ],
        synthesis_text="الإجابة النهائية: الجاذبية قوة جذب.\nالمصادر: العلوم.\nالثقة: عالية.",
    )
    graph = build_graph(
        llm,
        agent_factory=stub_agent_factory(
            {"science": "الجاذبية قوة تجذب الأجسام."}, calls
        ),
    )
    state = run_question(graph, "ما هي الجاذبية؟")
    assert calls == ["science"]
    assert state["consulted"] == ["العلوم"]


# ---------------------------------------------------------------------------
# Synthesis (judge) behaviour
# ---------------------------------------------------------------------------

def test_synthesis_disagreement_is_reported_not_hidden():
    """When specialists conflict, the final answer must say so."""
    llm = StubLLM(
        classifications=[
            Classification(domain="sports", sub_question="من الهداف؟"),
            Classification(domain="history", sub_question="من الهداف؟"),
        ],
        synthesis_text=(
            "الإجابة النهائية: يوجد تضارب بين المتخصصين: الكورة تقول X "
            "بينما التاريخ يقول Y، والأرجح X لأن المصدر أحدث.\n"
            "المصادر: الكورة، التاريخ.\nالثقة: متوسطة."
        ),
    )
    answers = {
        "sports": "الهداف هو X.",
        "history": "الهداف هو Y.",
    }
    graph = build_graph(llm, agent_factory=stub_agent_factory(answers))
    state = run_question(graph, "من هو هداف البطولة؟")
    assert "تضارب" in state["final_answer"]


def test_synthesis_list_content_is_rendered_as_plain_text():
    """Gemini can return the judge answer as a list of blocks (text plus
    non-text blocks such as a thought signature). Only the text must
    reach the UI — never raw JSON or the signature."""
    llm = StubLLM(
        classifications=[
            Classification(domain="sports", sub_question="من فاز بكأس العالم 2022؟"),
        ],
        synthesis_text=[
            {"type": "text", "text": "الإجابة النهائية: الأرجنتين.\nالمصادر: الكورة.\nالثقة: عالية."},
            {"type": "thought_signature", "thought_signature": "x" * 80},
        ],
    )
    graph = build_graph(
        llm,
        agent_factory=stub_agent_factory(
            {"sports": "فازت الأرجنتين بكأس العالم 2022."}
        ),
    )
    state = run_question(graph, "من فاز بكأس العالم 2022؟")
    assert isinstance(state["final_answer"], str)
    assert "الأرجنتين" in state["final_answer"]
    assert "thought_signature" not in state["final_answer"]
    assert "x" * 80 not in state["final_answer"]


def test_synthesis_prompt_requires_disagreement_handling():
    assert "تضارب" in SYNTHESIS_SYSTEM_PROMPT
    assert "الثقة" in SYNTHESIS_SYSTEM_PROMPT
    assert "المصادر" in SYNTHESIS_SYSTEM_PROMPT
    assert "Never silently pick one side" in SYNTHESIS_SYSTEM_PROMPT


def test_router_prompt_restricts_to_five_domains():
    for domain in ("sports", "medicine", "science", "history", "geography"):
        assert domain in ROUTER_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Specialist prompts
# ---------------------------------------------------------------------------

def test_specialist_prompts_are_domain_specific():
    assert len(DOMAINS) == 5
    for domain, info in DOMAINS.items():
        prompt = info["system_prompt"]
        assert "wikipedia_search" in prompt
        assert "ONLY" in prompt
        assert info["label_ar"]
        assert info["label_en"]


def test_specialist_prompts_cover_all_domains():
    assert set(DOMAINS) == {
        "sports",
        "medicine",
        "science",
        "history",
        "geography",
    }


# ---------------------------------------------------------------------------
# Wikipedia tool (network mocked)
# ---------------------------------------------------------------------------

class _FakeResp:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


def test_wikipedia_tool_returns_summary(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None):
        if "w/api.php" in url:
            return _FakeResp(
                {"query": {"search": [{"title": "الأرجنتين"}]}}
            )
        return _FakeResp(
            {
                "extract": "الأرجنتين دولة في أمريكا الجنوبية.",
                "content_urls": {
                    "desktop": {"page": "https://ar.wikipedia.org/wiki/الأرجنتين"}
                },
            }
        )

    monkeypatch.setattr(router_demo.requests, "get", fake_get)
    out = wikipedia_search.invoke("الأرجنتين")
    assert "الأرجنتين دولة في أمريكا الجنوبية" in out
    assert "ar.wikipedia.org" in out


def test_wikipedia_tool_no_article(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None):
        return _FakeResp({"query": {"search": []}})

    monkeypatch.setattr(router_demo.requests, "get", fake_get)
    out = wikipedia_search.invoke("xyzqqq-not-a-thing")
    assert "no article found" in out


# ---------------------------------------------------------------------------
# LLM factory / key handling
# ---------------------------------------------------------------------------

def test_get_llm_requires_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
        get_llm()


def test_get_llm_uses_env_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    llm = get_llm()
    assert llm.model == "gemini-3.8-flash"


def test_get_llm_sets_timeout(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    llm = get_llm()
    assert llm.timeout == 60


# ---------------------------------------------------------------------------
# Hang fix (regression: 2026-12-06 morning retest hung ~11 min, no error)
# ---------------------------------------------------------------------------

def test_run_question_times_out_on_hung_graph():
    """A stalled graph must raise TimeoutError instead of spinning forever."""
    import time

    class HungGraph:
        def invoke(self, *a, **k):
            time.sleep(30)
            return {}

    with pytest.raises(TimeoutError):
        run_question(HungGraph(), "سؤال؟", timeout=0.5)


def test_run_question_propagates_graph_errors():
    """Errors inside the graph (e.g. a 429) must reach the caller so the
    UI can show a clear message instead of hanging."""

    class FailingGraph:
        def invoke(self, *a, **k):
            raise RuntimeError("429 Resource exhausted")

    with pytest.raises(RuntimeError, match="429"):
        run_question(FailingGraph(), "سؤال؟", timeout=5)


# ---------------------------------------------------------------------------
# Graph structure / files
# ---------------------------------------------------------------------------

def test_graph_has_all_nodes():
    llm = StubLLM(classifications=[], synthesis_text="x")
    graph = build_graph(llm, agent_factory=stub_agent_factory({}))
    nodes = set(graph.nodes)
    for expected in (
        "classify",
        "synthesize",
        "sports",
        "medicine",
        "science",
        "history",
        "geography",
    ):
        assert expected in nodes, f"missing node {expected}"


def test_app_and_module_compile():
    import py_compile

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("router_demo.py", "app.py"):
        py_compile.compile(
            os.path.join(base, name), doraise=True
        )
