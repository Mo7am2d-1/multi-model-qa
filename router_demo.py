"""Multi-model Q&A demo — LangChain/LangGraph router pattern.

Architecture (from the LangChain multi-agent router tutorial):
    classify the question  ->  route in parallel to specialist agents
    ->  synthesize with a final judge model that verifies and outputs
    the most accurate single answer.

Specialists (5 domains): sports, medicine, science, history, geography.
Each specialist is a LangChain agent with a domain-specific system prompt
and a Wikipedia lookup tool (Wikipedia REST API via requests).

The LLM is Google Gemini (gemini-3.8-flash) via langchain-google-genai.
The API key comes ONLY from the GEMINI_API_KEY environment variable —
never hardcode a key. Run without a key only through the mocked tests.

CLI usage:
    python router_demo.py "من فاز بكأس العالم 2022؟"
"""

import operator
import os
import sys
from typing import Annotated, Literal, TypedDict

import requests
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

MODEL_NAME = "gemini-3.8-flash"

# Timeouts (seconds) — the 2026-12-06 morning retest hung ~11 min with no
# error because nothing bounded the calls. Never let the UI spin forever.
LLM_TIMEOUT_SECONDS = 60    # a single Gemini call
RUN_TIMEOUT_SECONDS = 150   # one whole question, end to end
AGENT_RECURSION_LIMIT = 25  # cap agent tool-call loops

# ---------------------------------------------------------------------------
# Domains
# ---------------------------------------------------------------------------

DOMAINS = {
    "sports": {
        "label_ar": "الكورة",
        "label_en": "Sports",
        "system_prompt": (
            "You are an expert sports analyst and historian. "
            "Answer ONLY questions about sports (football/soccer, tournaments, "
            "players, teams, results, records). Use the wikipedia_search tool "
            "to ground every fact you state in a Wikipedia article and cite "
            "the article you used. If the question is outside sports, say so "
            "briefly and do not guess. Answer in the same language as the "
            "question (Arabic if the question is in Arabic)."
        ),
    },
    "medicine": {
        "label_ar": "الطب",
        "label_en": "Medicine",
        "system_prompt": (
            "You are an expert medical information assistant. "
            "Answer ONLY questions about medicine and health (diseases, "
            "symptoms, treatments, anatomy, drugs, prevention). Use the "
            "wikipedia_search tool to ground every fact you state in a "
            "Wikipedia article and cite the article you used. Never give a "
            "personal diagnosis or a treatment plan for a specific person; "
            "give general information and advise seeing a doctor when "
            "relevant. If the question is outside medicine, say so briefly "
            "and do not guess. Answer in the same language as the question "
            "(Arabic if the question is in Arabic)."
        ),
    },
    "science": {
        "label_ar": "العلوم",
        "label_en": "Science",
        "system_prompt": (
            "You are an expert scientist. Answer ONLY questions about science "
            "(physics, chemistry, biology, astronomy, mathematics, technology). "
            "Use the wikipedia_search tool to ground every fact you state in a "
            "Wikipedia article and cite the article you used. If the question "
            "is outside science, say so briefly and do not guess. Answer in "
            "the same language as the question (Arabic if the question is in "
            "Arabic)."
        ),
    },
    "history": {
        "label_ar": "التاريخ",
        "label_en": "History",
        "system_prompt": (
            "You are an expert historian. Answer ONLY questions about history "
            "(events, people, civilizations, wars, dates, causes and results). "
            "Use the wikipedia_search tool to ground every fact you state in a "
            "Wikipedia article and cite the article you used. If the question "
            "is outside history, say so briefly and do not guess. Answer in "
            "the same language as the question (Arabic if the question is in "
            "Arabic)."
        ),
    },
    "geography": {
        "label_ar": "الجغرافيا",
        "label_en": "Geography",
        "system_prompt": (
            "You are an expert geographer. Answer ONLY questions about "
            "geography (countries, capitals, rivers, mountains, climate, maps, "
            "populations). Use the wikipedia_search tool to ground every fact "
            "you state in a Wikipedia article and cite the article you used. "
            "If the question is outside geography, say so briefly and do not "
            "guess. Answer in the same language as the question (Arabic if the "
            "question is in Arabic)."
        ),
    },
}

DomainId = Literal["sports", "medicine", "science", "history", "geography"]

ROUTER_SYSTEM_PROMPT = (
    "You are a router. Classify the user's question into one or more of "
    "these domains: sports, medicine, science, history, geography. "
    "For each relevant domain, write a short targeted sub-question that the "
    "specialist of that domain should answer. Include ONLY domains that are "
    "genuinely relevant to the question. If the question does not belong to "
    "any of the five domains, return an empty list. "
    "Write sub-questions in the same language as the user's question."
)

SYNTHESIS_SYSTEM_PROMPT = (
    "You are the final judge model. You receive the original question and "
    "answers from domain specialists, each labelled with its domain. "
    "Your job:\n"
    "1. Compare the specialists' answers. Keep only facts that are supported "
    "by at least one specialist, and say which specialist each fact came from.\n"
    "2. If the specialists AGREE, give one consolidated answer.\n"
    "3. If the specialists DISAGREE or contradict each other, say so "
    "explicitly (use the word 'تضارب' / conflict), explain what each side "
    "says, and state which answer is more likely correct and why. "
    "Never silently pick one side and hide the disagreement.\n"
    "4. Never add facts that no specialist provided.\n"
    "5. End with three sections, in Arabic:\n"
    "   - 'الإجابة النهائية:' the single final answer\n"
    "   - 'المصادر:' the domains consulted and the Wikipedia articles cited\n"
    "   - 'الثقة:' high / medium / low, with one sentence explaining why\n"
    "Answer in the same language as the original question "
    "(Arabic if the question is in Arabic)."
)


# ---------------------------------------------------------------------------
# Wikipedia tool (REST API via requests; Arabic first, English fallback)
# ---------------------------------------------------------------------------

def _wikipedia_search_raw(query: str, lang: str):
    """Return (title, extract, url) of the top hit, or None."""
    api = f"https://{lang}.wikipedia.org/w/api.php"
    resp = requests.get(
        api,
        params={
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": query,
            "srlimit": 3,
        },
        headers={"User-Agent": "multi-model-qa-demo/1.0"},
        timeout=15,
    )
    resp.raise_for_status()
    hits = resp.json().get("query", {}).get("search", [])
    if not hits:
        return None
    title = hits[0]["title"]
    summary = requests.get(
        f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{title}",
        headers={"User-Agent": "multi-model-qa-demo/1.0"},
        timeout=15,
    )
    summary.raise_for_status()
    data = summary.json()
    return title, data.get("extract", ""), data.get("content_urls", {}).get(
        "desktop", {}
    ).get("page", f"https://{lang}.wikipedia.org/wiki/{title}")


@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia (Arabic first, then English) and return a short
    summary of the most relevant article. Use it to ground facts."""
    for lang in ("ar", "en"):
        try:
            found = _wikipedia_search_raw(query, lang)
        except Exception as exc:  # noqa: BLE001 - tool must not crash the agent
            return f"Wikipedia lookup failed ({exc})."
        if found:
            title, extract, url = found
            return f"Wikipedia [{lang}] — {title}\n{extract}\nSource: {url}"
    return "Wikipedia: no article found for this query."


# ---------------------------------------------------------------------------
# LLM factory (key only from the environment)
# ---------------------------------------------------------------------------

def get_llm():
    """Build the real Gemini chat model. Raises if no key is configured."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Export it before running, e.g.:\n"
            "  export GEMINI_API_KEY='your-key-here'\n"
            "Get a free key at https://aistudio.google.com/api-keys"
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        temperature=0.2,
        timeout=LLM_TIMEOUT_SECONDS,
    )


# ---------------------------------------------------------------------------
# State / schemas
# ---------------------------------------------------------------------------

class Classification(BaseModel):
    """One routing decision: which domain, and the sub-question for it."""

    domain: DomainId
    sub_question: str = Field(description="Targeted question for this specialist")


class RouterOutput(BaseModel):
    """Structured router output: the relevant domains, or an empty list."""

    classifications: list[Classification] = Field(default_factory=list)


class AgentInput(TypedDict):
    query: str


class AgentOutput(TypedDict):
    source: str
    result: str


class RouterState(TypedDict):
    query: str
    classifications: list[dict]
    consulted: list[str]
    results: Annotated[list[AgentOutput], operator.add]
    final_answer: str


# ---------------------------------------------------------------------------
# Agent factory (injectable for tests)
# ---------------------------------------------------------------------------

def default_agent_factory(llm, domain: str, system_prompt: str):
    """Build a LangChain agent: domain prompt + Wikipedia tool."""
    try:
        from langchain.agents import create_agent

        return create_agent(
            llm, tools=[wikipedia_search], system_prompt=system_prompt
        )
    except ImportError:  # pragma: no cover - fallback for older langchain
        from langgraph.prebuilt import create_react_agent

        return create_react_agent(
            llm, tools=[wikipedia_search], prompt=system_prompt
        )


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def make_classify_node(llm):
    def classify_node(state: RouterState):
        structured_llm = llm.with_structured_output(RouterOutput)
        out = structured_llm.invoke(
            [
                SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=state["query"]),
            ]
        )
        seen = set()
        classifications = []
        for item in out.classifications:
            if item.domain not in seen:
                seen.add(item.domain)
                classifications.append(item)
        consulted = [DOMAINS[c.domain]["label_ar"] for c in classifications]
        return {
            "classifications": [c.model_dump() for c in classifications],
            "consulted": consulted,
        }

    return classify_node


def route_to_agents(state: RouterState):
    """Fan out to the relevant specialists in parallel (Send), or go
    straight to synthesis when no domain is relevant."""
    if not state.get("classifications"):
        return "synthesize"
    return [
        Send(c["domain"], {"query": c["sub_question"]})
        for c in state["classifications"]
    ]


def make_specialist_node(domain: str, llm, agent_factory):
    label = DOMAINS[domain]["label_ar"]
    agent = agent_factory(llm, domain, DOMAINS[domain]["system_prompt"])

    def specialist_node(state: AgentInput):
        out = agent.invoke({"messages": [HumanMessage(content=state["query"])]})
        text = ""
        for msg in reversed(out.get("messages", [])):
            content = getattr(msg, "content", "")
            if content and isinstance(content, str):
                text = content
                break
        return {
            "results": [
                {
                    "source": label,
                    "result": text or "لم يقدّم المتخصص إجابة.",
                }
            ]
        }

    return specialist_node


def _extract_text(content):
    """Return plain text from an LLM response content.

    Gemini can return content as a list of blocks (text blocks plus
    non-text blocks such as thought signatures). Keep only the readable
    text so the UI never shows raw JSON.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
            elif hasattr(block, "text"):
                parts.append(block.text)
        return "\n".join(p for p in parts if p).strip()
    return str(content)


def make_synthesize_node(llm):
    def synthesize_node(state: RouterState):
        results = state.get("results") or []
        if not results:
            return {
                "final_answer": (
                    "الإجابة النهائية: لم أجد مجالًا متخصصًا مناسبًا لهذا "
                    "السؤال بين المجالات الخمسة (الكورة، الطب، العلوم، "
                    "التاريخ، الجغرافيا).\n"
                    "المصادر: لا يوجد.\n"
                    "الثقة: منخفضة — السؤال خارج نطاق المتخصصين."
                )
            }
        parts = "\n\n".join(
            f"[{r['source']}]\n{r['result']}" for r in results
        )
        user_text = (
            f"السؤال الأصلي: {state['query']}\n\n"
            f"إجابات المتخصصين:\n{parts}"
        )
        resp = llm.invoke(
            [
                SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
                HumanMessage(content=user_text),
            ]
        )
        content = (
            _extract_text(resp.content) if isinstance(resp, AIMessage) else str(resp)
        )
        return {"final_answer": content}

    return synthesize_node


def build_graph(llm, agent_factory=None):
    """Compile the router graph. `agent_factory` is injectable so tests can
    use stub agents instead of real LangChain agents."""
    factory = agent_factory or default_agent_factory
    builder = StateGraph(RouterState)
    builder.add_node("classify", make_classify_node(llm))
    for domain in DOMAINS:
        builder.add_node(domain, make_specialist_node(domain, llm, factory))
    builder.add_node("synthesize", make_synthesize_node(llm))
    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify", route_to_agents, list(DOMAINS) + ["synthesize"]
    )
    for domain in DOMAINS:
        builder.add_edge(domain, "synthesize")
    builder.add_edge("synthesize", END)
    return builder.compile()


def run_question(graph, question: str, timeout: float = RUN_TIMEOUT_SECONDS) -> dict:
    """Run one question through the graph and return the final state.

    Bounded by `timeout` seconds: if the graph is still running then
    (a stalled model call, a quota hang, an agent loop), raise
    TimeoutError instead of spinning forever. The worker thread is a
    daemon, so it cannot block the process after the error is shown.
    Errors raised inside the graph are re-raised to the caller.
    """
    import threading

    result: dict = {}
    error: list = []

    def _run():
        try:
            result["state"] = graph.invoke(
                {
                    "query": question,
                    "classifications": [],
                    "consulted": [],
                    "results": [],
                    "final_answer": "",
                },
                config={"recursion_limit": AGENT_RECURSION_LIMIT},
            )
        except Exception as exc:  # noqa: BLE001 - re-raised below
            error.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError(
            f"انتهت المهلة ({int(timeout)} ثانية) دون إجابة — قد تكون خدمة "
            "Gemini بطيئة أو غير متاحة الآن. جرّب مرة أخرى بعد قليل."
        )
    if error:
        raise error[0]
    return result["state"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv:
        question = " ".join(argv)
    else:
        question = input("السؤال: ").strip()
    if not question:
        print("لا يوجد سؤال.")
        return 1
    llm = get_llm()
    graph = build_graph(llm)
    try:
        state = run_question(graph, question)
    except (TimeoutError, RuntimeError) as exc:
        print(f"خطأ: {exc}")
        return 2
    consulted = ", ".join(state.get("consulted") or ["لا أحد"])
    print(f"\nالمتخصصون الذين تم استشارتهم: {consulted}\n")
    print(state.get("final_answer", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
