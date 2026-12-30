"""
===============================================================================
Video 01: Build Real AI Projects — Playlist Roadmap & Core Architecture
===============================================================================

Key Points:
- Course progression: Basic AI Assistant -> Prompt Engineering -> Tool Calling ->
  RAG -> AI Agents -> MCP -> Persistent Memory -> Multi-Agent Systems -> Production.
- Core learning habit: Run -> Observe Error -> Understand Each Line -> Learn from Mistakes.

Overview:
    Introduces the complete learning path from writing a single Python script
    that talks to a local LLM all the way to building autonomous, multi-agent,
    production-ready AI systems without relying on heavy paid frameworks.

What You Learn in This Video:
    1. Full Curriculum Progression:
       - Basic AI Assistant  -> Prompt Engineering -> Tool Calling
       - RAG (Retrieval)     -> AI Agents          -> MCP (Model Context Protocol)
       - Persistent Memory   -> Multi-Agent        -> Production Readiness
    2. Why Build From Scratch First:
       - Understanding raw API calls, message history, and tool loops makes
         frameworks like LangChain/CrewAI easy to debug later.
    3. Core Learning Habit:
       - Run -> Observe Error -> Understand Each Line -> Learn from Mistakes.
===============================================================================
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LearningStage:
    order: int
    name: str
    core_question: str
    capability_added: str


ROADMAP: tuple[LearningStage, ...] = (
    LearningStage(1, "Basic AI Assistant", "How do we talk to an LLM in Python?", "Local setup & OpenAI-compatible API call"),
    LearningStage(2, "Prompt Engineering", "Why do prompts shape quality?", "Structured system prompts and instructions"),
    LearningStage(3, "Tool Calling", "How does an LLM trigger real code?", "Function schemas, parameters, and document ingestion"),
    LearningStage(4, "RAG", "How do we ground answers in private data?", "Embeddings, retrieval, and augmented generation"),
    LearningStage(5, "AI Agents", "How do models plan multi-step work?", "Autonomous decision loop with external tools"),
    LearningStage(6, "MCP", "How do we standardize tool/data access?", "Model Context Protocol servers and clients"),
    LearningStage(7, "Persistent Memory", "How does an agent remember across sessions?", "Memory engineering and durable storage"),
    LearningStage(8, "Multi-Agent Systems", "How do specialized agents collaborate?", "Orchestration, parallelism, and CrewAI"),
    LearningStage(9, "LangChain / LangGraph", "When do frameworks help?", "Chained workflows and stateful graph-based agents"),
    LearningStage(10, "Production", "How do we ship safely?", "Validation, observability, security, and scaling"),
)


def get_stage(order: int) -> LearningStage:
    for stage in ROADMAP:
        if stage.order == order:
            return stage
    raise ValueError(f"Unknown stage number: {order}")


def format_roadmap() -> str:
    lines = ["Advanced AI Learning Roadmap (Basic Assistant -> AI Agent -> Production):"]
    for stage in ROADMAP:
        lines.append(f"  {stage.order:02d}. {stage.name}: {stage.capability_added}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_roadmap())
    print("\nCore habit: Run -> Observe Error -> Understand Each Line -> Learn from Mistakes.")
