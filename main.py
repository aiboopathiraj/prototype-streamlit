"""
main.py
=======
CLI entrypoint for the Gemini + LangGraph Real-Time Agentic Log RCA pipeline.

Run:
    pip install -r requirements.txt
    cp .env.example .env            # add your free GEMINI_API_KEY
    python main.py
"""

from __future__ import annotations

from config import get_settings
from rag_service import RAGService


def main() -> None:
    settings = get_settings()
    print("1) Bootstrapping streaming log pipeline...")
    service = RAGService(settings=settings, auto_bootstrap=True)
    status = service.status()
    print(
        f"   {status['raw_events_count']} events -> {status['total_chunks']} semantic chunks "
        f"({status['compression_ratio']}x compression) | split_time={status['split_time']}"
    )
    print(
        f"   Embeddings: {status['embedding_provider']} ({status['embedding_model']}) | "
        f"LLM: {status['llm_provider']} ({status['llm_model']})"
    )
    if status.get("degraded_reason"):
        print(f"   Notice: {status['degraded_reason']}")

    question = "Why are payment failures increasing after the latest deployment?"
    print(f"\n2) Running iterative LangGraph Agentic RCA on:\n   \"{question}\"\n")
    result = service.investigate(question)

    print("=== Agent Reasoning Steps ===")
    for step in result["agent_steps"]:
        print(
            f"  [iter {step['iteration']}] {step['node']} ({step['action']}, "
            f"{step['elapsed_ms']}ms): {step['detail']}"
        )

    print("\n=== Unbiased Window Correlation ===")
    for k, v in result["correlation"].items():
        print(f"  {k}: {v}")

    print("\n=== Answer ===")
    print(result["answer"])


if __name__ == "__main__":
    main()
