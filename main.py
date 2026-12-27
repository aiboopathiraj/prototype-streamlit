"""
main.py
=======
End-to-end demo of the full pipeline:

    Kafka (simulated) -> Flink-style windowing -> Embeddings ->
    Hybrid vector+BM25 index -> LangGraph RCA agent -> LLM answer

Run:
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=sk-...   # optional, else LLM steps use a stub
    python main.py
"""

from log_stream import simulate_stream, DEPLOY_EVENT_INDEX
from stream_processor import process_stream
from embedding_store import HybridLogIndex
from rca_agent import run_rca


def main():
    print("1) Pulling events off the (simulated) Kafka stream...")
    events = list(simulate_stream(n_events=1000))
    # The exact timestamp of the deploy boundary -- in a real system this
    # would come from a deploy-events feed, not an index into the list.
    split_time = events[DEPLOY_EVENT_INDEX].timestamp
    print(f"   {len(events)} events pulled. Deploy boundary at {split_time}")

    print("2) Flink-style filtering + semantic windowing...")
    chunks = process_stream(events, strategy="tumbling")
    print(f"   {len(events)} raw log lines -> {len(chunks)} semantic chunks "
          f"({len(events)/max(len(chunks),1):.1f}x reduction before embedding)")

    print("3) Embedding chunks into hybrid vector + BM25 index...")
    index = HybridLogIndex()
    index.add_chunks(chunks)
    print(f"   Indexed {len(index.chunks)} chunks.")

    question = "Why are payment failures increasing after the latest deployment?"
    print(f"\n4) Running LangGraph RCA agent on:\n   \"{question}\"\n")
    result = run_rca(index, question, split_time=split_time)

    print("=== Correlation ===")
    for k, v in result.get("correlation", {}).items():
        print(f"  {k}: {v}")

    print("\n=== Answer ===")
    print(result.get("answer", "(no answer produced)"))


if __name__ == "__main__":
    main()
