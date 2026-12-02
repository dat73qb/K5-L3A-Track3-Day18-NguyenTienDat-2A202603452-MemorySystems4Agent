from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality heuristic in [0, 5] for offline mode."""

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    recall = recall_points(cleaned, expected)
    score = 3.5 * recall
    if len(cleaned) >= 5:
        score += 0.5
    norm_ans = _norm(cleaned)
    if "chưa có thông tin" not in norm_ans and "không biết" not in norm_ans:
        score += 0.5
    if len(cleaned) <= 500 and ("-" in cleaned or ":" in cleaned or ";" in cleaned):
        score += 0.5
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over conversations using fresh recall threads."""

    unique_users: list[str] = []
    for conv in conversations:
        uid = conv["user_id"]
        if uid not in unique_users:
            unique_users.append(uid)

    initial_sizes = {uid: agent.memory_file_size(uid) for uid in unique_users}
    used_threads: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{conv_id}::train::{conv_idx}"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}::recall::{conv_idx}::{q_idx}"
            used_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recalls.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in used_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in used_threads)
    compactions = sum(agent.compaction_count(tid) for tid in used_threads)
    memory_growth_bytes = sum(
        max(0, agent.memory_file_size(uid) - initial_sizes[uid]) for uid in unique_users
    )

    avg_recall = round(sum(recalls) / len(recalls), 4) if recalls else 0.0
    avg_quality = round(sum(qualities) / len(qualities), 4) if qualities else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.4f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config) -> str:
    with tempfile.TemporaryDirectory() as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)
        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]
    return f"## {title}\n\n{format_rows(rows)}"


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_suite("Standard Benchmark (conversations.json)", standard, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark (advanced_long_context.json)", stress, config))


if __name__ == "__main__":
    main()
