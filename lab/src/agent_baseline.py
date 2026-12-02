from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting."""

        if not self.force_offline and self.langchain_agent is not None:
            result = self.langchain_agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                config={"configurable": {"thread_id": thread_id}},
            )
            text = str(result["messages"][-1].content)
            return {"response": text, "mode": "live"}
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        reply_text = self._generate_thread_reply(session.messages[:-1], message)

        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)
        session.prompt_tokens_processed += turn_prompt_tokens

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _generate_thread_reply(self, prior_messages: list[dict[str, str]], message: str) -> str:
        facts: dict[str, str] = {}
        for msg in prior_messages:
            if msg.get("role") == "user":
                facts.update(extract_profile_updates(msg.get("content", "")))

        q_cf = normalize_text(message).casefold()
        is_query = "?" in q_cf or any(
            kw in q_cf
            for kw in ("tên gì", "ở đâu", "nghề gì", "là gì", "nhắc lại", "nhớ lại", "nuôi con gì")
        )
        if not is_query:
            return "Đã ghi nhận trong phiên hiện tại."

        if not facts:
            return "Mình chưa có thông tin đó trong phiên hội thoại hiện tại."

        parts: list[str] = []
        if "tên" in q_cf and "name" in facts:
            parts.append(f"Tên: {facts['name']}")
        if ("ở đâu" in q_cf or "nơi ở" in q_cf) and "location" in facts:
            parts.append(f"Nơi ở: {facts['location']}")
        if ("nghề" in q_cf or "làm gì" in q_cf) and "profession" in facts:
            parts.append(f"Nghề nghiệp: {facts['profession']}")
        if "style" in q_cf and "response_style" in facts:
            parts.append(f"Style: {facts['response_style']}")
        if "đồ uống" in q_cf and "favorite_drink" in facts:
            parts.append(f"Đồ uống: {facts['favorite_drink']}")
        if "món ăn" in q_cf and "favorite_food" in facts:
            parts.append(f"Món ăn: {facts['favorite_food']}")
        if ("nuôi" in q_cf or "thú cưng" in q_cf) and "pet" in facts:
            parts.append(f"Thú cưng: {facts['pet']}")

        if parts:
            return "; ".join(parts) + "."
        return "Mình chưa có thông tin đó trong phiên hội thoại hiện tại."

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
