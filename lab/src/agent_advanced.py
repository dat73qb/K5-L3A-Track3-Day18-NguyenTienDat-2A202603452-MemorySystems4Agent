from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session + persistent `User.md` + compact memory."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_max_idle_turns: int | None = None,
        decay_min_reinforcements: int = 2,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.decay_max_idle_turns = decay_max_idle_turns
        self.decay_min_reinforcements = decay_min_reinforcements
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and optional live mode."""

        if not self.force_offline and self.langchain_agent is not None:
            result = self.langchain_agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                config={"configurable": {"thread_id": thread_id}},
            )
            text = str(result["messages"][-1].content)
            return {"response": text, "mode": "live"}
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates(
            message,
            min_confidence=self.config.confidence_threshold,
        )
        if updates:
            self.profile_store.upsert_fields(user_id, updates)

        if self.decay_max_idle_turns is not None:
            self.profile_store.record_turn(user_id, list(updates.keys()))
            self.profile_store.apply_decay(
                user_id,
                max_idle_turns=self.decay_max_idle_turns,
                min_reinforcements=self.decay_min_reinforcements,
            )

        self.compact_memory.append(thread_id, "user", message)
        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        reply_text = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(thread_id, "assistant", reply_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(reply_text)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        total = estimate_tokens(profile_text) + estimate_tokens(str(ctx.get("summary", "")))
        for msg in ctx.get("messages", []):  # type: ignore[union-attr]
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        fields = self.profile_store.read_fields(user_id)
        q_cf = normalize_text(message).casefold()
        is_query = "?" in q_cf or any(
            kw in q_cf
            for kw in (
                "tên gì",
                "ở đâu",
                "nghề gì",
                "là gì",
                "nhắc lại",
                "nhớ lại",
                "nuôi con gì",
                "tóm tắt",
                "mô tả",
                "biết ",
                "như thế nào",
            )
        )

        if not is_query:
            if extract_profile_updates(message):
                return "Đã cập nhật vào hồ sơ User.md."
            return "Đã ghi nhận trong ngữ cảnh phiên hiện tại."

        if not fields:
            raw_profile = normalize_text(self.profile_store.read_text(user_id))
            if raw_profile:
                return raw_profile
            ctx = self.compact_memory.context(thread_id)
            summary = normalize_text(str(ctx.get("summary", "")))
            if summary:
                return summary
            return "Mình chưa có thông tin đó trong hồ sơ."

        parts: list[str] = []
        wants_summary = any(kw in q_cf for kw in ("tóm tắt", "mô tả", "là ai"))

        if ("tên" in q_cf or wants_summary) and "name" in fields:
            parts.append(f"Tên: {fields['name']}")
        if ("ở đâu" in q_cf or "nơi ở" in q_cf or "còn ở" in q_cf or "sống ở" in q_cf or "đang sống" in q_cf or "nơi mình" in q_cf) and "location" in fields:
            parts.append(f"Nơi ở hiện tại: {fields['location']}")
        if ("nghề" in q_cf or "làm gì" in q_cf or wants_summary) and "profession" in fields:
            parts.append(f"Nghề nghiệp hiện tại: {fields['profession']}")
        if ("style" in q_cf or "kiểu trả lời" in q_cf) and "response_style" in fields:
            parts.append(f"Style trả lời: {fields['response_style']}")
        if ("quan tâm" in q_cf or wants_summary) and "interests" in fields:
            parts.append(f"Mối quan tâm: {fields['interests']}")
        if ("đồ uống" in q_cf or "uống" in q_cf) and "favorite_drink" in fields:
            parts.append(f"Đồ uống yêu thích: {fields['favorite_drink']}")
        if ("món ăn" in q_cf or "ăn" in q_cf) and "favorite_food" in fields:
            parts.append(f"Món ăn yêu thích: {fields['favorite_food']}")
        if ("nuôi" in q_cf or "thú cưng" in q_cf or "con gì" in q_cf) and "pet" in fields:
            parts.append(f"Thú cưng: {fields['pet']}")

        if not parts:
            # Fallback to all known profile fields if question phrasing was broad
            for key, value in fields.items():
                parts.append(f"{key}: {value}")

        return "\n".join(f"- {item}" for item in parts)

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
