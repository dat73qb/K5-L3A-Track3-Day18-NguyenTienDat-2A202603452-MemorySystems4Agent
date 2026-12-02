from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_QUESTION_END_RE = re.compile(r"\?\s*$")
_QUESTION_PHRASES = (
    "phải không",
    "đúng không",
    "có biết",
    "biết mình",
    "nhắc lại giúp",
    "hãy nhắc",
    "nhắc ngắn gọn",
    "bạn thử nhớ",
    "cho mình hỏi",
    "là gì",
    "ở đâu",
    "như thế nào",
    "tên gì",
    "nghề gì",
    "nuôi con gì",
)
_NOISE_PHRASES = (
    "chỉ là câu đùa",
    "câu đùa",
    "đùa với",
    "chỉ là nơi đi họp",
    "nơi đi họp",
    "không sống ở",
    "không phải nơi ở",
    "không phải nghề",
    "đừng lấy nó làm",
    "ví dụ cũ",
    "thông tin cũ",
    "đừng nói ",
    "nếu ai đó nhắc",
)
_NEGATION_LOCATION_PHRASES = (
    "không còn ở",
    "không sống ở",
    "chỉ là nơi đi họp",
    "không phải nơi ở",
    "trước đó có nhắc",
    "lúc đầu mình nói",
)
_NEGATION_PROFESSION_PHRASES = (
    "không còn làm",
    "chỉ là câu đùa",
    "thông tin cũ",
    "đừng nói ",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Map a safe `user_id` to `<root_dir>/<user_id>/User.md` without escaping root."""

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        raw = user_id.strip()
        if any(bad in raw for bad in ("/", "\\", "..", ":", "\x00")):
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if _SAFE_ID_RE.match(raw):
            folder = raw
        else:
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-") or "user"
            digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
            folder = f"{slug}_{digest}"

        root_resolved = self.root_dir.resolve()
        target = (self.root_dir / folder / "User.md").resolve()
        if not target.is_relative_to(root_resolved):
            raise ValueError(f"Resolved path escapes root_dir: {target}")
        return target

    def read_text(self, user_id: str) -> str:
        """Return `User.md` content or empty string if the user has no profile yet."""

        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Write markdown content to `User.md` and return the file path."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Replace one occurrence of `search_text` inside `User.md`."""

        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        """Return the current `User.md` file size in bytes (0 if absent)."""

        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_fields(self, user_id: str) -> dict[str, str]:
        """Parse structured `- **key**: value` lines from `User.md`."""

        text = self.read_text(user_id)
        fields: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s*\*\*([A-Za-z0-9_]+)\*\*:\s*(.+?)\s*$", line)
            if match:
                fields[match.group(1)] = match.group(2)
        return fields

    def _read_decay_meta(self, user_id: str) -> tuple[int, dict[str, tuple[int, int]]]:
        """Parse optional `<!-- decay: turn=N; key=last:hits,... -->` metadata."""

        text = self.read_text(user_id)
        match = re.search(r"<!--\s*decay:\s*turn=(\d+)(?:;\s*([^>]*))?\s*-->", text)
        if not match:
            return 0, {}
        turn = int(match.group(1))
        meta: dict[str, tuple[int, int]] = {}
        raw_items = (match.group(2) or "").strip()
        if raw_items:
            for item in raw_items.split(","):
                item = item.strip()
                if "=" in item and ":" in item:
                    k, rest = item.split("=", 1)
                    last_s, hits_s = rest.split(":", 1)
                    meta[k.strip()] = (int(last_s), int(hits_s))
        return turn, meta

    def _render_profile(
        self,
        user_id: str,
        fields: dict[str, str],
        turn_counter: int | None = None,
        meta: dict[str, tuple[int, int]] | None = None,
    ) -> str:
        lines = [f"# User Profile: {user_id}", ""]
        for key in PROFILE_FIELDS:
            if key in fields:
                lines.append(f"- **{key}**: {fields[key]}")
        for key, value in fields.items():
            if key not in PROFILE_FIELDS:
                lines.append(f"- **{key}**: {value}")
        if turn_counter is not None and meta is not None:
            meta_str = ",".join(f"{k}={v[0]}:{v[1]}" for k, v in sorted(meta.items()) if k in fields)
            lines.append("")
            lines.append(f"<!-- decay: turn={turn_counter}; {meta_str} -->")
        return "\n".join(lines) + "\n"

    def upsert_fields(self, user_id: str, updates: dict[str, str]) -> Path | None:
        """Merge updated profile fields into `User.md` and persist."""

        if not updates:
            return None
        fields = self.read_fields(user_id)
        turn_counter, meta = self._read_decay_meta(user_id)
        changed = False
        for key, value in updates.items():
            clean_val = normalize_text(value)
            if not clean_val:
                continue
            if key in ("interests", "response_style") and key in fields:
                existing = fields[key]
                parts = [p.strip() for p in existing.split(";") if p.strip()]
                new_parts = [p.strip() for p in clean_val.split(";") if p.strip()]
                merged = list(parts)
                existing_cf = normalize_text(existing).casefold()
                for part in new_parts:
                    if part.casefold() not in existing_cf:
                        merged.append(part)
                        existing_cf += " " + part.casefold()
                merged_val = "; ".join(merged)
                if merged_val != existing:
                    fields[key] = merged_val
                    changed = True
            elif fields.get(key) != clean_val:
                fields[key] = clean_val
                changed = True

        if not changed and self.path_for(user_id).exists():
            return self.path_for(user_id)

        content = self._render_profile(
            user_id,
            fields,
            turn_counter=turn_counter if meta or turn_counter > 0 else None,
            meta=meta if meta or turn_counter > 0 else None,
        )
        return self.write_text(user_id, content)

    def record_turn(self, user_id: str, touched_keys: list[str] | tuple[str, ...] = ()) -> int:
        """Advance per-user turn counter and reinforce touched profile keys (Bonus B2)."""

        fields = self.read_fields(user_id)
        turn_counter, meta = self._read_decay_meta(user_id)
        turn_counter += 1
        touched_set = set(touched_keys)
        for key in fields:
            if key in touched_set:
                _, hits = meta.get(key, (turn_counter, 0))
                meta[key] = (turn_counter, hits + 1)
            elif key not in meta:
                meta[key] = (turn_counter, 1)
        if fields:
            self.write_text(user_id, self._render_profile(user_id, fields, turn_counter, meta))
        return turn_counter

    def apply_decay(
        self,
        user_id: str,
        max_idle_turns: int,
        min_reinforcements: int = 2,
        protect_keys: tuple[str, ...] = ("name",),
    ) -> list[str]:
        """Prune stale, weakly reinforced profile fields beyond `max_idle_turns` (Bonus B2)."""

        fields = self.read_fields(user_id)
        if not fields:
            return []
        turn_counter, meta = self._read_decay_meta(user_id)
        decayed: list[str] = []
        for key in list(fields.keys()):
            if key in protect_keys:
                continue
            last_turn, hits = meta.get(key, (turn_counter, 1))
            if hits < min_reinforcements and (turn_counter - last_turn) > max_idle_turns:
                decayed.append(key)
                fields.pop(key, None)
                meta.pop(key, None)
        if decayed:
            self.write_text(user_id, self._render_profile(user_id, fields, turn_counter, meta))
        return decayed


def _is_question(sentence: str) -> bool:
    s_cf = normalize_text(sentence).casefold()
    if _QUESTION_END_RE.search(s_cf):
        return True
    if any(phrase in s_cf for phrase in _QUESTION_PHRASES):
        # Allow declarative sentences that happen to contain "là gì" only if they are questions;
        # most recall/meta questions contain these phrases without declarative facts.
        return True
    return False


def _clean_entity(text: str) -> str:
    cleaned = normalize_text(text).strip(" .,:;\"'")
    cleaned = re.split(
        r"\s+(?:cho\s+(?:một|startup|team)|để\s+|vì\s+|nữa\b|nhé\b|nha\b|dù\s+trước|trong\s+giai\s+đoạn)",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return cleaned.strip(" .,:;\"'")


_LOW_CONFIDENCE_CUES = (
    "có lẽ",
    "hình như",
    "chắc là",
    "chưa chắc",
    "không chắc",
    "có thể sẽ",
    "đang nghĩ tới",
    "hay là",
    "tạm thời",
)


def _sentence_confidence(sentence_cf: str) -> float:
    if any(cue in sentence_cf for cue in _LOW_CONFIDENCE_CUES):
        return 0.45
    return 0.90


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract stable profile facts along with heuristic confidence in [0, 1] (Bonus B1)."""

    scored: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if not sentence or _is_question(sentence):
            continue

        s_norm = normalize_text(sentence)
        s_cf = s_norm.casefold()

        # Skip pure meta-instructions about old examples / corrections without new facts
        if "đừng lấy nó làm nơi ở" in s_cf or "đừng nói " in s_cf and "thông tin cũ" in s_cf:
            continue

        conf = _sentence_confidence(s_cf)
        local_updates: dict[str, str] = {}

        # Split into clauses for fine-grained negation/joke filtering
        clauses = [
            c.strip()
            for c in re.split(
                r"[;]+|\s+chứ\s+|,\s*(?=(?:nhưng|mà|chứ|còn|giờ|hiện|nghề|tên|nơi\s+ở|đồ\s+uống|món\s+ăn|mình)\b)",
                s_norm,
                flags=re.IGNORECASE,
            )
            if c.strip()
        ]
        if not clauses:
            clauses = [s_norm]

        # 1. Name
        name_match = re.search(
            r"(?:(?i:mình\s+tên\s+là|tên\s+mình\s+là|tên\s+là)|[Tt]ên[:\s]+(?=[A-ZĐ]))\s*([^,.;!?]+)",
            s_norm,
        )
        if name_match and "tên là gì" not in s_cf:
            candidate = re.split(
                r"\s+(?:và|hiện|đang|ở|làm|nghề|là)\b",
                name_match.group(1).strip(),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip(" .,:;")
            if (
                candidate
                and len(candidate) <= 50
                and not any(w in candidate.casefold() for w in ("gì", "của mình", "mối quan tâm"))
            ):
                local_updates["name"] = candidate

        # 2. Location (handle "từ X sang Y", corrections, and noise)
        transition_loc = re.search(
            r"(?:chuyển|cập\s+nhật|đổi)?\s*từ\s+([^\s,;]+(?:\s+[^\s,;]+)?)\s+sang\s+(?:sống\s+ở\s+|ở\s+)?([^\s,;.!?]+(?:\s+[^\s,;.!?]+)?)",
            s_norm,
            flags=re.IGNORECASE,
        )
        if transition_loc:
            locs = find_known_locations(transition_loc.group(2))
            if locs:
                local_updates["location"] = locs[-1][0]

        for clause in clauses:
            c_cf = clause.casefold()
            if any(neg in c_cf for neg in _NEGATION_LOCATION_PHRASES):
                continue
            if any(cue in c_cf for cue in ("ở ", "sống ở", "làm việc ở", "nơi ở", "chuyển sang", "đang ở")):
                locs = find_known_locations(clause)
                if locs:
                    local_updates["location"] = locs[-1][0]

        # 3. Profession
        for clause in clauses:
            c_cf = clause.casefold()
            if any(neg in c_cf for neg in _NEGATION_PROFESSION_PHRASES):
                continue
            prof_match = re.search(
                r"(?:đang\s+làm|mình\s+làm|nghề\s+nghiệp(?:\s+hiện\s+tại)?(?:\s+thì\s+vẫn|\s+vẫn)?\s+là|nghề\s+của\s+mình(?:\s+vẫn)?\s+là|chuyển\s+sang(?:\s+làm)?|\bnghề(?!\s+(?:nghiệp|của|gì|cũ|mới)\b))\s+([^,.;!?]+)",
                clause,
                flags=re.IGNORECASE,
            )
            if prof_match:
                cand = _clean_entity(prof_match.group(1))
                # Avoid capturing locations or generic words
                if cand and len(cand) <= 60 and not find_known_locations(cand) and "chuyển sang" not in cand.casefold():
                    if not any(
                        bad in cand.casefold()
                        for bad in ("từ xa", "việc", "ở nhà", "câu đùa", "sống ở", "nghiệp", "gì")
                    ):
                        local_updates["profession"] = cand

        # 4. Response style
        if any(
            kw in s_cf
            for kw in (
                "trả lời",
                "style",
                "bullet",
                "ngắn gọn",
                "ví dụ thực",
                "trade-off",
                "định lượng",
            )
        ) and not any(noise in s_cf for noise in _NOISE_PHRASES):
            style_bits: list[str] = []
            if "ngắn gọn" in s_cf or "gọn" in s_cf:
                style_bits.append("ngắn gọn")
            if "3 bullet" in s_cf:
                style_bits.append("3 bullet")
            elif "bullet" in s_cf:
                style_bits.append("bullet ngắn")
            if "ví dụ thực chiến" in s_cf:
                style_bits.append("có ví dụ thực chiến")
            elif "ví dụ thực tế" in s_cf:
                style_bits.append("có ví dụ thực tế")
            if "trade-off" in s_cf:
                style_bits.append("nhấn vào trade-off")
            if style_bits:
                local_updates["response_style"] = "; ".join(style_bits)

        # 5. Favorite drink
        drink_match = re.search(
            r"(?:đồ\s+uống\s+yêu\s+thích(?:\s+của\s+mình)?\s+là|vẫn\s+uống)\s+([^,.;!?]+)",
            s_norm,
            flags=re.IGNORECASE,
        )
        if drink_match:
            cand = _clean_entity(drink_match.group(1))
            if cand:
                local_updates["favorite_drink"] = re.sub(r"\s+như\s+cũ$", "", cand, flags=re.IGNORECASE).strip()

        # 6. Favorite food
        food_match = re.search(
            r"(?:món\s+ăn\s+yêu\s+thích(?:\s+của\s+mình)?\s+là)\s+([^,.;!?]+)",
            s_norm,
            flags=re.IGNORECASE,
        )
        if food_match:
            cand = _clean_entity(food_match.group(1))
            if cand:
                local_updates["favorite_food"] = cand
        elif "món ruột" in s_cf:
            eat_match = re.search(r"ăn\s+([^,.;!?]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột", s_norm, flags=re.IGNORECASE)
            if eat_match:
                local_updates["favorite_food"] = _clean_entity(eat_match.group(1))

        # 7. Pet
        pet_match = re.search(
            r"(?:mình\s+nuôi|nuôi)\s+(?:một\s+)?(?:bé\s+|con\s+)?([^,.;!?]+)",
            s_norm,
            flags=re.IGNORECASE,
        )
        if pet_match:
            cand = _clean_entity(pet_match.group(1))
            if cand and "gì" not in cand.casefold():
                local_updates["pet"] = cand

        # 8. Technical interests
        if "tạm thời cho cuộc benchmark" not in s_cf:
            interest_match = re.search(
                r"(?:mình\s+thích|quan\s+tâm\s+nhiều\s+đến|mối\s+quan\s+tâm(?:\s+chính)?\s+là)\s+([^.;!?]+)",
                s_norm,
                flags=re.IGNORECASE,
            )
            if interest_match:
                raw_int = _clean_entity(interest_match.group(1))
                # Exclude style/food/drink-only matches
                if raw_int and not any(
                    w in raw_int.casefold()
                    for w in ("trả lời", "cách giải thích", "cách trình bày", "câu trả lời", "tin này")
                ):
                    local_updates["interests"] = raw_int

        for key, value in local_updates.items():
            prev = scored.get(key)
            if prev is None or conf >= prev[1]:
                scored[key] = (value, conf)

    return scored


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Extract stable profile facts from a user message, filtering by `min_confidence`."""

    scored = extract_profile_updates_with_confidence(message)
    return {k: v for k, (v, conf) in scored.items() if conf >= min_confidence}


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages, preserving short stable facts."""

    if not messages:
        return ""

    pinned_facts: list[str] = []
    recent_snippets: list[str] = []

    for msg in messages:
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        role = msg.get("role", "user")
        if role == "user":
            facts = extract_profile_updates(content)
            for k, v in facts.items():
                entry = f"{k}: {v}"
                if entry not in pinned_facts:
                    pinned_facts.append(entry)
            if len(content) <= 80 and not _is_question(content):
                if content not in pinned_facts:
                    pinned_facts.append(content)
        snippet = content if len(content) <= 90 else content[:87].rstrip() + "..."
        recent_snippets.append(f"{role}: {snippet}")

    kept_snippets = recent_snippets[-max(1, max_items) :]
    parts: list[str] = []
    if pinned_facts:
        parts.append("Facts: " + " | ".join(pinned_facts[:max_items]))
    if kept_snippets:
        parts.append("History: " + " | ".join(kept_snippets))
    return "\n".join(parts)


@dataclass
class CompactMemoryManager:
    """Manage per-thread recent messages and compact older history into a summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "pinned": [],
                "compactions": 0,
            }
        return self.state[thread_id]

    def _context_tokens(self, entry: dict[str, object]) -> int:
        summary = str(entry["summary"])
        msgs = entry["messages"]
        total = estimate_tokens(summary)
        for m in msgs:  # type: ignore[attr-defined]
            total += estimate_tokens(m.get("content", ""))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._context_tokens(entry) > self.threshold_tokens and len(messages) > self.keep_messages:
            split_idx = len(messages) - max(1, self.keep_messages)
            older = messages[:split_idx]
            recent = messages[split_idx:]

            # Preserve pinned facts across repeated compactions
            pinned: list[str] = entry["pinned"]  # type: ignore[assignment]
            for msg in older:
                if msg.get("role") == "user":
                    text = normalize_text(msg.get("content", ""))
                    facts = extract_profile_updates(text)
                    for k, v in facts.items():
                        item = f"{k}: {v}"
                        if item not in pinned:
                            pinned.append(item)
                    if len(text) <= 80 and not _is_question(text) and text not in pinned:
                        pinned.append(text)

            older_summary = summarize_messages(older)
            history_lines = [
                line for line in older_summary.splitlines() if line.startswith("History:")
            ]
            summary_parts: list[str] = []
            if pinned:
                summary_parts.append("Facts: " + " | ".join(pinned[:8]))
            if history_lines:
                summary_parts.append(history_lines[-1])
            elif older_summary:
                summary_parts.append(older_summary)

            entry["summary"] = "\n".join(summary_parts)
            entry["messages"] = recent
            entry["compactions"] = int(entry["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        entry = self._ensure_thread(thread_id)
        return {
            "messages": list(entry["messages"]),  # type: ignore[arg-type]
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])  # type: ignore[arg-type]
