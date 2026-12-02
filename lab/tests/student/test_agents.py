from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated config for tests with a low compact threshold."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=120,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, and edited safely."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("sv_01") == ""
    assert store.file_size("sv_01") == 0

    path = store.write_text("sv_01", "# Profile\n- location: Hà Nội\n")
    assert path.exists()
    assert "Hà Nội" in store.read_text("sv_01")
    assert store.edit_text("sv_01", "Hà Nội", "Huế") is True
    assert "Huế" in store.read_text("sv_01")
    assert "Hà Nội" not in store.read_text("sv_01")
    assert store.edit_text("sv_01", "Không tồn tại", "X") is False


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction and preserve recent messages."""

    manager = CompactMemoryManager(threshold_tokens=100, keep_messages=2)
    manager.append("t1", "user", "Mình tên là Minh Tuấn.")
    for i in range(6):
        manager.append("t1", "user", f"Đoạn hội thoại dài số {i}: " + ("nội dung kỹ thuật " * 15))

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 1
    assert len(ctx["messages"]) == 2
    assert "Minh Tuấn" in str(ctx["summary"])


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify AdvancedAgent remembers across threads/instances while BaselineAgent forgets."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    base.reply("user_x", "thread_1", "Mình tên là Bảo Ngọc. Mình ở Cần Thơ.")
    adv.reply("user_x", "thread_1", "Mình tên là Bảo Ngọc. Mình ở Cần Thơ.")

    base_ans = _norm(base.reply("user_x", "thread_2", "Mình tên gì và ở đâu?")["response"])
    adv_restarted = AdvancedAgent(cfg, force_offline=True)
    adv_ans = _norm(adv_restarted.reply("user_x", "thread_2", "Mình tên gì và ở đâu?")["response"])

    assert "bảo ngọc" not in base_ans
    assert "bảo ngọc" in adv_ans and "cần thơ" in adv_ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    for i in range(18):
        msg = f"Lượt {i}: " + ("Phân tích hệ thống memory cho AI agent. " * 12)
        base.reply("reader_x", "long_thread", msg)
        adv.reply("reader_x", "long_thread", msg)

    assert adv.compaction_count("long_thread") > 0
    assert adv.prompt_token_usage("long_thread") < base.prompt_token_usage("long_thread")


def test_correction_and_noise_outside_dataset(tmp_path: Path) -> None:
    """Verify correction replaces old location/profession and ignores jokes/questions."""

    cfg = make_config(tmp_path)
    adv = AdvancedAgent(cfg, force_offline=True)

    adv.reply("user_y", "t1", "Mình đang sống ở Hải Phòng và làm data analyst.")
    adv.reply("user_y", "t1", "Mình không còn ở Hải Phòng, giờ chuyển sang sống ở Nha Trang.")
    adv.reply("user_y", "t1", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    adv.reply("user_y", "t1", "Làm ca sĩ chỉ là câu đùa, nghề của mình vẫn là data analyst.")
    adv.reply("user_y", "t1", "Mình có ở Hải Phòng không?")

    ans = _norm(adv.reply("user_y", "t2", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])
    assert "nha trang" in ans and "data analyst" in ans
    assert "hải phòng" not in ans and "tokyo" not in ans and "ca sĩ" not in ans


def test_bonus_confidence_threshold_filters_low_confidence(tmp_path: Path) -> None:
    """Bonus B1: compare high vs low confidence threshold on hedged statements."""

    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    loose_cfg = replace(make_config(tmp_path / "loose"), confidence_threshold=0.4)

    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    loose_agent = AdvancedAgent(loose_cfg, force_offline=True)

    for agent in (strict_agent, loose_agent):
        agent.reply("u1", "t1", "Mình đang sống ở Huế.")
        agent.reply("u1", "t1", "Có lẽ mình sẽ chuyển sang sống ở Hà Nội, nhưng chưa chắc.")

    strict_ans = _norm(strict_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu?")["response"])
    loose_ans = _norm(loose_agent.reply("u1", "t2", "Hiện tại mình đang ở đâu?")["response"])

    assert "huế" in strict_ans and "hà nội" not in strict_ans
    assert "hà nội" in loose_ans


def test_bonus_memory_decay_prunes_unreinforced_facts(tmp_path: Path) -> None:
    """Bonus B2: controlled decay prunes stale unreinforced facts while keeping core identity."""

    no_decay_cfg = make_config(tmp_path / "no_decay")
    decay_cfg = make_config(tmp_path / "decay")

    steady = AdvancedAgent(no_decay_cfg, force_offline=True, decay_max_idle_turns=None)
    decaying = AdvancedAgent(decay_cfg, force_offline=True, decay_max_idle_turns=3, decay_min_reinforcements=2)

    steady.reply("u2", "t1", "Mình tên là Minh Khoa. Đồ uống yêu thích là trà xanh.")
    decaying.reply("u2", "t1", "Mình tên là Minh Khoa. Đồ uống yêu thích là trà xanh.")
    size_before_decay = decaying.memory_file_size("u2")

    for agent in (steady, decaying):
        for i in range(5):
            agent.reply("u2", "t1", f"Lượt trao đổi kỹ thuật số {i} về hệ thống.")

    steady_ans = _norm(steady.reply("u2", "t2", "Mình tên gì và đồ uống yêu thích là gì?")["response"])
    decaying_ans = _norm(decaying.reply("u2", "t3", "Mình tên gì và đồ uống yêu thích là gì?")["response"])

    assert "minh khoa" in steady_ans and "trà xanh" in steady_ans
    assert "minh khoa" in decaying_ans and "trà xanh" not in decaying_ans
    assert decaying.memory_file_size("u2") < size_before_decay

