"""JSONL replay recorder and deterministic step/seek playback controller."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .engine import TFTGameEngine
from .types import Action, ActionType, Phase

ACTION_LABELS = {
    ActionType.END_PLANNING: "結束備戰",
    ActionType.BUY_SHOP: "購買商店英雄",
    ActionType.SELL_UNIT: "賣出英雄",
    ActionType.REROLL: "刷新商店 (D牌)",
    ActionType.BUY_XP: "購買經驗 (F)",
    ActionType.MOVE_UNIT: "移動/布陣英雄",
    ActionType.EQUIP_ITEM: "裝備/合成道具",
    ActionType.BUY_WISP: "購買神火",
    ActionType.PICK_AUGMENT: "選擇增幅裝置",
    ActionType.REROLL_AUGMENT: "刷新增幅裝置",
    ActionType.PICK_CAROUSEL: "選秀拿牌",
    ActionType.USE_REMOVER: "使用裝備卸除器",
}


def save_replay(
    out_path: str | Path,
    seed: int,
    config_name: str,
    replay_log: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "type": "header",
        "seed": seed,
        "config_name": config_name,
        "total_steps": len(replay_log),
        "metadata": metadata or {},
    }
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(header, ensure_ascii=False) + "\n")
        for rec in replay_log:
            f.write(json.dumps({"type": "step", **rec}, ensure_ascii=False) + "\n")
    return path


def load_replay(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Empty replay file: {path}")
    header = json.loads(lines[0])
    steps = [json.loads(line) for line in lines[1:] if line.strip()]
    return header, steps


def describe_step(record: dict[str, Any]) -> str:
    pid = record["player_id"]
    kind_val, a1, a2 = record["action"]
    kind = ActionType(kind_val)
    label = ACTION_LABELS.get(kind, kind.name)
    stage = record.get("stage", "?-?")
    if kind == ActionType.BUY_SHOP:
        detail = f"第 {a1 + 1} 格"
    elif kind == ActionType.PICK_CAROUSEL:
        detail = f"選秀 #{a1 + 1}"
    elif kind == ActionType.PICK_AUGMENT:
        detail = f"選項 #{a1 + 1}"
    elif kind == ActionType.MOVE_UNIT:
        detail = f"{a1} -> {a2}"
    elif kind == ActionType.EQUIP_ITEM:
        detail = f"裝備#{a1} -> 格{a2}"
    elif kind == ActionType.USE_REMOVER:
        detail = f"格{a1}"
    else:
        detail = ""
    suffix = f" ({detail})" if detail else ""
    return f"[{stage}] P{pid} {label}{suffix}"


class ReplayController:
    """Deterministic forward/backward/round-skip replay engine."""

    def __init__(self, config_path: str | Path, replay_path: str | Path) -> None:
        self.config_path = Path(config_path)
        self.replay_path = Path(replay_path)
        self.header, self.steps = load_replay(self.replay_path)
        self.seed = int(self.header["seed"])
        self.engine = TFTGameEngine(self.config_path, seed=self.seed, record_replay=False)
        self.cursor = 0  # Number of steps already applied

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    @property
    def at_end(self) -> bool:
        return self.cursor >= len(self.steps) or self.engine.state.phase == Phase.GAME_OVER

    def reset(self) -> None:
        self.engine.reset(seed=self.seed)
        self.cursor = 0

    def step_forward(self, count: int = 1) -> int:
        applied = 0
        for _ in range(count):
            if self.cursor >= len(self.steps):
                break
            rec = self.steps[self.cursor]
            kind_val, a1, a2 = rec["action"]
            ok = self.engine.step(int(rec["player_id"]), Action(ActionType(kind_val), int(a1), int(a2)))
            self.cursor += 1
            if ok:
                applied += 1
        return applied

    def seek(self, target_step: int) -> None:
        target = max(0, min(len(self.steps), target_step))
        if target < self.cursor:
            self.reset()
        if target > self.cursor:
            self.step_forward(target - self.cursor)

    def step_backward(self, count: int = 1) -> None:
        self.seek(self.cursor - count)

    def step_next_round(self) -> None:
        if self.at_end:
            return
        start_turn = self.engine.state.turn_count
        start_phase = self.engine.state.phase
        while not self.at_end:
            self.step_forward(1)
            if self.engine.state.turn_count != start_turn or (
                start_phase != Phase.PLANNING and self.engine.state.phase == Phase.PLANNING
            ):
                break

    def recent_log_lines(self, limit: int = 6) -> list[str]:
        start = max(0, self.cursor - limit)
        if start == self.cursor:
            return ["(開局初始狀態，按 → 或空白鍵開始播放)"]
        return [f"#{i + 1:03d} {describe_step(self.steps[i])}" for i in range(start, self.cursor)]
