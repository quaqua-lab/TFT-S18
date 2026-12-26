"""Textual TUI Replay Viewer for stepping through human or trained RL matches."""

from __future__ import annotations

from pathlib import Path

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Footer, Static

from tft_s18.core.replay import ReplayController
from .state_helpers import (
    compute_trait_lines,
    format_augment_lines,
    format_combat_summary,
    format_header_bar,
    format_item_bag,
    format_lobby_lines,
    format_shop_card,
    format_unit_cell,
)


class TFTReplayApp(App[None]):
    """Interactive pure-text replay viewer with step/round scrub, auto-play, and 8-player scout."""

    TITLE = "TFT S18 Replay Viewer"
    BINDINGS = [
        Binding("space", "toggle_play", "空白 播放/暫停"),
        Binding("right", "step_next", "→ 下一步"),
        Binding("left", "step_prev", "← 上一步"),
        Binding("n", "next_round", "N 下一回合"),
        Binding("s", "cycle_speed", "S 倍速"),
        Binding("r", "restart", "R 重播"),
        Binding("0", "scout(0)", "P0"),
        Binding("1", "scout(0)", "P0", show=False),
        Binding("2", "scout(1)", "P1", show=False),
        Binding("3", "scout(2)", "P2", show=False),
        Binding("4", "scout(3)", "P3", show=False),
        Binding("5", "scout(4)", "P4", show=False),
        Binding("6", "scout(5)", "P5", show=False),
        Binding("7", "scout(6)", "P6", show=False),
        Binding("8", "scout(7)", "P7", show=False),
        Binding("q", "quit", "離開"),
    ]

    CSS = """
    Screen {
        layout: vertical;
        background: #0f141e;
        color: #e6edf3;
    }
    #top-bar {
        height: 3;
        padding: 0 1;
        background: #172133;
        border-bottom: solid #2b3b55;
        content-align: left middle;
    }
    #main-arena {
        height: 1fr;
        layout: horizontal;
    }
    #left-panel {
        width: 24;
        padding: 1;
        border-right: solid #2b3b55;
        background: #131a27;
    }
    #center-panel {
        width: 1fr;
        padding: 0 1;
    }
    #right-panel {
        width: 40;
        padding: 1;
        border-left: solid #2b3b55;
        background: #131a27;
        overflow-y: auto;
    }
    .panel-title {
        color: #7cc4fa;
        text-style: bold;
        margin-bottom: 1;
    }
    .hex-row {
        height: 4;
        width: 100%;
    }
    .hex-row-odd {
        padding-left: 4;
    }
    .hex-cell {
        width: 1fr;
        height: 3;
        min-width: 9;
        margin: 0 1 0 0;
        background: #1c2638;
        border: tall #334766;
        content-align: center middle;
    }
    #bench-row {
        height: 4;
        margin-top: 1;
        border-top: solid #2b3b55;
        padding-top: 1;
    }
    .bench-cell {
        width: 1fr;
        height: 3;
        min-width: 8;
        margin: 0 1 0 0;
        background: #18202f;
        border: tall #394861;
        content-align: center middle;
    }
    .lobby-btn {
        width: 100%;
        height: 3;
        content-align: left middle;
        background: #1a2233;
    }
    #item-bag, #combat-box, #action-log {
        margin-top: 1;
        padding: 1;
        background: #182235;
        border: solid #2b3b55;
        height: auto;
    }
    #bottom-dock {
        height: 11;
        padding: 0 1;
        background: #151e2e;
        border-top: solid #2b3b55;
    }
    #playback-bar {
        height: 3;
        margin-top: 0;
    }
    .pb-btn {
        width: 14;
        height: 3;
        margin-right: 1;
        background: #22304a;
    }
    #progress-txt {
        content-align: left middle;
        padding-left: 1;
        color: #f5d77f;
    }
    #shop-row {
        height: 5;
        margin-top: 1;
    }
    .shop-cell {
        width: 1fr;
        height: 5;
        margin-right: 1;
        background: #1e2b42;
        border: tall #3d5680;
        content-align: center middle;
    }
    .cost-1 {
        border: tall #64748b;
        color: #cbd5e1;
        background: #1a2230;
    }
    .cost-2 {
        border: tall #22c55e;
        color: #86efac;
        background: #12261e;
    }
    .cost-3 {
        border: tall #3b82f6;
        color: #93c5fd;
        background: #132138;
    }
    .cost-4 {
        border: tall #a855f7;
        color: #d8b4fe;
        background: #221736;
    }
    .cost-5 {
        border: heavy #f59e0b;
        color: #fde68a;
        background: #2e220f;
    }
    .wisp-cell {
        background: #2c1e4a;
        border: heavy #c084fc;
        color: #f3e8ff;
    }
    """

    SPEED_INTERVALS = (0.5, 0.2, 0.06)
    SPEED_LABELS = ("1x", "2.5x", "8x")

    def __init__(self, config_path: str | Path, replay_path: str | Path) -> None:
        super().__init__()
        self.ctrl = ReplayController(config_path=config_path, replay_path=replay_path)
        self.scout_pid = 0
        self._lobby_row_to_pid: list[int] = list(range(8))
        self.playing = False
        self.speed_idx = 0
        self._timer = None

    def compose(self) -> ComposeResult:
        yield Static("", id="top-bar")

        with Horizontal(id="main-arena"):
            with Vertical(id="left-panel"):
                yield Static("特性", classes="panel-title")
                yield Static("", id="trait-list")
                yield Static("增幅裝置", classes="panel-title")
                yield Static("", id="augment-list")
                yield Static("裝備欄 (未裝備)", classes="panel-title")
                yield Static("", id="item-bag")
                yield Static("最近操作紀錄", classes="panel-title")
                yield Static("", id="action-log")

            with Vertical(id="center-panel"):
                with Vertical(id="board-container"):
                    for r in range(4):
                        cls = "hex-row hex-row-odd" if (r % 2 == 1) else "hex-row"
                        with Horizontal(classes=cls):
                            for c in range(7):
                                yield Static("·", id=f"hex-{r}-{c}", classes="hex-cell")
                with Horizontal(id="bench-row"):
                    for b in range(9):
                        yield Static("·", id=f"bench-{b}", classes="bench-cell")

            with Vertical(id="right-panel"):
                yield Static("8 人血量 (點選/1-8 偵察)", classes="panel-title")
                for row_idx in range(8):
                    yield Button("", id=f"lobby-row-{row_idx}", classes="lobby-btn")
                yield Static("", id="combat-box")

        with Vertical(id="bottom-dock"):
            with Horizontal(id="playback-bar"):
                yield Button("⏮ 重播", id="pb-reset", classes="pb-btn")
                yield Button("◀ 上一步", id="pb-prev", classes="pb-btn")
                yield Button("▶ 播放", id="pb-play", classes="pb-btn")
                yield Button("▶ 下一步", id="pb-next", classes="pb-btn")
                yield Button("⏭ 下回合", id="pb-round", classes="pb-btn")
                yield Button("倍速 1x", id="pb-speed", classes="pb-btn")
                yield Static("", id="progress-txt")
            with Horizontal(id="shop-row"):
                for idx in range(5):
                    yield Static("", id=f"shop-{idx}", classes="shop-cell")

        yield Footer()

    def on_mount(self) -> None:
        self._timer = self.set_interval(self.SPEED_INTERVALS[self.speed_idx], self._on_tick, pause=True)
        self._refresh_ui()

    def _on_tick(self) -> None:
        if not self.playing:
            return
        if self.ctrl.at_end:
            self.playing = False
            if self._timer is not None:
                self._timer.pause()
        else:
            self.ctrl.step_forward(1)
        self._refresh_ui()

    # ------------------------------------------------------------------
    # Playback actions
    # ------------------------------------------------------------------
    def action_toggle_play(self) -> None:
        self.playing = not self.playing
        if self._timer is not None:
            if self.playing:
                self._timer.resume()
            else:
                self._timer.pause()
        self._refresh_ui()

    def action_step_next(self) -> None:
        self.ctrl.step_forward(1)
        self._refresh_ui()

    def action_step_prev(self) -> None:
        self.ctrl.step_backward(1)
        self._refresh_ui()

    def action_next_round(self) -> None:
        self.ctrl.step_next_round()
        self._refresh_ui()

    def action_restart(self) -> None:
        self.playing = False
        if self._timer is not None:
            self._timer.pause()
        self.ctrl.reset()
        self._refresh_ui()

    def action_cycle_speed(self) -> None:
        self.speed_idx = (self.speed_idx + 1) % len(self.SPEED_INTERVALS)
        if self._timer is not None:
            self._timer.stop()
            self._timer = self.set_interval(
                self.SPEED_INTERVALS[self.speed_idx],
                self._on_tick,
                pause=not self.playing,
            )
        self._refresh_ui()

    def action_scout(self, pid: int) -> None:
        self.scout_pid = max(0, min(7, pid))
        self._refresh_ui()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid.startswith("lobby-row-"):
            row_idx = int(bid.split("-")[2])
            self.action_scout(self._lobby_row_to_pid[row_idx])
        elif bid == "pb-reset":
            self.action_restart()
        elif bid == "pb-prev":
            self.action_step_prev()
        elif bid == "pb-play":
            self.action_toggle_play()
        elif bid == "pb-next":
            self.action_step_next()
        elif bid == "pb-round":
            self.action_next_round()
        elif bid == "pb-speed":
            self.action_cycle_speed()

    def _refresh_ui(self) -> None:
        engine = self.ctrl.engine
        viewed = engine.state.players[self.scout_pid]

        self.query_one("#top-bar", Static).update(
            format_header_bar(engine, self.scout_pid, self.scout_pid)
        )
        self.query_one("#trait-list", Static).update("\n".join(compute_trait_lines(engine, viewed)))
        aug_txt = format_augment_lines(viewed.augments)
        self.query_one("#augment-list", Static).update(aug_txt)
        self.query_one("#item-bag", Static).update(format_item_bag(viewed))
        self.query_one("#action-log", Static).update("\n".join(self.ctrl.recent_log_lines(6)))

        for r in range(4):
            for c in range(7):
                unit = viewed.board.get((r, c))
                cell = self.query_one(f"#hex-{r}-{c}", Static)
                cell.update(format_unit_cell(unit, engine.unit_defs))
                u_cost = engine.unit_defs[unit.def_id].cost if unit is not None else 0
                for k in range(1, 6):
                    cell.set_class(u_cost == k, f"cost-{k}")

        for b in range(9):
            unit = viewed.bench[b]
            cell = self.query_one(f"#bench-{b}", Static)
            cell.update(format_unit_cell(unit, engine.unit_defs))
            u_cost = engine.unit_defs[unit.def_id].cost if unit is not None else 0
            for k in range(1, 6):
                cell.set_class(u_cost == k, f"cost-{k}")

        lobby_rows = format_lobby_lines(engine, self.scout_pid, human_pid=0)
        for row_idx, (pid, label) in enumerate(lobby_rows):
            self._lobby_row_to_pid[row_idx] = pid
            self.query_one(f"#lobby-row-{row_idx}", Button).label = label

        self.query_one("#combat-box", Static).update(format_combat_summary(engine, self.scout_pid, use_markup=True))

        for idx in range(5):
            label, is_wisp = format_shop_card(engine, viewed, idx)
            cell = self.query_one(f"#shop-{idx}", Static)
            cell.update(label)
            cell.set_class(is_wisp, "wisp-cell")
            cid = None if is_wisp else viewed.shop[idx]
            s_cost = engine.unit_defs[cid].cost if cid is not None else 0
            for k in range(1, 6):
                cell.set_class(s_cost == k, f"cost-{k}")

        self.query_one("#pb-play", Button).label = "⏸ 暫停" if self.playing else "▶ 播放"
        self.query_one("#pb-speed", Button).label = f"倍速 {self.SPEED_LABELS[self.speed_idx]}"
        status = "播放中" if self.playing else ("已結束" if self.ctrl.at_end else "暫停")
        self.query_one("#progress-txt", Static).update(
            f"Step {self.ctrl.cursor}/{self.ctrl.total_steps} ({status}) | Seed {self.ctrl.seed}"
        )
