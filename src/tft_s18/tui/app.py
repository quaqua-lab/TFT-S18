"""Textual TUI human-playable client for TFT Set 18."""

from __future__ import annotations

from pathlib import Path

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Footer, Static

from tft_s18.core import Action, ActionType, Phase, TFTGameEngine
from tft_s18.rl.bots import HeuristicBot
from .state_helpers import (
    compute_trait_lines,
    format_combat_summary,
    format_header_bar,
    format_lobby_lines,
    format_shop_card,
    format_unit_cell,
    item_short_name,
)


class TFTTextualApp(App[None]):
    """Pure-text TFT Set 18 layout matching original board, traits, bench, shop, and Wisps."""

    TITLE = "TFT S18 Text Edition"
    BINDINGS = [
        Binding("d", "reroll", "D 刷新(2g)"),
        Binding("f", "buy_xp", "F 買經驗(4g)"),
        Binding("e", "sell_selected", "E 賣牌"),
        Binding("w", "toggle_deploy", "W 上下場"),
        Binding("enter", "end_planning", "結束備戰"),
        Binding("0", "scout(0)", "回自己"),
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
        width: 28;
        padding: 1;
        border-left: solid #2b3b55;
        background: #131a27;
    }
    .panel-title {
        color: #7cc4fa;
        text-style: bold;
        margin-bottom: 1;
    }
    #board-container {
        height: auto;
        margin-top: 1;
    }
    .hex-row {
        height: 4;
        width: 100%;
    }
    .hex-row-odd {
        padding-left: 4;
    }
    .hex-btn {
        width: 1fr;
        height: 3;
        min-width: 9;
        margin: 0 1 0 0;
        background: #1c2638;
        border: tall #334766;
    }
    .hex-front {
        background: #1e2a3f;
    }
    .hex-selected {
        border: heavy #f5c542;
        background: #2f3b52;
    }
    #bench-row {
        height: 4;
        margin-top: 1;
        border-top: solid #2b3b55;
        padding-top: 1;
    }
    .bench-btn {
        width: 1fr;
        height: 3;
        min-width: 8;
        margin: 0 1 0 0;
        background: #18202f;
        border: tall #394861;
    }
    #item-bag {
        height: auto;
        margin-top: 1;
    }
    .item-btn {
        width: 100%;
        height: 3;
        margin-bottom: 0;
        background: #222b3d;
    }
    .item-selected {
        border: heavy #50e389;
    }
    .lobby-btn {
        width: 100%;
        height: 3;
        content-align: left middle;
        background: #1a2233;
    }
    #combat-box {
        margin-top: 1;
        padding: 1;
        background: #182235;
        border: solid #2b3b55;
        height: auto;
    }
    #bottom-dock {
        height: 9;
        padding: 0 1;
        background: #151e2e;
        border-top: solid #2b3b55;
    }
    #status-line {
        height: 1;
        color: #f5d77f;
    }
    #shop-row {
        height: 6;
        margin-top: 1;
    }
    .ctrl-btn {
        width: 15;
        height: 5;
        margin-right: 1;
        background: #22304a;
    }
    .shop-btn {
        width: 1fr;
        height: 5;
        margin-right: 1;
        background: #1e2b42;
        border: tall #3d5680;
    }
    .wisp-btn {
        background: #2c1e4a;
        border: heavy #c084fc;
        color: #f3e8ff;
    }
    #phase-overlay {
        height: 6;
        margin-top: 1;
    }
    .choice-btn {
        width: 1fr;
        height: 5;
        margin-right: 1;
        background: #22354a;
        border: tall #4ea1f3;
    }
    """

    def __init__(self, config_path: str | Path, seed: int = 42) -> None:
        super().__init__()
        self.engine = TFTGameEngine(config_path=config_path, seed=seed, record_replay=True)
        self.human_pid = 0
        self.scout_pid = 0
        self._lobby_row_to_pid: list[int] = list(range(8))
        self.bots = {pid: HeuristicBot(econ_floor=20 + (pid % 3) * 15) for pid in range(1, 8)}
        self.selected_slot: int | None = None  # 0..8 bench, 9..36 board
        self.selected_item_idx: int | None = None
        self.status_msg = "歡迎來到 TFT S18 純文字版！點擊或使用 D/F/E/W/Enter 操作。"

    def compose(self) -> ComposeResult:
        yield Static("", id="top-bar")

        with Horizontal(id="main-arena"):
            with Vertical(id="left-panel"):
                yield Static("羈絆 (Traits)", classes="panel-title")
                yield Static("", id="trait-list")
                yield Static("增幅裝置", classes="panel-title")
                yield Static("", id="augment-list")
                yield Static("裝備欄 (點選後點英雄)", classes="panel-title")
                yield Vertical(id="item-bag")

            with Vertical(id="center-panel"):
                with Vertical(id="board-container"):
                    for r in range(4):
                        row_classes = "hex-row hex-row-odd" if (r % 2 == 1) else "hex-row"
                        with Horizontal(classes=row_classes):
                            for c in range(7):
                                extra = "hex-btn hex-front" if r <= 1 else "hex-btn"
                                yield Button("·", id=f"hex-{r}-{c}", classes=extra)
                with Horizontal(id="bench-row"):
                    for b in range(9):
                        yield Button("·", id=f"bench-{b}", classes="bench-btn")

            with Vertical(id="right-panel"):
                yield Static("8 人血量 (按 1-8 偵察)", classes="panel-title")
                for row_idx in range(8):
                    yield Button("", id=f"lobby-row-{row_idx}", classes="lobby-btn")
                yield Static("", id="combat-box")

        with Vertical(id="bottom-dock"):
            yield Static(self.status_msg, id="status-line")
            with Horizontal(id="shop-row"):
                yield Button("F 買經驗\n4g (+4XP)", id="ctrl-xp", classes="ctrl-btn")
                yield Button("D 刷新\n2g", id="ctrl-reroll", classes="ctrl-btn")
                yield Button("Enter\n結束備戰", id="ctrl-end", classes="ctrl-btn")
                for idx in range(5):
                    yield Button("", id=f"shop-{idx}", classes="shop-btn")
            yield Horizontal(id="phase-overlay")

        yield Footer()

    def on_mount(self) -> None:
        self._refresh_ui()

    # ------------------------------------------------------------------
    # Engine dispatch + automatic 7-bot stepping
    # ------------------------------------------------------------------
    def _dispatch(self, action: Action, ok_msg: str = "") -> None:
        if self.scout_pid != self.human_pid:
            self.scout_pid = self.human_pid
        ok = self.engine.step(self.human_pid, action)
        if not ok:
            self.status_msg = "此操作目前無法執行（金幣、人口或階段限制）。"
        else:
            if ok_msg:
                self.status_msg = ok_msg
            self._advance_bots()
        self._refresh_ui()

    def _advance_bots(self) -> None:
        while self.engine.state.phase != Phase.GAME_OVER:
            human = self.engine.state.players[self.human_pid]
            if human.alive and not human.planning_done:
                break
            for pid, bot in self.bots.items():
                if self.engine.state.phase == Phase.GAME_OVER:
                    break
                if self.engine.state.players[pid].alive and not self.engine.state.players[pid].planning_done:
                    bot.act_full_phase(self.engine, pid)
            if not human.alive:
                break

    # ------------------------------------------------------------------
    # Keyboard shortcuts
    # ------------------------------------------------------------------
    def action_reroll(self) -> None:
        self._dispatch(Action(ActionType.REROLL), "已刷新商店。")

    def action_buy_xp(self) -> None:
        self._dispatch(Action(ActionType.BUY_XP), "已購買 4 點經驗值。")

    def action_end_planning(self) -> None:
        self.selected_slot = None
        self.selected_item_idx = None
        self._dispatch(Action(ActionType.END_PLANNING), "備戰結束，戰鬥結算完成！")

    def action_sell_selected(self) -> None:
        if self.selected_slot is None:
            self.status_msg = "請先點選要賣出的英雄，再按 E。"
            self._refresh_ui()
            return
        if self.selected_slot < 9:
            act = Action(ActionType.SELL_UNIT, 0, self.selected_slot)
        else:
            act = Action(ActionType.SELL_UNIT, 1, self.selected_slot - 9)
        self.selected_slot = None
        self._dispatch(act, "已賣出英雄並回收金幣與裝備。")

    def action_toggle_deploy(self) -> None:
        if self.selected_slot is None:
            self.status_msg = "請先點選場上或備戰席的英雄，再按 W 上下場。"
            self._refresh_ui()
            return
        p = self.engine.state.players[self.human_pid]
        if self.selected_slot < 9:
            for r in range(4):
                for c in range(7):
                    if (r, c) not in p.board:
                        dst = 9 + r * 7 + c
                        src = self.selected_slot
                        self.selected_slot = None
                        self._dispatch(Action(ActionType.MOVE_UNIT, src, dst), "已派上棋盤。")
                        return
        else:
            for b, u in enumerate(p.bench):
                if u is None:
                    src = self.selected_slot
                    self.selected_slot = None
                    self._dispatch(Action(ActionType.MOVE_UNIT, src, b), "已撤回備戰席。")
                    return
        self.status_msg = "沒有空位可以上下場。"
        self._refresh_ui()

    def action_scout(self, pid: int) -> None:
        self.scout_pid = max(0, min(7, pid))
        self.selected_slot = None
        self.selected_item_idx = None
        self._refresh_ui()

    # ------------------------------------------------------------------
    # Mouse click handlers
    # ------------------------------------------------------------------
    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""

        if bid.startswith("lobby-row-"):
            row_idx = int(bid.split("-")[2])
            self.action_scout(self._lobby_row_to_pid[row_idx])
            return
        if bid == "ctrl-xp":
            self.action_buy_xp()
            return
        if bid == "ctrl-reroll":
            self.action_reroll()
            return
        if bid == "ctrl-end":
            self.action_end_planning()
            return
        if bid.startswith("shop-"):
            idx = int(bid.split("-")[1])
            p = self.engine.state.players[self.human_pid]
            if idx == 4 and p.active_wisp_offer is not None:
                self._dispatch(Action(ActionType.BUY_WISP), f"已購買神火：{p.active_wisp_offer['name']}！")
            else:
                self._dispatch(Action(ActionType.BUY_SHOP, idx), f"已購買商店第 {idx + 1} 格英雄。")
            return
        if bid.startswith("carousel-"):
            idx = int(bid.split("-")[1])
            self._dispatch(Action(ActionType.PICK_CAROUSEL, idx), "已完成聯合徵召選秀！")
            return
        if bid.startswith("aug-"):
            idx = int(bid.split("-")[1])
            self._dispatch(Action(ActionType.PICK_AUGMENT, idx), "已選擇增幅裝置！")
            return
        if bid.startswith("item-"):
            idx = int(bid.split("-")[1])
            self.selected_item_idx = None if self.selected_item_idx == idx else idx
            self.selected_slot = None
            self.status_msg = "已選取裝備，請點擊棋盤或備戰席上的英雄穿戴/合成。"
            self._refresh_ui()
            return
        if bid.startswith("hex-") or bid.startswith("bench-"):
            if self.scout_pid != self.human_pid:
                self.status_msg = "偵察他家盤面中，按 0 可切回自己的盤面操作。"
                self._refresh_ui()
                return
            if bid.startswith("hex-"):
                _, r_s, c_s = bid.split("-")
                code = 9 + int(r_s) * 7 + int(c_s)
            else:
                code = int(bid.split("-")[1])
            self._handle_slot_click(code)

    def _handle_slot_click(self, code: int) -> None:
        if self.selected_item_idx is not None:
            idx = self.selected_item_idx
            self.selected_item_idx = None
            self._dispatch(Action(ActionType.EQUIP_ITEM, idx, code), "已裝備/合成道具！")
            return

        if self.selected_slot is None:
            if self.engine._get_slot(self.engine.state.players[self.human_pid], code) is not None:
                self.selected_slot = code
                self.status_msg = "已選取英雄：點其他格子移動/交換，按 W 上下場，按 E 賣牌。"
            self._refresh_ui()
            return

        if self.selected_slot == code:
            self.selected_slot = None
            self._refresh_ui()
            return

        src = self.selected_slot
        self.selected_slot = None
        self._dispatch(Action(ActionType.MOVE_UNIT, src, code), "已移動英雄位置。")

    # ------------------------------------------------------------------
    # Full screen re-render from read-only engine.state
    # ------------------------------------------------------------------
    def _refresh_ui(self) -> None:
        state = self.engine.state
        human = state.players[self.human_pid]
        viewed = state.players[self.scout_pid]

        self.query_one("#top-bar", Static).update(
            format_header_bar(self.engine, self.human_pid, self.scout_pid)
        )
        self.query_one("#trait-list", Static).update(
            "\n".join(compute_trait_lines(self.engine, viewed))
        )
        aug_txt = "\n".join(f"◆ {a}" for a in viewed.augments) if viewed.augments else "(尚未選擇)"
        self.query_one("#augment-list", Static).update(aug_txt)

        bag = self.query_one("#item-bag", Vertical)
        bag.remove_children()
        if not human.items:
            bag.mount(Static("(無備用裝備)"))
        else:
            self._item_gen = getattr(self, "_item_gen", 0) + 1
            for idx, iid in enumerate(human.items[:8]):
                cls = "item-btn item-selected" if self.selected_item_idx == idx else "item-btn"
                bag.mount(Button(f"[{item_short_name(iid)}] {iid}", id=f"item-{idx}-{self._item_gen}", classes=cls))

        for r in range(4):
            for c in range(7):
                code = 9 + r * 7 + c
                btn = self.query_one(f"#hex-{r}-{c}", Button)
                unit = viewed.board.get((r, c))
                sel = (self.scout_pid == self.human_pid) and (self.selected_slot == code)
                btn.label = format_unit_cell(unit, self.engine.unit_defs, selected=sel)
                btn.set_class(sel, "hex-selected")

        for b in range(9):
            btn = self.query_one(f"#bench-{b}", Button)
            unit = viewed.bench[b]
            sel = (self.scout_pid == self.human_pid) and (self.selected_slot == b)
            btn.label = format_unit_cell(unit, self.engine.unit_defs, selected=sel)
            btn.set_class(sel, "hex-selected")

        lobby_rows = format_lobby_lines(self.engine, self.scout_pid, self.human_pid)
        for row_idx, (pid, label) in enumerate(lobby_rows):
            self._lobby_row_to_pid[row_idx] = pid
            btn = self.query_one(f"#lobby-row-{row_idx}", Button)
            btn.label = label

        self.query_one("#combat-box", Static).update(
            format_combat_summary(self.engine, self.human_pid)
        )

        shop_row = self.query_one("#shop-row", Horizontal)
        overlay = self.query_one("#phase-overlay", Horizontal)
        overlay.remove_children()

        if state.phase == Phase.PLANNING:
            shop_row.display = True
            overlay.display = False
            for idx in range(5):
                btn = self.query_one(f"#shop-{idx}", Button)
                label, is_wisp = format_shop_card(self.engine, human, idx)
                btn.label = label
                btn.set_class(is_wisp, "wisp-btn")
        elif state.phase == Phase.CAROUSEL:
            shop_row.display = False
            overlay.display = True
            self.status_msg = "【聯合徵召選秀】請點擊下方英雄＋散件組合："
            for idx, (cid, iid) in enumerate(state.carousel_pool[:9]):
                uname = self.engine.unit_defs[cid].name
                overlay.mount(
                    Button(f"{uname}\n+[{item_short_name(iid)}]", id=f"carousel-{idx}", classes="choice-btn")
                )
        elif state.phase == Phase.AUGMENT:
            shop_row.display = False
            overlay.display = True
            self.status_msg = "【增幅裝置 3 選 1】請點擊選擇本場強化："
            for idx, aug in enumerate(human.augment_offers):
                overlay.mount(
                    Button(
                        f"[{aug['tier'].upper()}] {aug['name']}\n({aug['effect']})",
                        id=f"aug-{idx}",
                        classes="choice-btn",
                    )
                )
        else:
            shop_row.display = False
            overlay.display = True
            self.status_msg = f"對局結束！你的最終名次：第 {human.placement} 名（按 Q 離開）。"
            overlay.mount(Static(self.status_msg))

        self.query_one("#status-line", Static).update(self.status_msg)
