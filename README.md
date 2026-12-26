# TFT Set 18 獨立純文字強化學習模擬器與代理系統（TFT-S18）

> **報告人**：詹竣凱（114502011）  
> **開發模式**：全流程生成式 AI（Google Gemini）輔助設計、實作、規則審計、除錯與實驗分析  
> **專案定位**：不依賴官方客戶端與 OCR 影像辨識，以純 Python 3.10+ 從零打造聯盟戰棋 Set 18（Enchanted Wilds）8 人完整模擬器、繁體中文 Textual 互動介面、JSONL 戰局重播系統，以及「六大策略專家採樣 → 遮罩 BC → DAgger → PFSP Self-Play PPO」四階段強化學習對戰代理。

![TFT Set 18 強化學習訓練曲線 2×2 總覽](figures_zh/fig4_report_summary_2x2.png)

## 1. 專案核心特色

1. **完整 Set 18 純文字解耦模擬引擎（`src/tft_s18/core/`）**
   - 完整涵蓋 **65 位英雄**（27 物理／38 魔法技能分流）、**35 種羈絆**、**53 件裝備**（36 合成成裝＋9 轉職徽章＋散件規則與竊賊手套獨佔 3 格）、**36 個增幅裝置**與 **35 種神火規則**。
   - **1,227 張牌池嚴格守恆**與 **0.25s/Tick 確定性 4×7 六角格戰鬥引擎**（含尋路、攻距、魔力累積、施法、群體護盾、無盡／法爆 1.4× 技能爆擊與加時賽）。
2. **435 維狀態 × 98 維動態遮罩動作空間（`src/tft_s18/rl/`）**
   - `obs_encoder.py` 編碼玩家血量、金幣利息、連勝／連敗、等級經驗、商店 5 格、棋盤與備戰席單位星等／費用／裝備、35 羈絆激活進度與回合階段。
   - `action_space.py` 逐幀輸出嚴格布林動作遮罩（985/985 一致性驗證），由 `MaskablePPO` 自動屏蔽非法操作。
   - 支援 **MLP 骨幹**（單策略高速收斂）與 **Entity Attention 骨幹**（v20 多策略跨英雄關聯推理）。
3. **原創四維陣容戰鬥力評分與防刷分機制（`power_score.py`、`rewards.py`）**
   - 0–100 分「陣容戰鬥力評分（Board Power Score）」整合星級高費上限、裝備集中度、羈絆深度與戰鬥效率，並搭配名次絕對優先（Rank-Gated）與權重封頂。
   - v20 導入 **高水位線（High-Water-Mark）2★/3★ 真升星追蹤**與**嚴格對稱 PBRS（−4/+4）**，根治 v19 買賣 1 費卡刷分漏洞（循環淨利歸零至 `0.0000`）。
4. **繁體中文 Textual TUI 與 JSONL 戰局重播（`src/tft_s18/tui/`）**
   - 100% 官方繁體中文譯名（`data_zh.py`），支援人機實玩（`play_human.py`）與戰局逐幀回放（`watch_replay.py`），提供 8 倍速播放、單步回溯、8 家盤面偵察與戰鬥傷害／承傷結算表。

## 2. 介面展示與訓練曲線

### 繁體中文 Textual TUI 戰局重播與 8 家偵察
![繁體中文 Textual TUI 戰局重播畫面](docs/images/tui_replay_demo.png)

### 四階段強化學習訓練曲線（收錄於 `figures_zh/`）
| 行為克隆（BC）25 Epochs 收斂曲線 | DAgger → PFSP Self-Play 評估名次與吃分率 |
| :---: | :---: |
| ![BC 曲線](figures_zh/fig1_bc_curves.png) | ![評估進程](figures_zh/fig2_eval_progression.png) |

![TensorBoard 145 萬步 PPO 訓練曲線](figures_zh/fig3_ppo_tensorboard.png)

## 3. 完整實驗數據與評測紀錄

本專案所有原始實驗數據皆完整收錄於 [`logs/`](logs/) 與 [`tb_logs/`](tb_logs/)，並可直接以 `scripts/plot_training_curves.py` 重繪全部圖表。

### 3.1 各訓練階段關鍵指標

| 階段 | 對應腳本與紀錄檔 | 關鍵設定 | 驗證結果 |
| :--- | :--- | :--- | :--- |
| **Stage 1：專家採樣** | `scripts/collect_bc_data.py` → `data/bc_expert_dataset.npz` | 六大策略 8-Pillar 規則專家（吃分率 80%–100%） | 118,535 筆高品質示範（100 場基準 1.02 名） |
| **Stage 2：遮罩 BC 預訓練** | `scripts/train_bc.py` → `logs/bc_metrics.csv` | 25 Epochs、自寫 `masked_cross_entropy` | Val Top-1 動作準確率 **60.28%**、Critic RMSE **1.30** |
| **Stage 3：DAgger 互動糾錯** | `scripts/train_dagger.py` → `logs/dagger_metrics.csv` | 4 輪迭代、資料緩衝區擴充至 **224,579 筆** | Train Pi Loss 降至 **0.8322**，Eval 均名 **5.23 / Top-4 40.0%** |
| **Stage 4：PFSP Self-Play PPO** | `scripts/train_self_play.py` → `logs/self_play_metrics.csv` | 18 核 `subproc`、16 世代共 **1,048,576 步**、Rollback Guard | **Gen 15 峰值均名 3.53 / Top-4 80.0%**，晉升 2 位 PFSP 對手池 |

### 3.2 雙大廳正式終局評測（`checkpoints/sp_best.zip`）

| 評測大廳 | 對手配置 | 評測場次 | 平均名次 | Top-4 吃分率 | Win 吃雞率 | 平均戰力（吃雞場） | 名次分布（1st–8th） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **v20 Stage-2 峰值（Gen 15）** | Anchor Eval | 15 | **3.53** | **80.0%** | 6.7% | 51.3 (64.2) | 晉升 `pfsp_pool/sp_iter_015.zip` |
| **基礎大廳正式評測** | 7× `HeuristicBot` | 100 | **4.67** | **51.0%** | 2.0% | 47.4 (68.2) | `{1:2, 2:6, 3:20, 4:23, 5:15, 6:17, 7:12, 8:5}` |
| **專家大廳極限壓測** | 7× `EconExpertPolicy` | 50 | 6.84 | 10.0% | 0.0% | 43.0 (—) | `{1:0, 2:1, 3:2, 4:2, 5:2, 6:7, 7:14, 8:22}` |
| **前期單策略 MLP 基線（對照）** | 7× `HeuristicBot` | 100 | 2.13 | 91.0% | 54.0% | — | `{1:54, 2:14, 3:12, 4:11, 5:6, 6:1, 7:1, 8:1}` |

### 3.3 v1–v20 關鍵演進摘要

- **前期建構（v1 – v9）**：建立純文字解耦引擎、4×7 六角格戰鬥、繁中 Textual TUI、JSONL 重播、裝備卸除器定向直送主力與初版四階段 MLP 管線。
- **中期深化（v10 – v17）**：完成 65 英雄與 53 裝備全規則審計、1,227 張牌池守恆與 985/985 遮罩校驗、備戰席雜牌減量 85.2%（6.36 → 0.94 張）、原創四維陣容戰鬥力評分與六大策略專家深度調校。
- **後期排錯（v18 – v20）**：修復 Gymnasium 1.0 Wrapper 相容與 Textual TUI 動態 ID 碰撞，導入 18 核心 `subproc` 平行訓練、高水位線＋對稱 PBRS 根治買賣 1 費卡 Reward Hacking，並以 Rollback Guard 兩度於崩潰邊緣自動回滾護盤。

## 4. 快速開始（Windows PowerShell）

### 4.1 環境建置
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4.2 人機互動實玩 TUI
```powershell
python scripts/play_human.py --seed 42
```

### 4.3 戰局重播與 8 家偵察 TUI
```powershell
# 直接觀看已錄製的最強模型對局
python scripts/watch_replay.py replays/sp_best_final.jsonl

# 重新以最新模型錄製一場重播檔
python scripts/record_demo_replay.py
```
> 快捷鍵：`Space` 播放／暫停、`← / →` 上／下一步、`n` 下一回合、`s` 切換倍速、`1–8` 偵察對手盤面、`0` 切回自己、`r` 重播、`q` 離開。

### 4.4 模型評測、繪圖與多核訓練
```powershell
# 執行模型評測（可加 --help 查看完整參數）
python scripts/evaluate_agent.py --model checkpoints/sp_best.zip --seeds 100

# 測試純文字引擎模擬速度
python scripts/benchmark_fps.py

# 從 logs/ 與 tb_logs/ 重繪全套繁中訓練曲線圖
python scripts/plot_training_curves.py

# 重現 v20 Stage-2 18 核 PFSP Self-Play PPO 訓練
python scripts/train_self_play.py --init-model checkpoints/sp_best.zip --iterations 16 --steps-per-iter 65536 --n-envs 18 --vec subproc --lr 8e-5 --critic-warmup-steps 4096 --eval-seeds 15

# 開啟 TensorBoard 檢視歷史訓練紀錄
tensorboard --logdir tb_logs
```

### 4.5 執行自動化單元測試
```powershell
python scripts/test_s18_rules.py
python scripts/test_rl_env.py
python scripts/test_bc_pipeline.py
python scripts/test_self_play.py
python scripts/test_replay.py
python scripts/test_tui_helpers.py
```

## 5. 完整專案目錄與實驗紀錄索引

```text
TFT-S18/
├── README.md                                        # 專案完整說明文件
├── requirements.txt                                 # Python 套件相依清單
├── .gitignore                                       # Git 排除設定
├── model_s18_self_play_latest.zip                   # 最新 Self-Play 模型副本（5.14 MB）
├── docs/
│   ├── TFT_S18_RL_Project_Presentation_Complete.pdf # 完整 13 頁期末專案簡報 PDF
│   └── images/
│       ├── tui_replay_demo.png                      # 繁中 Textual TUI 實機重播截圖
│       └── gemini_ai_collab.png                     # Gemini 實機互動設計對話截圖
├── src/tft_s18/
│   ├── data_zh.py                                   # 100% 官方繁體中文英雄／羈絆／裝備／增幅譯名對照
│   ├── core/                                        # 核心模擬器層
│   │   ├── engine.py                                # 8 人回合制主引擎（經濟、選秀、野怪、增幅、神火）
│   │   ├── combat.py                                # 0.25s/Tick 4×7 六角格確定性戰鬥引擎
│   │   ├── traits.py                                # 35 種羈絆計算與層級效果
│   │   ├── pool.py                                  # 1,227 張共享牌池抽卡與嚴格守恆邏輯
│   │   ├── economy.py                               # 利息、連勝連敗、升級經驗曲線
│   │   ├── power_score.py                           # 原創 0–100 四維陣容戰鬥力評分模型
│   │   ├── replay.py                                # JSONL 確定性戰局錄製與讀取器
│   │   └── types.py                                 # 資料結構與狀態定義
│   ├── rl/                                          # 強化學習介面與演算法層
│   │   ├── env.py                                   # Gymnasium 1.0 標準環境封裝
│   │   ├── obs_encoder.py                           # 435 維結構化觀測編碼器
│   │   ├── action_space.py                          # 98 維離散動作空間與動態遮罩編解碼器
│   │   ├── rewards.py                               # 高水位線＋對稱 PBRS 防刷分獎勵函數
│   │   ├── networks.py                              # MLP / Entity Attention 雙骨幹網路
│   │   ├── self_play.py                             # PFSP 歷史對手池與 Elo 動態排程
│   │   └── bots.py                                  # HeuristicBot 與六大策略 8-Pillar 專家代理
│   └── tui/                                         # Textual 終端機互動介面層
│       ├── app.py                                   # 人機對戰互動 TUI（含動態 ID 碰撞修復）
│       ├── replay_viewer.py                         # JSONL 戰局重播與 8 家偵察 TUI
│       └── state_helpers.py                         # 盤面渲染與文字格式化輔助工具
├── scripts/                                         # 訓練、評測、重播、繪圖與測試腳本（19 支）
│   ├── play_human.py / watch_replay.py / record_demo_replay.py
│   ├── collect_bc_data.py / train_bc.py / train_dagger.py / train_ppo.py / train_self_play.py
│   ├── run_full_training.py / run_ablation.py / evaluate_agent.py / benchmark_fps.py / plot_training_curves.py
│   └── test_s18_rules.py / test_rl_env.py / test_bc_pipeline.py / test_self_play.py / test_replay.py / test_tui_helpers.py
├── checkpoints/                                     # 完整四階段模型權重（皆 < 6 MB）
│   ├── bc_warmstart.zip                             # Stage 2 BC 預訓練權重
│   ├── dagger_best.zip                              # Stage 3 DAgger 最佳權重
│   ├── sp_best.zip                                  # Stage 4 v20 PFSP Self-Play 最佳權重（Gen 15）
│   └── pfsp_pool/                                   # 晉升 PFSP 歷史對手池快照（sp_iter_014 / 015）
├── data/                                            # 模仿學習資料集與 Set 18 規則設定檔
│   ├── bc_expert_dataset.npz                        # 專家示範資料集（5.79 MB）
│   ├── dagger_dataset.npz                           # DAgger 互動擴充資料集（10.75 MB）
│   ├── bc_smoke_sample.npz                          # 快速煙霧測試樣本
│   └── s18/sample_config.json                       # Set 18 遊戲資料與參數配置
├── logs/                                            # 完整數值紀錄與實跑終端機 Log
│   ├── bc_metrics.csv                               # BC 25 Epochs 損失／準確率／Critic RMSE
│   ├── dagger_metrics.csv                           # DAgger 4 輪迭代紀錄
│   ├── self_play_metrics.csv                        # v20 Stage-2 16 世代評測與戰力指標
│   ├── elo_ladder.json                              # PFSP 對手池與 Elo 紀錄
│   ├── self_play_v19_console.txt                    # v19 Reward Hacking 崩潰對照實跑紀錄
│   ├── self_play_v20_console.txt                    # v20 Stage-1 修復後實跑紀錄
│   ├── self_play_v20_stage2_console.txt             # v20 Stage-2 16 世代百萬步終局實跑紀錄
│   └── report_run_console.txt                       # 完整報告流程執行紀錄
├── replays/                                         # 8 場不同版本之 JSONL 完整戰局重播檔
│   └── sp_best_final.jsonl / sp_best_match.jsonl / sp_best_zh.jsonl / demo_match.jsonl / sp_best_v4~v9.jsonl
├── figures/ & figures_zh/                           # 初始英文版、前次訓練與最終繁中版全套訓練圖表（PNG + PDF）
└── tb_logs/                                         # 完整 TensorBoard 訓練事件紀錄檔
```

## 6. 生成式 AI 輔助開發聲明與專案簡報

- **完整專案簡報**：[`docs/TFT_S18_RL_Project_Presentation_Complete.pdf`](docs/TFT_S18_RL_Project_Presentation_Complete.pdf)
- **透明揭露**：本專案全程使用 **Google Gemini** 協助架構設計、Set 18 規則校驗、演算法撰寫與訓練日誌診斷，並由開發者於本機實跑驗證所有測試、百萬步訓練與雙大廳終局評測。

![Gemini 實機互動設計實錄](docs/images/gemini_ai_collab.png)
