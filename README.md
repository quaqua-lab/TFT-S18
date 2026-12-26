# TFT S18 Complete Simulator (65 Champs + BC Warm-Start + Self-Play RL + Textual TUI + Replay)

Complete Python 3.10+ project for a headless 8-player Teamfight Tactics Set 18 (Enchanted Wilds) simulator with **65 authentic champions**, **35 traits**, **36 completed items + 9 emblems**, **36 augments**, **35 wisps**, **0.25s/tick** hex-grid combat, **BC -> MaskablePPO Self-Play**, **Textual TUI**, and a deterministic **Replay Viewer**.

## Recommended Local Training Workflow (BC Warm-Start -> Self-Play)

```powershell
# 1. Collect ~45k-60k 50g-econ expert demonstrations (fast, ~20 seconds)
python scripts\collect_bc_data.py --episodes 300

# 2. Pre-train MaskablePPO policy with masked Behavioral Cloning
python scripts\train_bc.py --epochs 15

# 3. Fine-tune with 8-player Self-Play historical opponent pool
python scripts\train_self_play.py --init-model checkpoints\bc_warmstart.zip --iterations 10 --steps-per-iter 50000 --eval-seeds 30

# 4. Evaluate Avg Placement, Top-4 Rate (吃分率), and Win Rate (吃雞率)
python scripts\evaluate_agent.py --model model_s18_self_play_latest.zip --seeds 200
```

## Play & Replay

```powershell
python scripts\play_human.py --seed 42
python scripts\watch_replay.py replays\demo_match.jsonl
```
