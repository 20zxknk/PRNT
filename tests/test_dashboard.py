"""Tests for the training dashboard server and its JSON API."""

from __future__ import annotations

import http.client
import json
import os
import threading
import time
from pathlib import Path
from unittest import mock

import pytest
import torch

from prnt import dashboard, replay
from prnt.model import BalatroEntityNet, ModelConfig


def _start_test_server(runs_dir: Path) -> tuple[dashboard.DashboardServer, int]:
    server = dashboard.create_server(runs_dir, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def _raw_get(port: int, path: str) -> tuple[int, str, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, resp.getheader("Content-Type", ""), body
    finally:
        conn.close()


def _raw_post_json(port: int, path: str, payload: dict) -> tuple[int, str, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    body_bytes = json.dumps(payload).encode("utf-8")
    try:
        conn.request(
            "POST",
            path,
            body=body_bytes,
            headers={"Content-Type": "application/json", "Content-Length": str(len(body_bytes))},
        )
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, resp.getheader("Content-Type", ""), body
    finally:
        conn.close()


def _write_run(
    runs_dir: Path,
    name: str,
    *,
    config: dict | None = None,
    metrics_lines: list[str] | None = None,
    mtime: float | None = None,
) -> Path:
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    if config is not None:
        cfg_path = run_dir / "config.json"
        cfg_path.write_text(json.dumps(config), encoding="utf-8")
        if mtime is not None:
            os.utime(cfg_path, (mtime, mtime))
    if metrics_lines is not None:
        m_path = run_dir / "metrics.jsonl"
        m_path.write_text("\n".join(metrics_lines) + "\n", encoding="utf-8")
        if mtime is not None:
            os.utime(m_path, (mtime, mtime))
    return run_dir


def test_root_and_static_assets(tmp_path: Path) -> None:
    server, port = _start_test_server(tmp_path)
    try:
        status, ctype, body = _raw_get(port, "/")
        assert status == 200
        assert "text/html" in ctype
        html = body.decode("utf-8")
        assert "<!doctype html>" in html.lower()
        assert "PRNT" in html
        assert "/static/app.js" in html

        css_status, css_type, css_body = _raw_get(port, "/static/style.css")
        assert css_status == 200
        assert "text/css" in css_type
        assert "--series" in css_body.decode("utf-8")

        js_status, js_type, js_body = _raw_get(port, "/static/app.js")
        assert js_status == 200
        assert "javascript" in js_type
        assert "/api/runs" in js_body.decode("utf-8")

        trav_status, _, _ = _raw_get(port, "/static/../dashboard.py")
        assert trav_status == 400
    finally:
        server.shutdown()
        server.server_close()


def test_api_runs_discovery_sorting_and_summaries(tmp_path: Path) -> None:
    now = time.time()
    # Non-run directory (no config.json or metrics.jsonl) should be ignored.
    (tmp_path / "empty_notes").mkdir()
    (tmp_path / "empty_notes" / "readme.txt").write_text("ignore me", encoding="utf-8")

    # Older idle run
    _write_run(
        tmp_path,
        "older_idle",
        config={"total_steps": 1_000_000, "num_envs": 64},
        metrics_lines=[
            json.dumps(
                {
                    "update": 1.0,
                    "step": 16384.0,
                    "sps": 1500.0,
                    "train_win_rate": 0.05,
                    "train_mean_ante": 1.4,
                    "train_mean_rounds": 2.1,
                }
            )
        ],
        mtime=now - 3600,
    )

    # Completed run (step >= total_steps)
    _write_run(
        tmp_path,
        "completed_run",
        config={"total_steps": 32768, "num_envs": 128},
        metrics_lines=[
            json.dumps(
                {
                    "update": 1.0,
                    "step": 16384.0,
                    "sps": 2000.0,
                    "train_win_rate": 0.1,
                    "train_mean_ante": 2.0,
                    "train_mean_rounds": 4.0,
                    "eval_win_rate": 0.25,
                    "eval_mean_ante": 2.5,
                    "eval_mean_rounds": 5.0,
                }
            ),
            json.dumps(
                {
                    "update": 2.0,
                    "step": 32768.0,
                    "sps": 2200.0,
                    "train_win_rate": 0.15,
                    "train_mean_ante": 2.6,
                    "train_mean_rounds": 5.5,
                    "eval_win_rate": 0.20,
                    "eval_mean_ante": 2.4,
                    "eval_mean_rounds": 4.8,
                }
            ),
        ],
        mtime=now - 120,
    )

    # Newest live run
    _write_run(
        tmp_path,
        "active_live",
        config={"total_steps": 2_000_000, "num_envs": 128},
        metrics_lines=[
            json.dumps(
                {
                    "update": 1.0,
                    "step": 200_000.0,
                    "sps": 2500.0,
                    "train_win_rate": 0.02,
                    "train_mean_ante": 1.2,
                    "train_mean_rounds": 1.5,
                }
            )
        ],
        mtime=now - 5,
    )

    server, port = _start_test_server(tmp_path)
    try:
        status, ctype, body = _raw_get(port, "/api/runs")
        assert status == 200
        assert "application/json" in ctype
        runs = json.loads(body)

        names = [r["name"] for r in runs]
        assert names == ["active_live", "completed_run", "older_idle"]

        live_run, done_run, idle_run = runs
        assert live_run["status"] == "live"
        assert live_run["progress_pct"] == pytest.approx(10.0)
        assert live_run["latest_sps"] == pytest.approx(2500.0)
        assert live_run["eta_seconds"] is not None and live_run["eta_seconds"] > 0

        assert done_run["status"] == "done"
        assert done_run["progress_pct"] == pytest.approx(100.0)
        assert done_run["best_eval_win_rate"] == pytest.approx(0.25)
        assert done_run["latest_eval_win_rate"] == pytest.approx(0.20)
        assert done_run["latest_train_mean_ante"] == pytest.approx(2.6)
        assert done_run["latest_train_mean_rounds"] == pytest.approx(5.5)
        assert done_run["config"]["num_envs"] == 128

        assert idle_run["status"] == "idle"
        assert idle_run["eta_seconds"] is None
    finally:
        server.shutdown()
        server.server_close()


def test_api_run_detail_handles_truncated_trailing_jsonl(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        "phase2_2m_test",
        config={"total_steps": 2_000_000, "target_kl": 0.03},
        metrics_lines=[
            json.dumps({"update": 1.0, "step": 16384.0, "sps": 2100.0, "v_loss": 3.5}),
            json.dumps({"update": 2.0, "step": 32768.0, "sps": 2300.0, "v_loss": 2.9}),
            # Simulate an in-progress truncated write while trainer is appending
            '{"update": 3.0, "step": 49152.0, "sps": 24',
        ],
    )

    server, port = _start_test_server(tmp_path)
    try:
        status, _, body = _raw_get(port, "/api/runs/phase2_2m_test")
        assert status == 200
        payload = json.loads(body)

        assert payload["name"] == "phase2_2m_test"
        assert payload["config"]["total_steps"] == 2_000_000
        assert len(payload["metrics"]) == 2
        assert payload["metrics"][-1]["step"] == 32768.0
        assert payload["skipped_lines"] == 1
        assert payload["summary"]["num_updates"] == 2
        assert payload["summary"]["latest_step"] == 32768.0
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    "bad_path",
    [
        "/api/runs/..",
        "/api/runs/.",
        "/api/runs/../secret",
        "/api/runs/%2e%2e",
        "/api/runs/%2e%2e%2fsecret",
        "/api/runs/.hidden",
        "/api/runs/foo%2fbar",
        "/api/runs/foo%5cbar",
    ],
)
def test_api_run_rejects_path_traversal(tmp_path: Path, bad_path: str) -> None:
    _write_run(tmp_path, "legit_run", config={"total_steps": 1000})
    server, port = _start_test_server(tmp_path)
    try:
        status, _, body = _raw_get(port, bad_path)
        assert status == 400
        assert "error" in json.loads(body)
    finally:
        server.shutdown()
        server.server_close()


def test_api_run_not_found(tmp_path: Path) -> None:
    server, port = _start_test_server(tmp_path)
    try:
        status, _, body = _raw_get(port, "/api/runs/does_not_exist")
        assert status == 404
        assert "error" in json.loads(body)
    finally:
        server.shutdown()
        server.server_close()


def test_api_system_nvidia_smi_success_and_fallback(tmp_path: Path) -> None:
    server, port = _start_test_server(tmp_path)
    try:
        fake_proc = mock.Mock(
            returncode=0,
            stdout="NVIDIA GeForce RTX 4060 Laptop GPU, 42, 1850, 8188, 63\n",
        )
        with mock.patch("prnt.dashboard.subprocess.run", return_value=fake_proc):
            status, _, body = _raw_get(port, "/api/system")
            assert status == 200
            data = json.loads(body)
            assert data["gpu"]["name"] == "NVIDIA GeForce RTX 4060 Laptop GPU"
            assert data["gpu"]["utilization_pct"] == 42.0
            assert data["gpu"]["memory_used_mb"] == 1850.0
            assert data["gpu"]["memory_total_mb"] == 8188.0
            assert data["gpu"]["temperature_c"] == 63.0

        # Force cache expiry and simulate missing nvidia-smi
        server.state.system_monitor._cached_at = 0.0
        with mock.patch("prnt.dashboard.subprocess.run", side_effect=FileNotFoundError):
            status, _, body = _raw_get(port, "/api/system")
            assert status == 200
            data = json.loads(body)
            assert data["gpu"] is None
    finally:
        server.shutdown()
        server.server_close()


def _write_tiny_checkpoint(
    runs_dir: Path,
    run_name: str,
    filename: str = "latest.pt",
    *,
    global_step: int = 16384,
    update_idx: int = 1,
    best_win_rate: float = 0.125,
    mtime: float | None = None,
) -> Path:
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    mcfg = ModelConfig(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        use_bf16_trunk=False,
    )
    model = BalatroEntityNet(mcfg)
    ckpt_path = run_dir / filename
    torch.save(
        {
            "model": model.state_dict(),
            "ema": model.state_dict(),
            "global_step": global_step,
            "update_idx": update_idx,
            "best_win_rate": best_win_rate,
            "model_config": {
                "d_model": mcfg.d_model,
                "n_layers": mcfg.n_layers,
                "n_heads": mcfg.n_heads,
                "d_ff": mcfg.d_ff,
                "d_subset": mcfg.d_subset,
                "num_value_bins": mcfg.num_value_bins,
                "value_min": mcfg.value_min,
                "value_max": mcfg.value_max,
                "use_bf16_trunk": True,
            },
        },
        ckpt_path,
    )
    if mtime is not None:
        os.utime(ckpt_path, (mtime, mtime))
    return ckpt_path


def test_watch_static_and_options(tmp_path: Path) -> None:
    server, port = _start_test_server(tmp_path)
    try:
        status, _, body = _raw_get(port, "/")
        assert status == 200
        html = body.decode("utf-8")
        assert "Watch Game" in html
        assert "/static/watch.js" in html

        w_status, w_type, w_body = _raw_get(port, "/static/watch.js")
        assert w_status == 200
        assert "javascript" in w_type
        assert "/api/watch/start" in w_body.decode("utf-8")

        o_status, _, o_body = _raw_get(port, "/api/watch/options")
        assert o_status == 200
        opts = json.loads(o_body)
        assert len(opts["decks"]) == 15
        assert len(opts["stakes"]) == 8
        assert len(opts["dev_seeds"]) >= 10
    finally:
        server.shutdown()
        server.server_close()


def test_api_checkpoints_discovery_and_sorting(tmp_path: Path) -> None:
    now = time.time()
    _write_tiny_checkpoint(
        tmp_path, "run_old", "latest.pt", global_step=16384, best_win_rate=0.0, mtime=now - 200
    )
    _write_tiny_checkpoint(
        tmp_path, "run_new", "best.pt", global_step=65536, best_win_rate=0.25, mtime=now - 50
    )
    _write_tiny_checkpoint(
        tmp_path, "run_new", "latest.pt", global_step=81920, best_win_rate=0.25, mtime=now - 10
    )
    # Non-standard .pt file should be ignored by discovery
    (tmp_path / "run_new" / "other.pt").write_bytes(b"not a ckpt")

    server, port = _start_test_server(tmp_path)
    try:
        status, _, body = _raw_get(port, "/api/checkpoints")
        assert status == 200
        ckpts = json.loads(body)
        assert [c["id"] for c in ckpts] == [
            "run_new/latest.pt",
            "run_new/best.pt",
            "run_old/latest.pt",
        ]
        assert ckpts[0]["run"] == "run_new"
        assert ckpts[0]["file"] == "latest.pt"
        assert ckpts[0]["step"] == 81920
        assert ckpts[1]["best_win_rate"] == pytest.approx(0.25)
        assert ckpts[0]["mtime"] >= ckpts[1]["mtime"] >= ckpts[2]["mtime"]
    finally:
        server.shutdown()
        server.server_close()


def test_api_watch_random_baseline_and_eviction(tmp_path: Path) -> None:
    server, port = _start_test_server(tmp_path)
    try:
        # Start with random baseline on a fixed seed
        status, _, body = _raw_post_json(
            port,
            "/api/watch/start",
            {"checkpoint": None, "seed": "DEV12345", "back": "b_red", "stake": 1, "greedy": True},
        )
        assert status == 200
        started = json.loads(body)
        sid = started["session_id"]
        assert started["checkpoint"] is None
        assert started["state"]["seed"] == "DEV12345"
        assert started["state"]["phase"] == "blind_select"
        assert len(started["state"]["blind_select"]) == 3
        assert len(started["top_actions"]) >= 1
        assert started["values"]["v_tac"] is None

        # Step forward 1 step and then 3 steps
        s1_status, _, s1_body = _raw_post_json(
            port, "/api/watch/step", {"session_id": sid, "steps": 1}
        )
        assert s1_status == 200
        s1 = json.loads(s1_body)
        assert s1["steps_taken"] == 1
        assert s1["last_action"] is not None
        assert s1["state"]["step_count"] == 1

        s2_status, _, s2_body = _raw_post_json(
            port, "/api/watch/step", {"session_id": sid, "steps": 3}
        )
        assert s2_status == 200
        s2 = json.loads(s2_body)
        assert s2["steps_taken"] >= 1
        assert len(s2["history"]) == s2["steps_taken"]

        # Create 4 more sessions so the original session (max 4 kept) is evicted
        for _ in range(4):
            st_code, _, _ = _raw_post_json(port, "/api/watch/start", {"checkpoint": None})
            assert st_code == 200

        evicted_status, _, _ = _raw_post_json(
            port, "/api/watch/step", {"session_id": sid, "steps": 1}
        )
        assert evicted_status == 404

        # Reject path traversal and bad parameters
        bad_ckpt_status, _, _ = _raw_post_json(
            port, "/api/watch/start", {"checkpoint": "../evil.pt"}
        )
        assert bad_ckpt_status == 400

        missing_ckpt_status, _, _ = _raw_post_json(
            port, "/api/watch/start", {"checkpoint": "missing_run/latest.pt"}
        )
        assert missing_ckpt_status == 404

        bad_steps_status, _, _ = _raw_post_json(
            port, "/api/watch/step", {"session_id": "abc", "steps": 99}
        )
        assert bad_steps_status == 400
    finally:
        server.shutdown()
        server.server_close()


def test_api_watch_with_checkpoint_cpu_inference(tmp_path: Path) -> None:
    _write_tiny_checkpoint(tmp_path, "tiny_run", "latest.pt", global_step=32768)
    server, port = _start_test_server(tmp_path)
    try:
        status, _, body = _raw_post_json(
            port,
            "/api/watch/start",
            {
                "checkpoint": "tiny_run/latest.pt",
                "seed": "TEST9999",
                "back": "b_blue",
                "stake": 2,
                "greedy": True,
            },
        )
        assert status == 200
        started = json.loads(body)
        assert started["checkpoint"] == "tiny_run/latest.pt"
        assert started["state"]["back"] == "b_blue"
        assert started["state"]["stake"] == 2
        assert isinstance(started["values"]["v_tac"], float)
        assert isinstance(started["values"]["v_mac"], float)
        assert len(started["top_actions"]) >= 1
        assert started["top_actions"][0]["prob"] > 0.0

        step_status, _, step_body = _raw_post_json(
            port, "/api/watch/step", {"session_id": started["session_id"], "steps": 4}
        )
        assert step_status == 200
        stepped = json.loads(step_body)
        assert stepped["steps_taken"] >= 1
        assert stepped["last_action"] is not None
        assert isinstance(stepped["last_action"]["label"], str)
        assert len(stepped["last_action"]["label"]) > 0
    finally:
        server.shutdown()
        server.server_close()


def test_describe_action_labels() -> None:
    import numpy as np

    snap = {
        "game": {"blind_on_deck": "Small"},
        "current_round": {"reroll_cost": 5, "free_rerolls": 0},
        "round_resets": {
            "blind_choices": {"Small": "bl_small", "Big": "bl_big", "Boss": "bl_hook"},
            "blind_tags": {"Small": "tag_coupon", "Big": "tag_rare"},
        },
        "sim": {"pending_cashout": 7},
        "areas": {
            "hand": [
                {
                    "facing": "front",
                    "center": "c_base",
                    "base": {"value": "King", "suit": "Spades"},
                },
                {
                    "facing": "front",
                    "center": "c_base",
                    "base": {"value": "Queen", "suit": "Spades"},
                },
                {
                    "facing": "back",
                    "center": "c_base",
                    "base": {"value": "Ace", "suit": "Hearts"},
                },
            ],
            "jokers": [
                {"facing": "front", "center": "j_blueprint", "costs": {"cost": 10, "sell_cost": 5}},
                {"facing": "front", "center": "j_joker", "costs": {"cost": 2, "sell_cost": 1}},
            ],
            "consumables": [
                {"facing": "front", "center": "c_mercury", "costs": {"cost": 3, "sell_cost": 1}},
            ],
            "shop_jokers": [
                {"facing": "front", "center": "j_blueprint", "costs": {"cost": 10, "sell_cost": 5}},
            ],
            "shop_vouchers": [
                {"facing": "front", "center": "v_wasteful", "costs": {"cost": 10, "sell_cost": 5}},
            ],
            "shop_booster": [
                {
                    "facing": "front",
                    "center": "p_buffoon_normal_1",
                    "costs": {"cost": 4, "sell_cost": 2},
                },
            ],
            "pack_cards": [
                {"facing": "front", "center": "j_hiker", "costs": {"cost": 5, "sell_cost": 2}},
            ],
        },
    }

    previews = np.zeros((replay.NUM_SUBSETS, 16), dtype=np.float32)
    # Subset 0 is single card [0] (K♠); give it High Card (idx 11) and preview score ~1420
    previews[0, 0] = float(np.log1p(1420.0) / 15.0)
    previews[0, 10] = float((11 + 1) / 12.0)

    play_d = replay.describe_action(replay.ACT_PLAY_START + 0, snap, previews)
    assert play_d["kind"] == "play"
    assert "High Card" in play_d["label"]
    assert "K♠" in play_d["label"]
    assert "1,420" in play_d["label"]
    assert play_d["hand_indices"] == [0]

    disc_d = replay.describe_action(replay.ACT_DISCARD_START + 0, snap, previews)
    assert disc_d["kind"] == "discard"
    assert "Discard (K♠)" == disc_d["label"]

    assert "Small Blind" in replay.describe_action(replay.ACT_SELECT_BLIND, snap)["label"]
    assert "Coupon Tag" in replay.describe_action(replay.ACT_SKIP_BLIND, snap)["label"]
    assert "Reroll Boss" in replay.describe_action(replay.ACT_REROLL_BOSS, snap)["label"]
    assert "+$7" in replay.describe_action(replay.ACT_CASH_OUT, snap)["label"]
    assert "Reroll Shop ($5)" == replay.describe_action(replay.ACT_REROLL_SHOP, snap)["label"]
    assert "Next Round" == replay.describe_action(replay.ACT_NEXT_ROUND, snap)["label"]
    assert "Skip Pack" == replay.describe_action(replay.ACT_SKIP_PACK, snap)["label"]
    assert "Rank" in replay.describe_action(replay.ACT_SORT_HAND_RANK, snap)["label"]
    assert "Suit" in replay.describe_action(replay.ACT_SORT_HAND_SUIT, snap)["label"]

    assert "Buy Blueprint ($10)" == replay.describe_action(replay.ACT_BUY_SHOP_START, snap)["label"]
    assert (
        "Buy & Use Blueprint ($10)"
        == replay.describe_action(replay.ACT_BUY_AND_USE_START, snap)["label"]
    )
    assert "Redeem" in replay.describe_action(replay.ACT_REDEEM_VOUCHER_START, snap)["label"]
    assert "Open" in replay.describe_action(replay.ACT_OPEN_BOOSTER_START, snap)["label"]
    assert "Pick Hiker" == replay.describe_action(replay.ACT_PICK_PACK_START, snap)["label"]
    assert (
        "Sell Blueprint (+$5)" == replay.describe_action(replay.ACT_SELL_JOKER_START, snap)["label"]
    )
    assert (
        "Sell Mercury (+$1)"
        == replay.describe_action(replay.ACT_SELL_CONSUMABLE_START, snap)["label"]
    )
    assert "Use Mercury" == replay.describe_action(replay.ACT_USE_CONSUMABLE_START, snap)["label"]

    swap_j = replay.describe_action(replay.ACT_SWAP_JOKER_RIGHT_START, snap)
    assert "Swap Joker 1 ↔ 2" in swap_j["label"]
    assert swap_j["joker_indices"] == [0, 1]

    swap_h = replay.describe_action(replay.ACT_SWAP_HAND_RIGHT_START, snap)
    assert "Swap Hand 1 ↔ 2" in swap_h["label"]
    assert swap_h["hand_indices"] == [0, 1]

    tgt_c = replay.describe_action(replay.ACT_TARGET_CARD_START + 2, snap)
    assert "??" in tgt_c["label"]
    assert "Confirm" in replay.describe_action(replay.ACT_CONFIRM_TARGET, snap)["label"]
    assert "Cancel" in replay.describe_action(replay.ACT_CANCEL_TARGET, snap)["label"]
