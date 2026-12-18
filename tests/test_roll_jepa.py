"""Offline import, contract validation, inference and async-scheduler tests for Roll-JEPA.
Roll-JEPA 的离线导入、物理契约校验、纯 PyTorch 推理与异步队列调度单元测试（不连接硬件）。
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from quicdeploy.common.geometry import decode, validate_pose
from quicdeploy.common.io import PROJECT_ROOT, sha256
from quicdeploy.config.model import load_model_card
from quicdeploy.config.resolve import PIPER_CONTROL_URDF_SHA256, resolve
from quicdeploy.planning.scheduler import QueueScheduler
from tools import import_quicforge as workflow

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _canonical_hash(data) -> str:
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _valid_anchor_eef20() -> np.ndarray:
    """Identity wrist rotations + realistic Piper positions/grippers."""
    rot_id = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    return np.concatenate([
        np.array([0.20, 0.25, 0.20]), rot_id, np.array([70.0]),
        np.array([0.20, -0.25, 0.20]), rot_id, np.array([100.0]),
    ])


def _make_roll_jepa_flat_dir(
    root: Path,
    *,
    name: str = "gyh_piper_eef20_v2_test",
    action_mode: str = "delta_from_state",
    image_size: list[int] | None = None,
    action_dim: int = 20,
    query_num: int = 4,
    use_2d_pos_embed: bool = True,
    proprio_proj: bool = True,
    embed_dim: int = 256,
    urdf_sha256: str = PIPER_CONTROL_URDF_SHA256,
    real_torch_weights: bool = False,
) -> Path:
    if image_size is None:
        image_size = [320, 240]
    src = root / name
    src.mkdir(parents=True, exist_ok=True)
    horizon = 24
    stats_key = "quicrobot"

    training_cfg = {
        "common": {"action_dim": action_dim, "state_dim": action_dim, "action_chunk_size": horizon},
        "dataset": {
            "task_suites": ["quicrobot_gyh"],
            "dataset_dirs": {"quicrobot_gyh": "/data/dummy"},
            "norm_stats_path": "/data/dummy/stats.json",
            "stats_key": stats_key,
            "data_mode": "train",
            "camera_names": ["top", "left_wrist", "right_wrist"],
            "image_size": image_size,
        },
        "model": {
            "use_proprio": True,
            "action_mode": action_mode,
            "proprio_proj": proprio_proj,
            "vision_encoder": {"type": "resnet18", "pretrained": True, "weights_path": "/data/resnet18.pth", "unfreeze_epoch": 25},
            "adapter": {"query_num": query_num, "depth": 2, "num_heads": 8, "use_2d_pos_embed": use_2d_pos_embed},
            "embed_dim": embed_dim,
            "vision_dropout": 0.0,
            "action_dropout": 0.0,
            "future_feature_dropout": 0.0,
            "action_mlp": {"hidden_dims": [128, 128]},
            "future_feature_bptt": {"steps": 4, "action_chunk_size": 6},
            "future_feature_mlp": {"hidden_dims": [128, 128]},
        },
        "inference": {"action_execution_horizon": 14, "binarize_gripper": False},
    }

    mcfg_clean = json.loads(json.dumps(training_cfg["model"]))
    mcfg_clean["vision_encoder"]["pretrained"] = False
    mcfg_clean["vision_encoder"]["weights_path"] = None

    model_config = {
        "type": "RollJEPA_CNNBPTTPolicy",
        "architecture": "Roll-JEPA",
        "common": training_cfg["common"],
        "model": mcfg_clean,
        "camera_names": ["top", "left_wrist", "right_wrist"],
        "image_size": image_size,
        "task_names": ["task1_bimanual_piper"],
        "action_space_mode": "eef20" if action_dim == 20 else "joint14",
        "action_mode": action_mode,
    }

    inference_config = {
        "device": "cuda",
        "precision": "fp32",
        "predictor": {
            "type": "RollJEPAActionPredictor",
            "action_chunk_size": horizon,
            "action_execution_horizon": 14,
            "binarize_gripper": False,
            "default_task_id": 0,
            "task_names": ["task1_bimanual_piper"],
        },
    }

    anchor = _valid_anchor_eef20()[:action_dim]
    act_lo = (anchor - 0.1).tolist() if action_mode == "absolute" else ([-0.1] * action_dim)
    act_hi = (anchor + 0.1).tolist() if action_mode == "absolute" else ([0.1] * action_dim)
    prop_lo = (anchor - 0.2).tolist()
    prop_hi = (anchor + 0.2).tolist()
    if action_dim == 20:
        prop_lo[9], prop_hi[9] = 0.0, 70.0
        prop_lo[19], prop_hi[19] = 0.0, 100.0
        if action_mode == "delta_from_state":
            act_lo[9], act_hi[9] = -70.0, 70.0
            act_lo[19], act_hi[19] = -100.0, 100.0

    stats_inner = {
        "meta": {"mode": "eef20" if action_dim == 20 else "joint14", "fps": 30},
        "action": {"min": (anchor - 0.1).tolist(), "max": (anchor + 0.1).tolist(), "mean": [0.0] * action_dim, "std": [1.0] * action_dim, "dim": action_dim},
        "delta_action": {"min": act_lo, "max": act_hi, "mean": [0.0] * action_dim, "std": [1.0] * action_dim, "dim": action_dim},
        "proprio": {"min": prop_lo, "max": prop_hi, "mean": [0.0] * action_dim, "std": [1.0] * action_dim, "dim": action_dim},
    }
    normalization = {
        stats_key: stats_inner,
        "stats_key": stats_key,
        "normalization_mode": "minmax_neg1_pos1",
        "action_mode": action_mode,
        "horizon": horizon,
        "camera_order": ["top", "left_wrist", "right_wrist"],
        "image_size": image_size,
    }

    single_meta = {
        "schema_version": 2,
        "source_robot_type": "bi_piper_native",
        "robot_profile": "piper",
        "fps": 30,
        "kinematics": {
            "urdf_sha256": urdf_sha256,
            "input_joint_angle_unit": "degrees",
            "left": {"base_link": "world", "end_link": "left_Link6"},
            "right": {"base_link": "world", "end_link": "right_Link6"},
        },
        "pose_labels": {
            "position_unit": "meters",
            "rotation_representation": "rotation_6d_first_two_columns",
            "transform_direction": "base_link_to_end_link",
            "gripper_unit": "millimeters",
            "tcp_offset_applied": False,
        },
        "camera_map": {
            "observation.images.head": "top",
            "observation.images.left_wrist": "left_wrist",
            "observation.images.right_wrist": "right_wrist",
        },
    }
    conversion_meta = {
        **single_meta,
        "quicforge_primary_source": 0,
        "quicforge_sources": [
            {"label_file": "/data/ds1/label.pkl", "metadata_available": True, "metadata": single_meta},
            {"label_file": "/data/ds2/label.pkl", "metadata_available": True, "metadata": single_meta},
        ],
    }

    manifest = {
        "format_version": 1,
        "framework": "Roll-JEPA",
        "name": "export_best_val_ep100",
        "epoch": 100,
        "global_step": 14700,
        "config_hash": _canonical_hash(training_cfg),
        "model": model_config,
        "model_capabilities": {"inference_kwargs": {}},
        "inference": inference_config,
    }

    for fname, obj in (
        ("model_config.json", model_config),
        ("inference_config.json", inference_config),
        ("normalization.json", normalization),
        ("config.resolved.json", training_cfg),
        ("checkpoint_manifest.json", manifest),
        ("conversion_meta.json", conversion_meta),
    ):
        (src / fname).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

    if real_torch_weights:
        import torch
        from quicdeploy.policy.backends.roll_jepa import build_roll_jepa_model

        torch.manual_seed(0)
        model = build_roll_jepa_model(model_config)
        # Zero final action output weights so predictions stay right near valid identity rotations!
        with torch.no_grad():
            model.action_output.weight.zero_()
            model.action_output.bias.zero_()
            model.action_min.copy_(torch.tensor(act_lo, dtype=torch.float32))
            model.action_max.copy_(torch.tensor(act_hi, dtype=torch.float32))
            model.proprio_min.copy_(torch.tensor(prop_lo, dtype=torch.float32))
            model.proprio_max.copy_(torch.tensor(prop_hi, dtype=torch.float32))
        torch.save(model.state_dict(), src / "model.pt")
        torch.save({"action_mode": action_mode, "image_size": image_size}, src / "preproc.pt")
    else:
        (src / "model.pt").write_bytes(b"synthetic-roll-jepa-weights")
        (src / "preproc.pt").write_bytes(b"synthetic-roll-jepa-preproc")
    return src


def _setup_isolated_project(tmp_path: Path):
    proj = tmp_path / "project"
    (proj / "configs/models").mkdir(parents=True)
    (proj / "scripts").mkdir()
    shutil.copyfile(PROJECT_ROOT / "configs/defaults.yaml", proj / "configs/defaults.yaml")
    (proj / "configs/hardware").symlink_to(PROJECT_ROOT / "configs/hardware", target_is_directory=True)
    (proj / "quicdeploy").symlink_to(PROJECT_ROOT / "quicdeploy", target_is_directory=True)
    (proj / "third_party").symlink_to(PROJECT_ROOT / "third_party", target_is_directory=True)
    return proj


def _with_isolated_project(tmp_path: Path):
    proj = _setup_isolated_project(tmp_path)
    old_w, old_i = workflow.PROJECT, workflow.importer.PROJECT
    workflow.PROJECT = proj
    workflow.importer.PROJECT = proj
    return proj, (old_w, old_i)


def _restore_project(saved):
    workflow.PROJECT, workflow.importer.PROJECT = saved


def test_roll_jepa_v2_import_and_resolve_real_hardware(tmp_path=None):
    ctx = tempfile.TemporaryDirectory() if tmp_path is None else None
    root = Path(ctx.name) if ctx else tmp_path
    proj, saved = _with_isolated_project(root)
    try:
        source = _make_roll_jepa_flat_dir(root, name="gyh_v2_eef20_run")
        preview = workflow.run_import(source, precision="fp32", dry_run=True)
        assert preview["status"] == "dry_run"
        assert preview["model_type"] == "RollJEPA_CNNBPTTPolicy"
        assert preview["execution"] == {
            "mode": "async", "prefix_steps": 0, "n_action_steps": 14, "prefetch_remaining_steps": 4
        }

        result = workflow.run_import(source, precision="fp32")
        assert result["status"] == "passed"
        paths = workflow.targets(source.name)
        assert paths["launcher"].is_file() and paths["config"].is_file() and paths["card"].is_file()

        resolved = resolve(paths["config"])
        assert resolved["model"]["artifact_format"] == "roll_jepa_eef20_v1"
        assert resolved["model"]["adapter"] == "quicdeploy.policy.roll_jepa:RollJEPAAdapter"
        assert resolved["model"]["horizon"] == 24
        assert resolved["model"]["fixed_prefix_steps"] == 0
        assert resolved["model"]["uses_state"] is True
        assert resolved["execution"]["mode"] == "async"
        assert resolved["execution"]["prefix_steps"] == 0
        assert resolved["execution"]["n_action_steps"] == 14
        assert resolved["execution"]["prefetch_remaining_steps"] == 4
        assert sha256(resolved["kinematics"]["urdf"]) == PIPER_CONTROL_URDF_SHA256

        # Tampering with normalization.json must fail card integrity check
        norm_path = paths["bundle"] / "normalization.json"
        norm_path.write_text(norm_path.read_text() + " ", encoding="utf-8")
        try:
            load_model_card(paths["card"])
            raise AssertionError("Expected tampered normalization.json to fail")
        except ValueError as exc:
            assert "changed after registration" in str(exc)
    finally:
        _restore_project(saved)
        if ctx:
            ctx.cleanup()


def test_roll_jepa_v1_absolute_and_rejects_joint14(tmp_path=None):
    ctx = tempfile.TemporaryDirectory() if tmp_path is None else None
    root = Path(ctx.name) if ctx else tmp_path
    proj, saved = _with_isolated_project(root)
    try:
        # V1 absolute 224x224 single-query compatibility
        src_v1 = _make_roll_jepa_flat_dir(
            root, name="gyh_v1_eef20_run", action_mode="absolute", image_size=[224, 224],
            query_num=1, use_2d_pos_embed=False, proprio_proj=False, embed_dim=384,
        )
        res = workflow.run_import(src_v1, precision="fp16")
        assert res["status"] == "passed"
        resolved = resolve(workflow.targets(src_v1.name)["config"])
        assert resolved["model"]["adapter"] == "quicdeploy.policy.roll_jepa:RollJEPAFP16Adapter"
        assert resolved["model"]["preprocessing"]["resize"] == [224, 224]

        # Joint14 must fail loudly rather than silently misconfiguring EEF20 robot pipeline
        src_j14 = _make_roll_jepa_flat_dir(root, name="gyh_v2_joint14_run", action_dim=14)
        try:
            workflow.run_import(src_j14, precision="fp32")
            raise AssertionError("Expected Joint14 import to fail EEF20 validation")
        except ValueError as exc:
            assert "action_dim" in str(exc) or "EEF20" in str(exc)

        # Wrong URDF SHA256 must fail resolve()
        src_bad_urdf = _make_roll_jepa_flat_dir(root, name="gyh_bad_urdf_run", urdf_sha256="0" * 64)
        try:
            workflow.run_import(src_bad_urdf, precision="fp32")
            raise AssertionError("Expected mismatched URDF to fail resolve")
        except ValueError as exc:
            assert "URDF" in str(exc)
    finally:
        _restore_project(saved)
        if ctx:
            ctx.cleanup()


def test_roll_jepa_adapter_inference_and_async_scheduler(tmp_path=None):
    if not HAS_TORCH:
        print("SKIP torch inference test (torch not installed in this Python env)")
        return
    import torch
    from quicdeploy.policy.base import load_adapter

    ctx = tempfile.TemporaryDirectory() if tmp_path is None else None
    root = Path(ctx.name) if ctx else tmp_path
    proj, saved = _with_isolated_project(root)
    try:
        source = _make_roll_jepa_flat_dir(root, name="gyh_v2_torch_infer", real_torch_weights=True)
        res = workflow.run_import(source, precision="fp32")
        assert res["status"] == "passed"
        cfg = resolve(workflow.targets(source.name)["config"])
        model_cfg = dict(cfg["model"], device="cpu", runtime_versions={"torch": torch.__version__, "numpy": np.__version__})

        adapter = load_adapter(model_cfg)
        adapter.warmup()

        anchor = _valid_anchor_eef20()
        images = {
            "left_wrist": np.full((480, 640, 3), 100, dtype=np.uint8),
            "head": np.full((480, 640, 3), 120, dtype=np.uint8),
            "right_wrist": np.full((480, 640, 3), 140, dtype=np.uint8),
        }
        obs0 = {"images": images, "eef_state": anchor.copy(), "timestamp": 10.0}
        raw0 = adapter.infer(obs0, {"seed": 0, "episode": 0, "anchor_index": 0, "prefix_absolute": None})
        assert raw0.shape == (24, 20)
        abs0 = decode(raw0, anchor, "eef20_relative")
        validate_pose(abs0)

        # Must explicitly reject RTC prefix_absolute
        try:
            adapter.infer(obs0, {"seed": 0, "episode": 0, "anchor_index": 1, "prefix_absolute": abs0[:4]})
            raise AssertionError("Expected RTC prefix_absolute to raise ValueError")
        except ValueError as exc:
            assert "RTC" in str(exc)

        # Gripper continuity when measured gripper is blocked by object
        obs1 = {"images": images, "eef_state": anchor.copy(), "timestamp": 10.3}
        obs1["eef_state"][9] = 38.0  # object resistance
        raw1 = adapter.infer(obs1, {"seed": 0, "episode": 0, "anchor_index": 1, "prefix_absolute": None})
        abs1 = decode(raw1, obs1["eef_state"], "eef20_relative")
        # Since last_cmd_claw_traj stayed near ~70mm and zero-weight model outputs delta=0,
        # abs1[0, 9] must stay near abs0[0, 9] rather than jumping to blocked 38mm!
        assert abs(abs1[0, 9] - abs0[0, 9]) < 1e-3

        # Mid-chunk gripper close interpolation: simulate a chunk that was open (70mm) at step 0
        # and closed (0mm) by step 10; next infer 10 steps (~0.333s) later must feed ~0mm, not stale 70mm.
        closing_traj = np.tile(np.array([[70.0, 100.0]], dtype=np.float32), (24, 1))
        closing_traj[6:, 0] = 0.0
        adapter._last_cmd_claw_traj = closing_traj
        adapter._last_timestamp = 10.3
        obs1b = {"images": images, "eef_state": anchor.copy(), "timestamp": 10.3 + 10.0 / 30.0}
        obs1b["eef_state"][9] = 38.0  # measured opening blocked by grasped object
        raw1b = adapter.infer(obs1b, {"seed": 0, "episode": 0, "anchor_index": 2, "prefix_absolute": None})
        abs1b = decode(raw1b, obs1b["eef_state"], "eef20_relative")
        assert abs(abs1b[0, 9] - 0.0) < 1e-3

        # After > 2s pause/rehome, gripper memory resets to live measured feedback
        obs2 = {"images": images, "eef_state": anchor.copy(), "timestamp": 15.0}
        obs2["eef_state"][9] = 25.0
        raw2 = adapter.infer(obs2, {"seed": 0, "episode": 0, "anchor_index": 3, "prefix_absolute": None})
        abs2 = decode(raw2, obs2["eef_state"], "eef20_relative")
        assert abs(abs2[0, 9] - 25.0) < 1e-3

        # End-to-end QueueScheduler async handoff & blending test
        sched = QueueScheduler(cfg["model"], cfg["execution"], cfg["postprocess"])
        req0 = sched.prepare(0, 10.0, anchor, requested_at=10.0)
        assert req0.prefix_u is None
        pred0 = sched.accept(raw0, req0, received_at=10.005, held_verified=True)
        assert pred0.selected_steps == 14
        t_due = pred0.next_request_time
        assert sched.should_request(t_due)
        req1 = sched.prepare(1, t_due, anchor, requested_at=t_due)
        assert req1.prefix_u is None
        pred1 = sched.accept(raw0, req1, received_at=t_due + 0.005)
        assert pred1.gap_s == 0.0
        assert pred1.fused_steps > 0
        tgt = sched.target(pred1.e.times[0] + 0.02)
        assert tgt is not None and tgt.shape == (20,)
    finally:
        _restore_project(saved)
        if ctx:
            ctx.cleanup()


def _make_roll_jepa_flow_flat_dir(
    root: Path,
    *,
    name: str = "gyh_piper_eef20_flow_rtc_test",
    image_size: list[int] | None = None,
    stats_image_size: list[int] | None = None,
    horizon: int = 48,
    max_delay: int = 10,
    embed_dim: int = 64,
    urdf_sha256: str = PIPER_CONTROL_URDF_SHA256,
    real_torch_weights: bool = False,
) -> Path:
    if image_size is None:
        image_size = [320, 240]
    src = root / name
    src.mkdir(parents=True, exist_ok=True)

    training_cfg = {
        "common": {"action_dim": 20, "state_dim": 20, "action_chunk_size": horizon},
        "dataset": {
            "task_suites": ["quicrobot_gyh"],
            "dataset_dirs": {"quicrobot_gyh": "/data/dummy"},
            "norm_stats_path": "/data/dummy/stats_rel48.json",
            "data_mode": "train",
            "first_target_offset": 1,
            "camera_names": ["top", "left_wrist", "right_wrist"],
            "image_size": image_size,
        },
        "model": {
            "use_proprio": False,
            "use_jepa": True,
            "embed_dim": embed_dim,
            "vision_encoder": {"type": "resnet18", "pretrained": True, "weights_path": "/data/resnet18.pth", "unfreeze_epoch": 10},
            "flow_decoder": {"time_dim": 32, "n_att_layer": 2, "num_heads": 8, "ffn_dropout": 0.0, "max_delay": max_delay},
            "future_feature_bptt": {"steps": 4, "action_chunk_size": horizon // 4},
            "future_feature_mlp": {"hidden_dims": [128, 128]},
        },
        "inference": {"num_steps": 10, "action_execution_horizon": 30},
    }

    mcfg_clean = json.loads(json.dumps(training_cfg["model"]))
    mcfg_clean["vision_encoder"]["pretrained"] = False
    mcfg_clean["vision_encoder"]["weights_path"] = None
    mcfg_clean["use_jepa"] = False

    model_config = {
        "type": "RollJEPA_FlowRTCPolicy",
        "architecture": "Roll-JEPA-Flow-RTC",
        "common": training_cfg["common"],
        "model": mcfg_clean,
        "camera_names": ["top", "left_wrist", "right_wrist"],
        "image_size": image_size,
        "task_names": ["task1_bimanual_piper"],
        "action_space_mode": "eef20",
        "protocol": "eef20_relative",
        "use_proprio": False,
        "max_delay": max_delay,
        "first_target_offset_steps": 1,
        "weights_variant": "ema",
    }
    inference_config = {
        "device": "cuda",
        "precision": "fp32",
        "predictor": {
            "type": "RollJEPAFlowRTCPredictor",
            "action_chunk_size": horizon,
            "action_execution_horizon": 30,
            "max_delay": max_delay,
            "num_steps": 10,
            "default_task_id": 0,
            "task_names": ["task1_bimanual_piper"],
        },
    }
    mu = np.zeros(20, dtype=np.float64)
    mu[[3, 7, 13, 17]] = 1.0  # identity relative rotation columns
    mu[9] = 30.0
    mu[19] = 100.0
    std = np.full(20, 0.05, dtype=np.float64)
    std[[9, 19]] = [30.0, 1.0]
    norm = {
        "schema_version": 1,
        "normalization_mode": "zscore_eef20_relative",
        "protocol": "eef20_relative",
        "horizon": horizon,
        "first_target_offset_steps": 1,
        "camera_order": ["top", "left_wrist", "right_wrist"],
        "image_size": image_size if stats_image_size is None else stats_image_size,
        "mu": mu.tolist(),
        "mean": mu.tolist(),
        "std": std.tolist(),
    }
    conv_entry = {
        "schema_version": 1,
        "source_robot_type": "piper_bimanual",
        "robot_profile": "piper_x",
        "fps": 30,
        "kinematics": {
            "urdf_sha256": urdf_sha256,
            "left": {"base_link": "world", "end_link": "left_Link6"},
            "right": {"base_link": "world", "end_link": "right_Link6"},
        },
        "pose_labels": {
            "position_unit": "meters",
            "gripper_unit": "millimeters",
            "rotation_representation": "rotation_6d_first_two_columns",
            "tcp_offset_applied": False,
        },
        "camera_map": {
            "observation.images.head": "top",
            "observation.images.left_wrist": "left_wrist",
            "observation.images.right_wrist": "right_wrist",
        },
    }
    conversion_meta = {**conv_entry, "quicforge_primary_source": 0,
                       "quicforge_sources": [{"metadata_available": True, "metadata": conv_entry}]}
    manifest = {
        "format_version": 1,
        "name": "epoch_050_step_00011000",
        "epoch": 50,
        "global_step": 11000,
        "config_hash": _canonical_hash(training_cfg),
        "model": model_config,
        "inference": inference_config,
        "model_capabilities": {"inference_kwargs": {}},
    }
    (src / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    (src / "inference_config.json").write_text(json.dumps(inference_config, indent=2), encoding="utf-8")
    (src / "normalization.json").write_text(json.dumps(norm, indent=2), encoding="utf-8")
    (src / "config.resolved.json").write_text(json.dumps(training_cfg, indent=2), encoding="utf-8")
    (src / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (src / "conversion_meta.json").write_text(json.dumps(conversion_meta, indent=2), encoding="utf-8")

    if real_torch_weights:
        import torch
        from quicdeploy.policy.backends.roll_jepa import build_roll_jepa_flow_model

        model = build_roll_jepa_flow_model(model_config)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.action_mu.copy_(torch.tensor(mu, dtype=torch.float32))
            model.action_std.copy_(torch.tensor(std, dtype=torch.float32))
        torch.save(model.state_dict(), src / "model.pt")
        torch.save({"format": "roll_jepa_flow_rtc_eef20_v1"}, src / "preproc.pt")
    else:
        (src / "model.pt").write_bytes(b"synthetic-roll-jepa-flow-weights")
        (src / "preproc.pt").write_bytes(b"synthetic-roll-jepa-flow-preproc")
    return src


def test_roll_jepa_flow_rtc_import_resolve_and_inference(tmp_path=None):
    _check_flow_rtc(tmp_path, image_size=[320, 240], stats_image_size=[320, 240])


def test_roll_jepa_flow_rtc_high_resolution(tmp_path=None):
    _check_flow_rtc(tmp_path, image_size=[480, 360], stats_image_size=[320, 240])


def test_roll_jepa_flow_rtc_rejects_invalid_metadata(tmp_path):
    from quicdeploy.config.roll_jepa import validate_roll_jepa_flow

    source = _make_roll_jepa_flow_flat_dir(tmp_path, image_size=[480, 360], stats_image_size=[320, 240])
    manifest = json.loads((source / "checkpoint_manifest.json").read_text())
    training = json.loads((source / "config.resolved.json").read_text())
    conversion = json.loads((source / "conversion_meta.json").read_text())
    stats = json.loads((source / "normalization.json").read_text())

    def validate(**overrides):
        validate_roll_jepa_flow(manifest["model"], manifest["inference"], {**stats, **overrides},
                                training, manifest, conversion)

    for size in (None, [320], [True, 240], [320, 0]):
        with np.testing.assert_raises_regex(ValueError, "stats image_size"):
            validate(image_size=size)
    with np.testing.assert_raises_regex(ValueError, "mu/std"):
        validate(std=[0.0] * 20)
    with np.testing.assert_raises_regex(ValueError, "stats horizon"):
        validate(horizon=24)
    training["dataset"]["image_size"] = [320, 240]
    with np.testing.assert_raises_regex(ValueError, "training.dataset.image_size"):
        validate()


def _check_flow_rtc(tmp_path, *, image_size, stats_image_size):
    ctx = tempfile.TemporaryDirectory() if tmp_path is None else None
    root = Path(ctx.name) if ctx else tmp_path
    proj, saved = _with_isolated_project(root)
    try:
        source = _make_roll_jepa_flow_flat_dir(
            root, name="gyh_flow_rtc_run", image_size=image_size, stats_image_size=stats_image_size,
            real_torch_weights=HAS_TORCH,
        )
        stats_hash = sha256(source / "normalization.json")
        preview = workflow.run_import(source, precision="fp32", dry_run=True)
        assert preview["status"] == "dry_run"
        assert preview["model_type"] == "RollJEPA_FlowRTCPolicy"
        assert preview["image_size"] == image_size
        assert preview["stats_image_size"] == stats_image_size
        assert preview["execution"] == {
            "mode": "async", "prefix_steps": 10, "n_action_steps": 30, "prefetch_remaining_steps": 14
        }

        result = workflow.run_import(source, precision="fp32")
        assert result["status"] == "passed"
        tpaths = workflow.targets("gyh_flow_rtc_run")
        cfg = resolve(tpaths["config"])
        assert sha256(source / "normalization.json") == sha256(tpaths["bundle"] / "normalization.json") == stats_hash
        manifest = json.loads((tpaths["bundle"] / "deployment_manifest.json").read_text())
        assert manifest["contract"]["image_size"] == image_size
        assert cfg["model"]["preprocessing"]["resize"] == image_size[::-1]
        assert cfg["execution"]["mode"] == "async"
        assert cfg["execution"]["prefix_steps"] == 10
        assert cfg["model"]["uses_state"] is False
        assert cfg["model"]["fixed_prefix_steps"] == 10
        assert cfg["model"]["num_steps"] == 10
        assert cfg["model"]["adapter"] == "quicdeploy.policy.roll_jepa:RollJEPAFlowAdapter"

        if not HAS_TORCH:
            print("SKIP torch flow-rtc inference test (torch not installed in this Python env)")
            return

        import torch
        from quicdeploy.common.geometry import relative_prefix
        from quicdeploy.policy.base import load_adapter

        model_cfg = dict(
            cfg["model"],
            device="cpu",
            runtime_versions={"torch": torch.__version__, "numpy": np.__version__},
        )
        adapter = load_adapter(model_cfg)
        adapter.warmup()

        anchor = _valid_anchor_eef20()
        images = {
            "left_wrist": np.full((480, 640, 3), 100, dtype=np.uint8),
            "head": np.full((480, 640, 3), 120, dtype=np.uint8),
            "right_wrist": np.full((480, 640, 3), 140, dtype=np.uint8),
        }
        assert adapter.preprocess(images).shape == (1, 3, 3, image_size[1], image_size[0])
        obs0 = {"images": images, "eef_state": anchor.copy(), "timestamp": 10.0}
        raw0 = adapter.infer(obs0, {"seed": 0, "episode": 0, "anchor_index": 0, "prefix_absolute": None})
        assert raw0.shape == (48, 20)
        abs0 = decode(raw0, anchor, "eef20_relative")
        validate_pose(abs0)

        # Vision-only check: shifting eef_state must NOT change cold-start relative output!
        anchor_shifted = anchor.copy()
        anchor_shifted[:3] += np.array([0.08, -0.05, 0.04])
        obs0_shifted = {"images": images, "eef_state": anchor_shifted, "timestamp": 10.0}
        raw0_shifted = adapter.infer(obs0_shifted, {"seed": 0, "episode": 0, "anchor_index": 0, "prefix_absolute": None})
        assert np.allclose(raw0, raw0_shifted, atol=1e-7)

        # Clean-Prefix RTC check: prefix_absolute (10 steps) must survive ODE exactly!
        prefix_abs = abs0[10:20].copy()
        raw_rtc = adapter.infer(obs0, {"seed": 0, "episode": 0, "anchor_index": 1, "prefix_absolute": prefix_abs})
        expected_rel = relative_prefix(prefix_abs, anchor)
        assert np.max(np.abs(raw_rtc[:10] - expected_rel)) < 1e-12

        # End-to-end QueueScheduler async RTC handoff & blending test
        sched = QueueScheduler(cfg["model"], cfg["execution"], cfg["postprocess"])
        req0 = sched.prepare(0, 10.0, anchor, requested_at=10.0)
        assert req0.prefix_u is None
        pred0 = sched.accept(raw0, req0, received_at=10.005, held_verified=True)
        assert pred0.selected_steps == 30
        t_due = pred0.next_request_time
        assert sched.should_request(t_due)
        req1 = sched.prepare(1, t_due, anchor, requested_at=t_due)
        assert req1.prefix_u is not None and req1.prefix_u.shape == (10, 20)
        raw1 = adapter.infer(obs0, {"seed": 0, "episode": 0, "anchor_index": 1, "prefix_absolute": req1.prefix_u})
        pred1 = sched.accept(raw1, req1, received_at=t_due + 0.005)
        assert pred1.gap_s == 0.0
        assert pred1.fused_steps > 0
        tgt = sched.target(pred1.e.times[0] + 0.02)
        assert tgt is not None and tgt.shape == (20,)
    finally:
        _restore_project(saved)
        if ctx:
            ctx.cleanup()


if __name__ == "__main__":
    test_roll_jepa_v2_import_and_resolve_real_hardware()
    print("PASS: test_roll_jepa_v2_import_and_resolve_real_hardware")
    test_roll_jepa_v1_absolute_and_rejects_joint14()
    print("PASS: test_roll_jepa_v1_absolute_and_rejects_joint14")
    test_roll_jepa_adapter_inference_and_async_scheduler()
    print("PASS: test_roll_jepa_adapter_inference_and_async_scheduler")
    test_roll_jepa_flow_rtc_import_resolve_and_inference()
    print("PASS: test_roll_jepa_flow_rtc_import_resolve_and_inference")
    test_roll_jepa_flow_rtc_high_resolution()
    print("PASS: test_roll_jepa_flow_rtc_high_resolution")
