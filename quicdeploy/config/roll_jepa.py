"""Roll-JEPA EEF20 bundle contract (MLP async + Flow Matching RTC); no torch or hardware imports.
Roll-JEPA EEF20 部署包契约校验（支持原生 MLP 异步与纯视觉 Flow Matching + Clean-Prefix RTC）；
配置检查不加载 torch，也不连接硬件。
"""
from pathlib import Path

import numpy as np

from ..common.io import load_json, sha256
from ..common.validation import is_int
from .model import CAMERA_ORDER, PHYSICAL_CONTRACT
from .quicforge import CAMERA_MAP, FILES, checked_path, require

FORMAT = "roll_jepa_eef20_v1"
FLOW_FORMAT = "roll_jepa_flow_rtc_eef20_v1"
FORMATS = (FORMAT, FLOW_FORMAT)
MODEL_TYPE = "RollJEPA_CNNBPTTPolicy"
FLOW_MODEL_TYPE = "RollJEPA_FlowRTCPolicy"
MODEL_TYPES = (MODEL_TYPE, FLOW_MODEL_TYPE)
MODEL_CAMERA_ORDER = ["top", "left_wrist", "right_wrist"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
ADAPTERS = {
    "quicdeploy.policy.roll_jepa:RollJEPAAdapter": "float32",
    "quicdeploy.policy.roll_jepa:RollJEPAFP16Adapter": "float16",
}
FLOW_ADAPTERS = {
    "quicdeploy.policy.roll_jepa:RollJEPAFlowAdapter": "float32",
    "quicdeploy.policy.roll_jepa:RollJEPAFlowFP16Adapter": "float16",
}


def preprocessing_spec(image_size):
    """Store explicit preprocessing metadata for the model card ([H, W] resize)."""
    width, height = int(image_size[0]), int(image_size[1])
    return {
        "resize": [height, width],
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "color": "RGB",
        "interpolation": "cv2.INTER_AREA",
    }


def code_paths():
    """Pin all Roll-JEPA inference implementation files into the model card."""
    project = Path(__file__).resolve().parents[2]
    return [
        project / "quicdeploy/policy/backends/roll_jepa/__init__.py",
        project / "quicdeploy/policy/backends/roll_jepa/model.py",
        project / "quicdeploy/policy/backends/roll_jepa/flow_model.py",
        project / "quicdeploy/policy/roll_jepa.py",
        project / "quicdeploy/config/roll_jepa.py",
    ]


def _validate_bounds(section, label):
    if not isinstance(section, dict):
        raise ValueError(f"Roll-JEPA normalization missing {label}")
    lo = np.asarray(section.get("min"), dtype=np.float64)
    hi = np.asarray(section.get("max"), dtype=np.float64)
    if lo.shape != (20,) or hi.shape != (20,) or not np.isfinite([lo, hi]).all() or np.any(hi < lo):
        raise ValueError(f"Roll-JEPA {label} requires finite 20D min/max vectors with max >= min")


def _validate_image_size(image_size, label):
    if (not isinstance(image_size, list) or len(image_size) != 2
            or not all(is_int(v) and v >= 64 for v in image_size)):
        raise ValueError(f"Invalid {label} image_size [W, H]: {image_size!r}")


def _validate_zscore(stats):
    mu = np.asarray(stats.get("mu"), dtype=np.float64)
    std = np.asarray(stats.get("std"), dtype=np.float64)
    if mu.shape != (20,) or std.shape != (20,) or not np.isfinite([mu, std]).all() or np.any(std <= 0):
        raise ValueError("Roll-JEPA Flow-RTC requires finite 20D mu/std with std > 0")


def _validate_conversion(conversion):
    require(conversion.get("fps"), 30, "Roll-JEPA data fps")
    kinematics = conversion["kinematics"]
    labels = conversion["pose_labels"]
    for side in ("left", "right"):
        require(kinematics[side]["base_link"], PHYSICAL_CONTRACT["frame"], f"Roll-JEPA {side} frame")
        require(kinematics[side]["end_link"], PHYSICAL_CONTRACT["ends"][side], f"Roll-JEPA {side} endpoint")
    for key, value in {
        "position_unit": "meters",
        "gripper_unit": "millimeters",
        "rotation_representation": "rotation_6d_first_two_columns",
        "tcp_offset_applied": False,
    }.items():
        require(labels.get(key), value, "Roll-JEPA " + key)
    require(
        conversion.get("camera_map"),
        {
            "observation.images.head": "top",
            "observation.images.left_wrist": "left_wrist",
            "observation.images.right_wrist": "right_wrist",
        },
        "Roll-JEPA camera map",
    )
    sources = conversion.get("quicforge_sources")
    if sources is not None:
        if not isinstance(sources, list) or not sources:
            raise ValueError("Roll-JEPA conversion quicforge_sources must be a non-empty list")
        for entry in sources:
            if not isinstance(entry, dict) or entry.get("metadata_available") is not True:
                raise ValueError("Roll-JEPA conversion source metadata is missing")
            meta = entry.get("metadata")
            if not isinstance(meta, dict):
                raise ValueError("Roll-JEPA conversion source metadata must be a mapping")
            for key in ("schema_version", "source_robot_type", "robot_profile", "fps", "kinematics", "pose_labels", "camera_map"):
                require(meta.get(key), conversion.get(key), "Roll-JEPA dataset physical contract." + key)


def validate_roll_jepa_flow(model_config, inference, stats, training, checkpoint, conversion):
    """Validate an exported Roll-JEPA Flow Matching + Clean-Prefix RTC bundle."""
    require(model_config.get("type"), FLOW_MODEL_TYPE, "Roll-JEPA Flow-RTC model type")
    common = model_config.get("common", {})
    mcfg = model_config.get("model", {})
    fd_cfg = mcfg.get("flow_decoder", {})
    require(common.get("action_dim"), 20, "Roll-JEPA Flow-RTC action_dim (QuicDeploy requires EEF20)")
    horizon = common.get("action_chunk_size")
    if not is_int(horizon) or horizon < 12:
        raise ValueError(f"Roll-JEPA Flow-RTC requires integer action_chunk_size >= 12, got {horizon!r}")
    require(mcfg.get("use_proprio"), False, "Roll-JEPA Flow-RTC use_proprio (must be vision-only)")
    require(model_config.get("use_proprio"), False, "Roll-JEPA Flow-RTC top-level use_proprio")
    require(model_config.get("protocol"), "eef20_relative", "Roll-JEPA Flow-RTC protocol")
    encoder = mcfg.get("vision_encoder", {})
    require(encoder.get("type"), "resnet18", "Roll-JEPA Flow-RTC vision_encoder.type")
    require(encoder.get("pretrained"), False, "Roll-JEPA Flow-RTC offline inference pretrained flag")
    require(encoder.get("weights_path"), None, "Roll-JEPA Flow-RTC offline inference weights_path")
    require(model_config.get("camera_names"), MODEL_CAMERA_ORDER, "Roll-JEPA Flow-RTC camera_names")
    image_size = model_config.get("image_size")
    _validate_image_size(image_size, "Roll-JEPA Flow-RTC")
    task_names = model_config.get("task_names")
    if not isinstance(task_names, list) or not task_names:
        raise ValueError("Roll-JEPA Flow-RTC requires a non-empty task_names list")
    max_delay = fd_cfg.get("max_delay", model_config.get("max_delay"))
    if not is_int(max_delay) or not 1 <= max_delay < horizon:
        raise ValueError(f"Invalid Roll-JEPA Flow-RTC max_delay: {max_delay!r}")
    first_offset = model_config.get("first_target_offset_steps", 1)
    if not is_int(first_offset) or first_offset not in (0, 1):
        raise ValueError(f"Invalid Roll-JEPA Flow-RTC first_target_offset_steps: {first_offset!r}")

    require(training.get("common", {}).get("action_dim"), 20, "training.common.action_dim")
    require(training.get("common", {}).get("action_chunk_size"), horizon, "training.common.action_chunk_size")
    require(training.get("dataset", {}).get("camera_names"), MODEL_CAMERA_ORDER, "training.dataset.camera_names")
    require(training.get("dataset", {}).get("image_size"), image_size, "training.dataset.image_size")
    require(checkpoint.get("format_version"), 1, "Roll-JEPA Flow-RTC checkpoint format_version")

    predictor = inference.get("predictor", {})
    require(predictor.get("type"), "RollJEPAFlowRTCPredictor", "Roll-JEPA Flow-RTC predictor type")
    require(predictor.get("action_chunk_size"), horizon, "Roll-JEPA Flow-RTC predictor action_chunk_size")
    require(predictor.get("max_delay"), max_delay, "Roll-JEPA Flow-RTC predictor max_delay")
    num_steps = predictor.get("num_steps", 10)
    if not is_int(num_steps) or num_steps < 1:
        raise ValueError(f"Invalid Roll-JEPA Flow-RTC num_steps: {num_steps!r}")
    exec_h = predictor.get("action_execution_horizon", min(30, horizon))
    if not is_int(exec_h) or not max_delay < exec_h <= horizon:
        raise ValueError(f"Invalid Roll-JEPA Flow-RTC action_execution_horizon: {exec_h!r}")

    require(stats.get("normalization_mode"), "zscore_eef20_relative", "Roll-JEPA Flow-RTC normalization_mode")
    require(stats.get("protocol"), "eef20_relative", "Roll-JEPA Flow-RTC stats protocol")
    require(stats.get("horizon"), horizon, "Roll-JEPA Flow-RTC stats horizon")
    require(stats.get("camera_order"), MODEL_CAMERA_ORDER, "Roll-JEPA Flow-RTC stats camera_order")
    # Flow-RTC mu/std normalize EEF20 actions. The stats file records the source
    # resolution, while model_config and training.dataset determine the visual input.
    _validate_image_size(stats.get("image_size"), "Roll-JEPA Flow-RTC stats")
    _validate_zscore(stats)
    _validate_conversion(conversion)

    prefetch = min(exec_h - 1, max(max_delay + 4, max_delay))
    return {
        "bundle_format": FLOW_FORMAT,
        "is_flow_rtc": True,
        "physical": PHYSICAL_CONTRACT,
        "horizon": int(horizon),
        "execution_horizon": int(exec_h),
        "prefetch_remaining_steps": int(prefetch),
        "fixed_prefix_steps": int(max_delay),
        "num_steps": int(num_steps),
        "uses_state": False,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "action_mode": "eef20_relative_flow_rtc",
        "weights_variant": str(model_config.get("weights_variant", "ema")),
        "fps": 30,
        "target_contract": {
            "pose_source": "action",
            "anchor_pose_source": "state",
            "protocol": "eef20_relative",
            "first_target_offset_steps": int(first_offset),
            "max_delay": int(max_delay),
        },
    }


def validate_roll_jepa(model_config, inference, stats, training, checkpoint, conversion):
    """Validate an exported Roll-JEPA EEF20 bundle (MLP async or Flow-RTC) and return metadata."""
    if model_config.get("type") == FLOW_MODEL_TYPE:
        return validate_roll_jepa_flow(model_config, inference, stats, training, checkpoint, conversion)

    require(model_config.get("type"), MODEL_TYPE, "Roll-JEPA model type")
    common = model_config.get("common", {})
    mcfg = model_config.get("model", {})
    require(common.get("action_dim"), 20, "Roll-JEPA action_dim (QuicDeploy requires EEF20)")
    require(common.get("state_dim"), 20, "Roll-JEPA state_dim (QuicDeploy requires EEF20)")
    horizon = common.get("action_chunk_size")
    if not is_int(horizon) or horizon < 2:
        raise ValueError(f"Roll-JEPA requires integer action_chunk_size >= 2, got {horizon!r}")
    require(mcfg.get("use_proprio"), True, "Roll-JEPA use_proprio")
    action_mode = str(mcfg.get("action_mode", model_config.get("action_mode", "absolute")))
    if action_mode not in ("absolute", "delta_from_state"):
        raise ValueError(f"Unsupported Roll-JEPA action_mode: {action_mode!r}")
    encoder = mcfg.get("vision_encoder", {})
    require(encoder.get("type"), "resnet18", "Roll-JEPA vision_encoder.type")
    require(encoder.get("pretrained"), False, "Roll-JEPA offline inference pretrained flag")
    require(encoder.get("weights_path"), None, "Roll-JEPA offline inference weights_path")
    require(model_config.get("camera_names"), MODEL_CAMERA_ORDER, "Roll-JEPA camera_names")
    image_size = model_config.get("image_size")
    _validate_image_size(image_size, "Roll-JEPA")
    task_names = model_config.get("task_names")
    if not isinstance(task_names, list) or not task_names:
        raise ValueError("Roll-JEPA requires a non-empty task_names list")

    require(training.get("common", {}).get("action_dim"), 20, "training.common.action_dim")
    require(training.get("common", {}).get("state_dim"), 20, "training.common.state_dim")
    require(training.get("common", {}).get("action_chunk_size"), horizon, "training.common.action_chunk_size")
    require(training.get("dataset", {}).get("camera_names"), MODEL_CAMERA_ORDER, "training.dataset.camera_names")
    require(training.get("dataset", {}).get("image_size"), image_size, "training.dataset.image_size")
    require(checkpoint.get("format_version"), 1, "Roll-JEPA checkpoint format_version")

    predictor = inference.get("predictor", {})
    require(predictor.get("type"), "RollJEPAActionPredictor", "Roll-JEPA inference predictor type")
    require(predictor.get("action_chunk_size"), horizon, "Roll-JEPA inference action_chunk_size")
    exec_h = predictor.get("action_execution_horizon", min(14, horizon))
    if not is_int(exec_h) or not 1 <= exec_h <= horizon:
        raise ValueError(f"Invalid Roll-JEPA action_execution_horizon: {exec_h!r}")

    require(stats.get("normalization_mode"), "minmax_neg1_pos1", "Roll-JEPA normalization_mode")
    require(stats.get("horizon"), horizon, "Roll-JEPA normalization horizon")
    require(stats.get("camera_order"), MODEL_CAMERA_ORDER, "Roll-JEPA normalization camera_order")
    require(stats.get("image_size"), image_size, "Roll-JEPA normalization image_size")
    stats_key = stats.get("stats_key", "quicrobot")
    inner_stats = stats.get(stats_key, stats)
    action_field = "delta_action" if action_mode == "delta_from_state" else "action"
    _validate_bounds(inner_stats.get(action_field), action_field)
    _validate_bounds(inner_stats.get("proprio"), "proprio")

    _validate_conversion(conversion)

    prefetch = max(2, min(4, exec_h - 1))
    return {
        "bundle_format": FORMAT,
        "is_flow_rtc": False,
        "physical": PHYSICAL_CONTRACT,
        "horizon": int(horizon),
        "execution_horizon": int(exec_h),
        "prefetch_remaining_steps": int(prefetch),
        "fixed_prefix_steps": 0,
        "num_steps": None,
        "uses_state": True,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "action_mode": action_mode,
        "weights_variant": "model",
        "fps": 30,
        "target_contract": {
            "pose_source": "action",
            "anchor_pose_source": "state",
            "raw_network_target": action_mode,
            "first_target_offset_steps": 0,
        },
    }


def load_bundle(config, *, verify_hashes=True):
    fmt = config.get("artifact_format")
    if fmt not in FORMATS:
        raise ValueError(f"Roll-JEPA artifact format mismatch: {fmt!r}")
    root = Path(config["artifact_dir"]).resolve()
    manifest_path = checked_path(root, "deployment_manifest.json")
    manifest = load_json(manifest_path)
    require(manifest.get("schema_version"), 1, "Roll-JEPA bundle schema")
    require(manifest.get("format"), fmt, "Roll-JEPA bundle format")
    files = manifest.get("files", {})
    if set(files) != FILES:
        raise ValueError("Roll-JEPA bundle file manifest is incomplete or has unknown members")
    paths = {name: checked_path(root, name) for name in files}
    if verify_hashes:
        for name, path in paths.items():
            if sha256(path) != files[name]:
                raise ValueError(f"Roll-JEPA bundle artifact changed: {name}")
    model = load_json(paths["model_config.json"])
    inference = load_json(paths["inference_config.json"])
    stats = load_json(paths["normalization.json"])
    training = load_json(paths["provenance/training_config.json"])
    checkpoint = load_json(paths["provenance/checkpoint.json"])
    conversion = load_json(paths["provenance/conversion_meta.json"])
    meta = validate_roll_jepa(model, inference, stats, training, checkpoint, conversion)
    require(meta["bundle_format"], fmt, "Roll-JEPA bundle format vs model type")

    expected_contract = {
        **meta["physical"],
        "horizon": meta["horizon"],
        "action_dt_s": 1 / meta["fps"],
        "first_target_offset_s": 1 / meta["fps"],
        "fixed_prefix_steps": meta["fixed_prefix_steps"],
        "target_contract": meta["target_contract"],
        "action_mode": meta["action_mode"],
        "image_size": meta["image_size"],
        "camera_map": CAMERA_MAP,
    }
    require(manifest.get("contract"), expected_contract, "Roll-JEPA physical contract")
    for key in (*meta["physical"], "horizon", "action_dt_s", "first_target_offset_s",
                "fixed_prefix_steps", "target_contract"):
        require(config.get(key), expected_contract[key], "Roll-JEPA model card." + key)
    for key, expected in {
        "supervision": "action",
        "uses_state": meta["uses_state"],
        "uses_language": False,
        "output_domain": "physical",
        "cameras": CAMERA_ORDER,
        "preprocessing": preprocessing_spec(meta["image_size"]),
    }.items():
        require(config.get(key), expected, "Roll-JEPA card." + key)
    expected_adapters = FLOW_ADAPTERS if meta["is_flow_rtc"] else ADAPTERS
    if config.get("adapter") not in expected_adapters:
        raise ValueError(f"Unsupported adapter for Roll-JEPA bundle: {config.get('adapter')!r}")
    require(config.get("weight_dtype"), expected_adapters[config["adapter"]], "Roll-JEPA execution precision")
    if meta["is_flow_rtc"]:
        require(config.get("num_steps"), meta["num_steps"], "Roll-JEPA Flow-RTC num_steps")
    require(config.get("weights_sha256"), files["weights.pt"], "Roll-JEPA card weight identity")
    for key, name in (
        ("weights", "weights.pt"),
        ("normalization", "normalization.json"),
        ("export_metadata", "deployment_manifest.json"),
    ):
        require(str(Path(config[key]).resolve()), str((root / name).resolve()), "Roll-JEPA path." + key)
    for key, card_key in (("epoch", "checkpoint_epoch"), ("global_step", "global_step")):
        require(manifest["source"].get(key), checkpoint[key], "Roll-JEPA source." + key)
        require(config.get(card_key), checkpoint[key], "Roll-JEPA card." + card_key)
    require(manifest["source"].get("input_weights_sha256"), files["weights.pt"], "Roll-JEPA source weights hash")
    return {
        "manifest": manifest,
        "model_config": model,
        "inference_config": inference,
        "stats": stats,
        "conversion": conversion,
        "meta": meta,
        "paths": paths,
    }
