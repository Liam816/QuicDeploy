"""Roll-JEPA EEF20 policy adapter for QuicDeploy async execution.

Roll-JEPA EEF20 策略适配器，对接 QuicDeploy 异步执行队列：
- 仅使用冻结的纯 PyTorch 后端（不依赖 torchvision/omegaconf/训练源码）；
- 内部按训练视角顺序 [top(head), left_wrist, right_wrist] 缩放至训练分辨率；
- 内部消费 observation['eef_state'] 预测物理 world 系绝对 EEF20 动作块，
  再通过 relative_prefix 转换为 QuicDeploy 标准的 eef20_relative 输出，
  由 QueueScheduler.accept() 无损解码并与上一段轨迹平滑融合。
"""
from contextlib import nullcontext

import cv2
import numpy as np

from ..common.geometry import relative_prefix, validate_pose
from .base import PolicyAdapter

TRAIN_TO_DEPLOY_CAMERA = {
    "top": "head",
    "left_wrist": "left_wrist",
    "right_wrist": "right_wrist",
}


class RollJEPAAdapter(PolicyAdapter):
    """FP32 Roll-JEPA adapter (CPU for offline tests, CUDA on 4090)."""

    _fp16 = False

    def load(self, config):
        from ..config.roll_jepa import load_bundle

        bundle = load_bundle(config, verify_hashes=True)
        expected_dtype = "float16" if self._fp16 else "float32"
        if config.get("weight_dtype") != expected_dtype:
            raise ValueError(f"Roll-JEPA adapter requires {expected_dtype} execution")
        self._configure_runtime(config)

        torch = self.torch
        from .backends.roll_jepa import build_roll_jepa_model

        weights = torch.load(config["weights"], map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(weights, dict) or not weights or not all(torch.is_tensor(v) for v in weights.values()):
            raise ValueError("Roll-JEPA weights must be a plain state_dict")
        for name, tensor in weights.items():
            if tensor.is_floating_point() and (tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()):
                raise ValueError(f"Roll-JEPA parameter tensor must be finite FP32: {name}")

        model_config = bundle["model_config"]
        model = build_roll_jepa_model(model_config)
        model.load_state_dict(weights, strict=True, assign=True)
        self.model = model.to(config["device"]).eval().requires_grad_(False)

        self._horizon = int(config["horizon"])
        self._action_dt_s = float(config.get("action_dt_s", 1.0 / 30.0))
        self._image_size = tuple(int(v) for v in model_config["image_size"])  # (W, H)
        self._train_cameras = tuple(model_config["camera_names"])
        self._deploy_cameras = tuple(TRAIN_TO_DEPLOY_CAMERA[c] for c in self._train_cameras)
        self._action_mode = self.model.action_mode
        self._task_id = int(bundle["inference_config"].get("predictor", {}).get("default_task_id", 0))
        self._proprio_min = self.model.proprio_min.detach().cpu().numpy().astype(np.float32)
        self._proprio_max = self.model.proprio_max.detach().cpu().numpy().astype(np.float32)
        self._last_cmd_claw_traj = None
        self._last_timestamp = None
        self.inference_diagnostics = {}

    def _configure_runtime(self, config):
        import torch

        self.config = config
        self.torch = torch
        pinned = config.get("runtime_versions")
        if pinned is not None and pinned != {"torch": torch.__version__, "numpy": np.__version__}:
            raise ValueError(
                f"Runtime differs from deployment preparation: expected {pinned}, "
                f"got torch={torch.__version__}, numpy={np.__version__}"
            )
        if config["device"] not in ("cpu", "cuda"):
            raise ValueError("Explicit CPU or CUDA device required")
        if self._fp16 and config["device"] != "cuda":
            raise ValueError("Roll-JEPA FP16 adapter requires CUDA")
        if config["device"] == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; no live CPU fallback")
            torch.cuda.init()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(int(config.get("cpu_threads", 4)))
        if int(config.get("fixed_prefix_steps", 0)) != 0:
            raise ValueError("Roll-JEPA does not support fixed RTC prefixes (fixed_prefix_steps must be 0)")

    def reset(self):
        self._last_cmd_claw_traj = None
        self._last_timestamp = None
        self.inference_diagnostics = {}

    def warmup(self):
        torch = self.torch
        w, h = self._image_size
        dev = self.config["device"]
        dummy_px = torch.zeros((1, len(self._deploy_cameras), 3, h, w), dtype=torch.uint8, device=dev)
        dummy_st = torch.zeros((1, 1, 20), dtype=torch.float32, device=dev)
        dummy_tid = torch.tensor([self._task_id], dtype=torch.long, device=dev)
        amp = torch.autocast("cuda", dtype=torch.float16) if self._fp16 else nullcontext()
        with torch.inference_mode(), amp:
            _ = self.model.predict_physical_actions(dummy_px, dummy_st, dummy_tid)
        if dev == "cuda":
            torch.cuda.synchronize()

    def preprocess(self, images):
        """Resize each RGB uint8 view in training order [top(head), left_wrist, right_wrist]."""
        target_w, target_h = self._image_size
        views = []
        for deploy_cam in self._deploy_cameras:
            if deploy_cam not in images:
                raise KeyError(f"Missing camera image: {deploy_cam}")
            img = images[deploy_cam]
            if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
                raise ValueError(f"{deploy_cam}: expected HWC uint8 RGB image, got {img.shape} {img.dtype}")
            if (img.shape[1], img.shape[0]) != (target_w, target_h):
                interp = cv2.INTER_AREA if (target_w <= img.shape[1] and target_h <= img.shape[0]) else cv2.INTER_LINEAR
                img = cv2.resize(img, (target_w, target_h), interpolation=interp)
            views.append(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return np.stack(views, axis=0)[None]  # (1, 3, 3, H, W) uint8

    def infer(self, observation, context):
        if context and context.get("prefix_absolute") is not None:
            raise ValueError(
                "Roll-JEPA does not support RTC prefix conditioning; "
                "configure execution.mode='async' with execution.prefix_steps=0"
            )
        torch = self.torch
        dev = self.config["device"]

        anchor = validate_pose(np.asarray(observation["eef_state"], dtype=np.float64)[None])[0]
        state_in = anchor.astype(np.float32).copy()

        ts = observation.get("timestamp")
        if self._action_mode == "delta_from_state" and self._last_cmd_claw_traj is not None:
            if ts is None or self._last_timestamp is None:
                self._last_cmd_claw_traj = None
            else:
                dt = float(ts) - self._last_timestamp
                if dt < 0.0 or dt > 2.0:
                    # Pause / rehome / clock rewind detected: re-seed gripper from live feedback.
                    self._last_cmd_claw_traj = None
                else:
                    # Interpolate the commanded gripper from the previous chunk at elapsed dt,
                    # avoiding both stale step-0 lag and object-contact feedback mismatch.
                    traj = self._last_cmd_claw_traj
                    u = float(np.clip(dt / max(self._action_dt_s, 1e-6), 0.0, len(traj) - 1))
                    lo = int(np.floor(u))
                    hi = min(lo + 1, len(traj) - 1)
                    alpha = u - lo
                    state_in[[9, 19]] = ((1.0 - alpha) * traj[lo] + alpha * traj[hi]).astype(np.float32)

        pixel_values = torch.from_numpy(self.preprocess(observation["images"])).to(dev)
        state_tensor = torch.from_numpy(state_in).view(1, 1, 20).to(dev)
        task_ids = torch.tensor([self._task_id], dtype=torch.long, device=dev)

        amp = torch.autocast("cuda", dtype=torch.float16) if self._fp16 else nullcontext()
        with torch.inference_mode(), amp:
            pred_abs = self.model.predict_physical_actions(pixel_values, state_tensor, task_ids)

        pred_abs_np = pred_abs[0].float().cpu().numpy().astype(np.float64)
        if pred_abs_np.shape != (self._horizon, 20) or not np.isfinite(pred_abs_np).all():
            raise ValueError(f"Invalid Roll-JEPA prediction shape or non-finite values: {pred_abs_np.shape}")

        # Retain full commanded gripper chunk for elapsed-time interpolation on the next step.
        self._last_cmd_claw_traj = np.clip(
            pred_abs_np[:, [9, 19]], self._proprio_min[[9, 19]], self._proprio_max[[9, 19]]
        ).astype(np.float32)
        if ts is not None:
            self._last_timestamp = float(ts)

        # Validate & orthogonalize rotations, then encode relative to real FK anchor for QueueScheduler.
        pred_abs_valid = validate_pose(pred_abs_np)
        rel_out = relative_prefix(pred_abs_valid, anchor)

        if self.config.get("record_diagnostics", False):
            self.inference_diagnostics = {
                "action_mode": self._action_mode,
                "state_input": state_in.tolist(),
                "pred_abs_step0": pred_abs_valid[0].tolist(),
            }
        else:
            self.inference_diagnostics = {}
        return validate_pose(rel_out)


class RollJEPAFP16Adapter(RollJEPAAdapter):
    """CUDA FP16 autocast execution with FP32 parameters and normalization buffers."""

    _fp16 = True


class RollJEPAFlowAdapter(PolicyAdapter):
    """Vision-only Roll-JEPA Flow Matching + Clean-Prefix RTC adapter (no proprio input)."""

    _fp16 = False

    def load(self, config):
        from ..config.roll_jepa import load_bundle

        bundle = load_bundle(config, verify_hashes=True)
        if not bundle["meta"]["is_flow_rtc"]:
            raise ValueError("RollJEPAFlowAdapter requires a RollJEPA_FlowRTCPolicy bundle")
        expected_dtype = "float16" if self._fp16 else "float32"
        if config.get("weight_dtype") != expected_dtype:
            raise ValueError(f"RollJEPAFlowAdapter requires {expected_dtype} execution")
        self._configure_runtime(config)

        torch = self.torch
        from .backends.roll_jepa import build_roll_jepa_flow_model

        weights = torch.load(config["weights"], map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(weights, dict) or not weights or not all(torch.is_tensor(v) for v in weights.values()):
            raise ValueError("Roll-JEPA Flow weights must be a plain state_dict")
        for name, tensor in weights.items():
            if tensor.is_floating_point() and (tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()):
                raise ValueError(f"Roll-JEPA Flow parameter tensor must be finite FP32: {name}")

        model_config = bundle["model_config"]
        model = build_roll_jepa_flow_model(model_config)
        model.load_state_dict(weights, strict=True, assign=True)
        self.model = model.to(config["device"]).eval().requires_grad_(False)

        self._horizon = int(config["horizon"])
        self._fixed_prefix_steps = int(config["fixed_prefix_steps"])
        self._num_steps = int(config.get("num_steps", 10))
        self._image_size = tuple(int(v) for v in model_config["image_size"])  # (W, H)
        self._train_cameras = tuple(model_config["camera_names"])
        self._deploy_cameras = tuple(TRAIN_TO_DEPLOY_CAMERA[c] for c in self._train_cameras)
        self._task_id = int(bundle["inference_config"].get("predictor", {}).get("default_task_id", 0))
        stats = bundle["stats"]
        self.mean = np.asarray(stats["mu"], dtype=np.float64)
        self.std = np.asarray(stats["std"], dtype=np.float64)
        if (self.mean.shape != (20,) or self.std.shape != (20,)
                or not np.isfinite([self.mean, self.std]).all() or np.any(self.std <= 0)):
            raise ValueError("Invalid Roll-JEPA Flow-RTC normalization stats")
        self.inference_diagnostics = {}

    def _configure_runtime(self, config):
        import torch

        self.config = config
        self.torch = torch
        pinned = config.get("runtime_versions")
        if pinned is not None and pinned != {"torch": torch.__version__, "numpy": np.__version__}:
            raise ValueError(
                f"Runtime differs from deployment preparation: expected {pinned}, "
                f"got torch={torch.__version__}, numpy={np.__version__}"
            )
        if config["device"] not in ("cpu", "cuda"):
            raise ValueError("Explicit CPU or CUDA device required")
        if self._fp16 and config["device"] != "cuda":
            raise ValueError("Roll-JEPA Flow FP16 adapter requires CUDA")
        if config["device"] == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; no live CPU fallback")
            torch.cuda.init()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(int(config.get("cpu_threads", 4)))

    def warmup(self):
        torch = self.torch
        w, h = self._image_size
        dev = self.config["device"]
        dummy_px = torch.zeros((1, len(self._deploy_cameras), 3, h, w), dtype=torch.uint8, device=dev)
        dummy_tid = torch.tensor([self._task_id], dtype=torch.long, device=dev)
        amp = torch.autocast("cuda", dtype=torch.float16) if self._fp16 else nullcontext()
        with torch.inference_mode(), amp:
            _ = self.model.inference(dummy_px, dummy_tid, action_prefix=None, delay=0, num_steps=self._num_steps)
        if dev == "cuda":
            torch.cuda.synchronize()

    def preprocess(self, images):
        target_w, target_h = self._image_size
        views = []
        for deploy_cam in self._deploy_cameras:
            if deploy_cam not in images:
                raise KeyError(f"Missing camera image: {deploy_cam}")
            img = images[deploy_cam]
            if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
                raise ValueError(f"{deploy_cam}: expected HWC uint8 RGB image, got {img.shape} {img.dtype}")
            if (img.shape[1], img.shape[0]) != (target_w, target_h):
                interp = cv2.INTER_AREA if (target_w <= img.shape[1] and target_h <= img.shape[0]) else cv2.INTER_LINEAR
                img = cv2.resize(img, (target_w, target_h), interpolation=interp)
            views.append(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return np.stack(views, axis=0)[None]  # (1, 3, 3, H, W) uint8

    def infer(self, observation, context):
        torch = self.torch
        dev = self.config["device"]
        pixel_values = torch.from_numpy(self.preprocess(observation["images"])).to(dev)
        task_ids = torch.tensor([self._task_id], dtype=torch.long, device=dev)

        seed = (int(context.get("seed", 0)) * 1000003
                + int(context.get("episode", 0)) * 100003
                + int(context.get("anchor_index", 0)))
        noise = torch.randn(
            (1, self._horizon, 20), generator=torch.Generator().manual_seed(seed)
        ).to(dev)

        size = 0
        relative = prefix = None
        absolute = context.get("prefix_absolute") if context else None
        if absolute is not None:
            absolute = np.asarray(absolute, dtype=np.float64)
            if absolute.ndim != 2 or absolute.shape[1] != 20 or not 1 <= len(absolute) <= self._fixed_prefix_steps:
                raise ValueError(
                    f"RTC prefix must contain 1..{self._fixed_prefix_steps} old absolute EEF20 targets"
                )
            size = len(absolute)
            relative = relative_prefix(absolute, observation["eef_state"])
            prefix = torch.as_tensor((relative - self.mean) / self.std, dtype=torch.float32, device=dev)[None]

        amp = torch.autocast("cuda", dtype=torch.float16) if self._fp16 else nullcontext()
        with torch.inference_mode(), amp:
            prediction = self.model.inference(
                pixel_values,
                task_ids,
                action_prefix=prefix,
                delay=size,
                num_steps=self._num_steps,
                noise=noise,
            )

        if prefix is not None:
            expected = prefix.to(dtype=prediction.dtype)
            if not torch.equal(prediction[:, :size], expected):
                raise ValueError("Roll-JEPA Flow-RTC clean prefix changed during ODE denoising")

        normalized = prediction[0].float().cpu().numpy().astype(np.float64)
        output = normalized * self.std + self.mean
        if output.shape != (self._horizon, 20) or not np.isfinite(output).all():
            raise ValueError(f"Invalid Roll-JEPA Flow-RTC prediction: {output.shape}")
        if relative is not None:
            # Remove FP16/FP32 round-trip error on the fixed clean prefix.
            output[:size] = relative

        if self.config.get("record_diagnostics", False):
            self.inference_diagnostics = {
                "normalized_output": normalized.tolist(),
                "prefix_steps": size,
                "noise_seed": seed,
            }
        else:
            self.inference_diagnostics = {}
        return validate_pose(output)


class RollJEPAFlowFP16Adapter(RollJEPAFlowAdapter):
    """CUDA FP16 autocast execution for Roll-JEPA Flow Matching + RTC."""

    _fp16 = True
