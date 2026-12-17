"""Self-contained pure-PyTorch inference model for Roll-JEPA Flow Matching + Clean-Prefix RTC.

纯 PyTorch 推理实现（不依赖 torchvision、omegaconf 或训练仓库）：
- 视觉骨干：与训练端严格一致的 ResNet-18（加载 strict=True）；
- 空间 token：layer4 空间特征 + 2D 正弦位置编码 + 相机嵌入 + 任务 token；
- 动作头：Clean-Prefix RTC 流匹配 Transformer 解码器（10 步 Euler ODE，零本体 state 输入）。
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from .model import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ResNet18Backbone,
    build_2d_sincos_pos_embed,
)


class DyT(nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self._alpha = nn.Parameter(torch.ones(1) * 0.5)
        self._weight = nn.Parameter(torch.ones(1, emb_dim))
        self._bias = nn.Parameter(torch.zeros(1, emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self._alpha * x) * self._weight + self._bias


class FFN(nn.Module):
    def __init__(self, emb_dim: int, drop_ratio: float = 0.15):
        super().__init__()
        self._proj = nn.Linear(emb_dim, emb_dim * 4)
        self._proj2 = nn.Linear(emb_dim * 4, emb_dim)
        self._act = nn.SiLU()
        self._drop = nn.Dropout(drop_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._proj2(self._drop(self._act(self._proj(x))))


class AttLayer(nn.Module):
    def __init__(self, input_dim: int, emb_dim: int, num_heads: int = 8, ffn_dropout: float = 0.15):
        super().__init__()
        self._q_proj = nn.Linear(input_dim, emb_dim)
        self._k_proj = nn.Linear(input_dim, emb_dim)
        self._v_proj = nn.Linear(input_dim, emb_dim)
        self._q_norm = DyT(emb_dim)
        self._k_norm = DyT(emb_dim)
        self._norm2 = DyT(emb_dim)
        self._att = nn.MultiheadAttention(emb_dim, num_heads, batch_first=True)
        self._ffn = FFN(emb_dim, ffn_dropout)

    def forward(self, x: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q = self._q_norm(self._q_proj(x))
        k = self._k_norm(self._k_proj(kv))
        v = self._v_proj(kv)
        att, _ = self._att(q, k, v, need_weights=False)
        x = x + att
        x = x + self._ffn(self._norm2(x))
        return x


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if dim < 4 or dim % 2 != 0:
            raise ValueError(f"time_dim must be even and >= 4, got {dim}")
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        freq_scale = math.log(10000.0) / (half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -freq_scale)
        angles = t.float()[:, None] * freqs[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class AdaLNBlock(nn.Module):
    def __init__(self, hidden_dim: int, time_embed_dim: int):
        super().__init__()
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.time_mlp = nn.Linear(time_embed_dim, hidden_dim * 2)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.time_mlp(t_emb).chunk(2, dim=-1)
        x_norm = self.norm(x) * (1.0 + scale) + shift
        return x + self.linear2(self.act(self.linear1(x_norm)))


class FlowMatchingActionDecoder(nn.Module):
    def __init__(
        self,
        emb_dim: int = 256,
        time_dim: int = 32,
        out_dim: int = 20,
        n_att_layer: int = 4,
        n_context: int = 48,
        num_heads: int = 8,
        ffn_dropout: float = 0.15,
    ):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.time_dim = int(time_dim)
        self.out_dim = int(out_dim)
        self.n_context = int(n_context)
        self._action_proj = nn.Linear(self.out_dim, self.emb_dim)
        self._time_embedding = SinusoidalTimeEmbedding(self.time_dim)
        self._query_pe = nn.Parameter(torch.randn(self.n_context, self.emb_dim) * 0.02)
        self._ada_ln = nn.ModuleList([AdaLNBlock(self.emb_dim, self.time_dim) for _ in range(n_att_layer)])
        self._self_att = nn.ModuleList(
            [AttLayer(self.emb_dim, self.emb_dim, num_heads=num_heads, ffn_dropout=ffn_dropout) for _ in range(n_att_layer)]
        )
        self._cross_att = nn.ModuleList(
            [AttLayer(self.emb_dim, self.emb_dim, num_heads=num_heads, ffn_dropout=ffn_dropout) for _ in range(n_att_layer)]
        )
        self._smoother = nn.ModuleList([nn.Conv1d(self.emb_dim, self.emb_dim, 3, 1, 1) for _ in range(n_att_layer)])
        self._out_proj = nn.Linear(self.emb_dim, self.out_dim)

    def forward(self, context: torch.Tensor, noisy_action: torch.Tensor, flow_time: torch.Tensor) -> torch.Tensor:
        batch_size, horizon, action_dim = noisy_action.shape
        if horizon != self.n_context or action_dim != self.out_dim:
            raise ValueError(f"Expected noisy_action (B, {self.n_context}, {self.out_dim}), got {tuple(noisy_action.shape)}")
        if flow_time.ndim == 1:
            flow_time = flow_time[:, None].expand(-1, horizon)
        elif flow_time.shape[1] == 1:
            flow_time = flow_time.expand(-1, horizon)

        query = self._action_proj(noisy_action) + self._query_pe[None]
        time_emb = self._time_embedding(flow_time.reshape(-1)).reshape(batch_size, horizon, self.time_dim).to(query.dtype)
        for ada_ln, sa, ca, sm in zip(self._ada_ln, self._self_att, self._cross_att, self._smoother):
            query = ada_ln(query, time_emb)
            query = sa(query, query)
            query = ca(query, context)
            query = sm(query.permute(0, 2, 1)).permute(0, 2, 1)
        return self._out_proj(query)


class RollJEPAFlowInferenceModel(nn.Module):
    """Exact state_dict-compatible inference graph for RollJEPAFlowPolicy (without JEPA training head)."""

    def __init__(self, model_config: dict[str, Any]):
        super().__init__()
        common = model_config["common"]
        mcfg = model_config["model"]
        fd_cfg = mcfg["flow_decoder"]

        self.action_chunk_size = int(common["action_chunk_size"])
        self.action_dim = int(common["action_dim"])
        self.camera_names = tuple(model_config["camera_names"])
        self.num_cameras = len(self.camera_names)
        self.embed_dim = int(mcfg["embed_dim"])
        self.max_delay = int(fd_cfg.get("max_delay", 10))
        self.task_names = list(model_config["task_names"])

        if mcfg["vision_encoder"].get("type", "resnet18") != "resnet18":
            raise ValueError(f"Unsupported Roll-JEPA Flow encoder: {mcfg['vision_encoder'].get('type')!r}")
        self.backbone = ResNet18Backbone()
        feat_dim = self.backbone.layer4[-1].conv2.out_channels  # 512

        self.spatial_norm = nn.LayerNorm(feat_dim)
        self.spatial_proj = nn.Linear(feat_dim, self.embed_dim)
        self.camera_embed = nn.Parameter(torch.zeros(1, self.num_cameras, 1, self.embed_dim))
        self.task_embedding = nn.Embedding(len(self.task_names), self.embed_dim)
        self.action_decoder = FlowMatchingActionDecoder(
            emb_dim=self.embed_dim,
            time_dim=int(fd_cfg.get("time_dim", 32)),
            out_dim=self.action_dim,
            n_att_layer=int(fd_cfg.get("n_att_layer", 4)),
            n_context=self.action_chunk_size,
            num_heads=int(fd_cfg.get("num_heads", 8)),
            ffn_dropout=float(fd_cfg.get("ffn_dropout", 0.15)),
        )

        self.register_buffer("image_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("action_mu", torch.zeros(self.action_dim, dtype=torch.float32))
        self.register_buffer("action_std", torch.ones(self.action_dim, dtype=torch.float32))

    def _apply(self, fn, recurse: bool = True):
        keep = {n: getattr(self, n) for n in ("image_mean", "image_std", "action_mu", "action_std")}
        super()._apply(fn, recurse)
        dev = self.action_decoder._out_proj.weight.device
        for n, t in keep.items():
            setattr(self, n, t.to(device=dev, dtype=torch.float32))
        return self

    def encode_visual(self, pixel_values: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        if pixel_values.dtype == torch.uint8:
            img = pixel_values.float().div_(255.0)
            img = (img - self.image_mean) / self.image_std
        else:
            img = pixel_values
        img = img.to(self.action_decoder._out_proj.weight.dtype)
        bsz, cams = img.shape[:2]
        b = self.backbone
        x = img.flatten(0, 1)
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        feat_map = b.layer4(b.layer3(b.layer2(b.layer1(x))))  # (B*C, 512, H_f, W_f)
        h_f, w_f = feat_map.shape[2], feat_map.shape[3]
        raw_tokens = feat_map.flatten(2).transpose(1, 2)
        pos = build_2d_sincos_pos_embed(h_f, w_f, self.embed_dim, raw_tokens.device, raw_tokens.dtype)
        sp = self.spatial_proj(self.spatial_norm(raw_tokens)) + pos
        sp = sp.reshape(bsz, cams, h_f * w_f, self.embed_dim) + self.camera_embed
        sp = sp.reshape(bsz, cams * h_f * w_f, self.embed_dim)
        task_tok = self.task_embedding(task_ids).to(sp.dtype)[:, None, :]
        return torch.cat((sp, task_tok), dim=1)

    @torch.no_grad()
    def inference(
        self,
        pixel_values: torch.Tensor,
        task_ids: torch.Tensor,
        action_prefix: torch.Tensor | None = None,
        delay: int | torch.Tensor | None = None,
        num_steps: int = 10,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = pixel_values.shape[0]
        device = pixel_values.device
        dtype = self.action_decoder._out_proj.weight.dtype
        if noise is None:
            x_t = torch.randn((bsz, self.action_chunk_size, self.action_dim), device=device, dtype=dtype)
        else:
            x_t = noise.to(device=device, dtype=dtype).clone()

        if action_prefix is None:
            prefix = torch.zeros_like(x_t)
            inferred_delay = 0
        else:
            plen = int(action_prefix.shape[1])
            if plen > self.action_chunk_size:
                raise ValueError(f"action_prefix length {plen} exceeds horizon {self.action_chunk_size}")
            prefix = torch.zeros_like(x_t)
            prefix[:, :plen] = action_prefix.to(device=device, dtype=dtype)
            inferred_delay = plen

        if delay is None:
            delay_t = torch.full((bsz,), inferred_delay, device=device, dtype=torch.long)
        else:
            delay_t = torch.as_tensor(delay, device=device, dtype=torch.long)
            if delay_t.ndim == 0:
                delay_t = delay_t.expand(bsz)

        prefix_mask = torch.arange(self.action_chunk_size, device=device)[None, :] < delay_t[:, None]
        prefix_mask_3d = prefix_mask[:, :, None]

        context = self.encode_visual(pixel_values, task_ids)
        dt = 1.0 / float(num_steps)
        for step in range(num_steps):
            t_val = step * dt
            x_t = torch.where(prefix_mask_3d, prefix, x_t)
            token_time = torch.full((bsz, self.action_chunk_size), t_val, device=device, dtype=x_t.dtype)
            token_time = torch.where(prefix_mask, torch.ones_like(token_time), token_time)
            velocity = self.action_decoder(context, x_t, token_time)
            x_t = x_t + dt * velocity
        return torch.where(prefix_mask_3d, prefix, x_t)


def build_roll_jepa_flow_model(model_config: dict[str, Any]) -> RollJEPAFlowInferenceModel:
    return RollJEPAFlowInferenceModel(model_config)
