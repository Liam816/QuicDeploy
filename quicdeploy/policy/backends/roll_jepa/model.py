"""Self-contained Roll-JEPA inference model using only core PyTorch modules.

自包含的 Roll-JEPA 推理网络，仅依赖纯 PyTorch（不依赖 torchvision 或 omegaconf），
权重键名与训练侧 ResNet18AdapterEncoder + CNNBPTTPolicy 逐键完全一致，支持 strict=True 加载。
Supports both V1 (absolute, 224x224, query_num=1) and V2 (delta_from_state,
320x240, query_num=4, 2D sincos PE, proprio_encoder).
"""
import math

import torch
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _BasicBlock(nn.Module):
    """Exact torchvision ResNet-18 BasicBlock with identical parameter names."""

    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class ResNet18Backbone(nn.Module):
    """Pure-PyTorch ResNet-18 feature trunk matching torchvision state_dict keys."""

    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.Identity()
        self.fc = nn.Identity()

    def _make_layer(self, planes: int, blocks: int, stride: int):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [_BasicBlock(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(_BasicBlock(self.inplanes, planes))
        return nn.Sequential(*layers)


def build_2d_sincos_pos_embed(height: int, width: int, embed_dim: int, device, dtype):
    if embed_dim % 4 != 0:
        raise ValueError(f"2D sincos pos embed requires embed_dim divisible by 4, got {embed_dim}")
    quarter_dim = embed_dim // 4
    omega = torch.arange(quarter_dim, device=device, dtype=torch.float32) / float(quarter_dim)
    omega = 1.0 / (10000.0 ** omega)

    grid_y = torch.linspace(-1.0, 1.0, steps=height, device=device, dtype=torch.float32)
    grid_x = torch.linspace(-1.0, 1.0, steps=width, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    yy = yy.reshape(-1, 1) * math.pi
    xx = xx.reshape(-1, 1) * math.pi

    out_y = yy * omega.view(1, -1)
    out_x = xx * omega.view(1, -1)
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
    return pos.unsqueeze(0).to(dtype=dtype)


class ConcatSelfAttentionAdapter(nn.Module):
    def __init__(self, feat_dim: int, embed_dim: int, query_num: int, depth: int,
                 num_heads: int, dropout: float, use_2d_pos_embed: bool = False):
        super().__init__()
        self.query_num = int(query_num)
        self.use_2d_pos_embed = bool(use_2d_pos_embed)
        self.input_norm = nn.LayerNorm(feat_dim)
        self.feature_proj = nn.Linear(feat_dim, embed_dim)
        self.query_tokens = nn.Parameter(torch.zeros(1, self.query_num, embed_dim))
        layer = nn.TransformerEncoderLayer(
            embed_dim,
            num_heads,
            embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.self_attention = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, features, spatial_shape=None):
        features = self.feature_proj(self.input_norm(features))
        if self.use_2d_pos_embed:
            if spatial_shape is None:
                raise ValueError("spatial_shape=(H, W) is required when use_2d_pos_embed=True")
            pos = build_2d_sincos_pos_embed(
                spatial_shape[0], spatial_shape[1],
                features.shape[-1], features.device, features.dtype,
            )
            features = features + pos
        queries = self.query_tokens.expand(features.shape[0], -1, -1)
        joined = torch.cat([queries, features], dim=1)
        joined = self.self_attention(joined)
        return self.norm(joined[:, :self.query_num])


class ResNet18AdapterEncoder(nn.Module):
    def __init__(self, model_cfg: dict):
        super().__init__()
        encoder_cfg = model_cfg["vision_encoder"]
        if encoder_cfg.get("type") != "resnet18":
            raise ValueError(f"Unsupported Roll-JEPA vision_encoder.type: {encoder_cfg.get('type')!r}")
        adapter_cfg = model_cfg["adapter"]
        self.embed_dim = int(model_cfg["embed_dim"])
        self.query_num = int(adapter_cfg.get("query_num", 1))
        depth = int(adapter_cfg.get("depth", 2))
        num_heads = int(adapter_cfg.get("num_heads", 8))
        use_2d_pos_embed = bool(adapter_cfg.get("use_2d_pos_embed", False))
        if self.query_num <= 0 or self.embed_dim % num_heads != 0:
            raise ValueError("Invalid Roll-JEPA adapter dimensions")
        self.feature_dim = self.query_num * self.embed_dim
        self.backbone = ResNet18Backbone()
        self.adapter = ConcatSelfAttentionAdapter(
            feat_dim=512,
            embed_dim=self.embed_dim,
            query_num=self.query_num,
            depth=depth,
            num_heads=num_heads,
            dropout=float(model_cfg.get("vision_dropout", 0.0)),
            use_2d_pos_embed=use_2d_pos_embed,
        )

    def forward(self, pixel_values):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(pixel_values))))
        x = b.layer4(b.layer3(b.layer2(b.layer1(x))))
        h_f, w_f = x.shape[2], x.shape[3]
        tokens = x.flatten(2).transpose(1, 2)
        out = self.adapter(tokens, spatial_shape=(h_f, w_f))
        return out.squeeze(1) if self.query_num == 1 else out.flatten(1)


def _build_mlp(hidden_dims, input_dim: int, dropout: float):
    layers = []
    for hidden_dim in hidden_dims:
        dim = int(hidden_dim)
        layers.extend([
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ])
        input_dim = dim
    return nn.Sequential(*layers), input_dim


class CNNBPTTPolicy(nn.Module):
    """Frozen inference-ready Roll-JEPA policy matching training state_dict exactly."""

    def __init__(self, model_config: dict):
        super().__init__()
        common = model_config["common"]
        mcfg = model_config["model"]
        self.task_names = list(model_config["task_names"])
        self.camera_names = tuple(model_config["camera_names"])
        self.num_cameras = len(self.camera_names)
        self.action_chunk_size = int(common["action_chunk_size"])
        self.action_dim = int(common["action_dim"])
        self.use_proprio = bool(mcfg["use_proprio"])
        self.state_dim = int(common["state_dim"]) if self.use_proprio else 0
        self.action_mode = str(mcfg.get("action_mode", model_config.get("action_mode", "absolute")))
        if self.action_mode not in ("absolute", "delta_from_state"):
            raise ValueError(f"Unsupported Roll-JEPA action_mode: {self.action_mode!r}")
        self.proprio_proj = bool(mcfg.get("proprio_proj", False))
        self.embed_dim = int(mcfg["embed_dim"])

        self.online_encoder = ResNet18AdapterEncoder(mcfg)
        self.camera_feat_dim = self.online_encoder.feature_dim
        self.task_embedding = nn.Embedding(len(self.task_names), self.embed_dim)
        self.task_projection = nn.Linear(self.embed_dim, self.embed_dim)

        if self.use_proprio and self.proprio_proj:
            self.proprio_encoder = nn.Sequential(
                nn.Linear(self.state_dim, self.embed_dim),
                nn.LayerNorm(self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
            )
            self.proprio_feat_dim = self.embed_dim
        else:
            self.proprio_encoder = None
            self.proprio_feat_dim = self.state_dim

        self.latent_dim = self.num_cameras * self.camera_feat_dim
        self.action_mlp_input_dim = self.latent_dim + self.embed_dim + self.proprio_feat_dim
        self.future_feature_mlp_input_dim = self.latent_dim + self.embed_dim

        self.action_mlp, action_hidden_dim = _build_mlp(
            mcfg["action_mlp"]["hidden_dims"],
            self.action_mlp_input_dim,
            float(mcfg.get("action_dropout", 0.0)),
        )
        self.action_output_norm = nn.LayerNorm(action_hidden_dim)
        self.action_output = nn.Linear(action_hidden_dim, self.action_chunk_size * self.action_dim)

        # Kept for strict=True checkpoint compatibility; never executed at inference.
        bptt_cfg = mcfg.get("future_feature_bptt", {})
        self.future_rollout_steps = int(bptt_cfg.get("steps", 4))
        self.future_action_chunk_size = int(bptt_cfg.get("action_chunk_size", 4))
        self.future_action_projection = nn.Linear(
            self.future_action_chunk_size * self.action_dim, self.embed_dim
        )
        self.future_feature_mlp, future_hidden_dim = _build_mlp(
            mcfg["future_feature_mlp"]["hidden_dims"],
            self.future_feature_mlp_input_dim,
            float(mcfg.get("future_feature_dropout", 0.0)),
        )
        self.future_feature_output_norm = nn.LayerNorm(future_hidden_dim)
        self.future_feature_output = nn.Linear(future_hidden_dim, self.latent_dim)

        self.register_buffer("image_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device="cpu").view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor(IMAGENET_STD, dtype=torch.float32, device="cpu").view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("action_min", torch.zeros(self.action_dim, dtype=torch.float32))
        self.register_buffer("action_max", torch.ones(self.action_dim, dtype=torch.float32))
        if self.use_proprio:
            self.register_buffer("proprio_min", torch.zeros(self.state_dim, dtype=torch.float32))
            self.register_buffer("proprio_max", torch.ones(self.state_dim, dtype=torch.float32))

    def _apply(self, fn, recurse=True):
        names = ["image_mean", "image_std", "action_min", "action_max"]
        if self.use_proprio:
            names.extend(["proprio_min", "proprio_max"])
        fp32_buffers = {name: getattr(self, name) for name in names}
        super()._apply(fn, recurse)
        target_dev = self.action_output.weight.device
        for name, original in fp32_buffers.items():
            setattr(self, name, original.to(device=target_dev, dtype=torch.float32))
        return self

    def normalize_pixel_values(self, pixel_values):
        if pixel_values.dtype != torch.uint8:
            return pixel_values
        image = pixel_values.float().div_(255.0)
        image = (image - self.image_mean) / self.image_std
        return image.to(self.action_output.weight.dtype)

    def normalize_state(self, state):
        denom = (self.proprio_max - self.proprio_min).clamp_min(1e-6)
        return 2.0 * (state.float() - self.proprio_min) / denom - 1.0

    def denormalize_action(self, action, state=None):
        denom = (self.action_max - self.action_min).clamp_min(1e-6)
        phys = (action.float() + 1.0) * 0.5 * denom + self.action_min
        if self.action_mode == "delta_from_state":
            if state is None:
                raise ValueError("state is required when action_mode='delta_from_state'")
            anchor = state.float().view(phys.shape[0], 1, self.action_dim).to(phys.device)
            phys = phys + anchor
        return phys

    def encode(self, pixel_values):
        pixel_values = self.normalize_pixel_values(pixel_values)
        batch, cameras = pixel_values.shape[:2]
        features = self.online_encoder(pixel_values.flatten(0, 1))
        return features.reshape(batch, cameras * self.camera_feat_dim)

    def predict_action(self, features, state, task_ids):
        task_features = self.task_projection(self.task_embedding(task_ids))
        inputs = [features.flatten(1), task_features]
        if self.use_proprio:
            norm_state = self.normalize_state(state.flatten(1)).to(dtype=features.dtype)
            if self.proprio_encoder is not None:
                norm_state = self.proprio_encoder(norm_state)
            inputs.append(norm_state)
        mlp_input = torch.cat(inputs, dim=1)
        hidden = self.action_output_norm(self.action_mlp(mlp_input))
        return self.action_output(hidden).reshape(
            features.shape[0], self.action_chunk_size, self.action_dim
        )

    def predict_physical_actions(self, pixel_values, state, task_ids):
        features = self.encode(pixel_values)
        pred_norm = self.predict_action(features, state, task_ids)
        return self.denormalize_action(pred_norm, state=state)


def build_roll_jepa_model(model_config: dict) -> CNNBPTTPolicy:
    return CNNBPTTPolicy(model_config)
