from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout2 = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        nn.init.kaiming_normal_(self.conv1.weight)
        nn.init.kaiming_normal_(self.conv2.weight)
        if self.downsample is not None:
            nn.init.kaiming_normal_(self.downsample.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout1(out)
        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout2(out)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNBranch(nn.Module):
    def __init__(self, in_channels: int = 1, filters: List[int] = None, kernel_size: int = 3, dilations: List[int] = None, dropout: float = 0.3):
        super().__init__()
        filters = filters or [64, 64, 128, 128]
        dilations = dilations or [1, 2, 4, 8]
        layers = []
        c_in = in_channels
        for c_out, d in zip(filters, dilations):
            layers.append(TemporalBlock(c_in, c_out, kernel_size, d, dropout))
            c_in = c_out
        self.network = nn.Sequential(*layers)
        self.out_dim = filters[-1]
        self.last_activations = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, 1, T]
        feature_map = self.network(x)
        self.last_activations = feature_map
        pooled = F.adaptive_avg_pool1d(feature_map, 1).squeeze(-1)
        return pooled, feature_map


class BiGRUBranch(nn.Module):
    def __init__(self, input_dim: int = 1, hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.out_dim = hidden_size * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, 1]
        out, _ = self.gru(x)
        return out.mean(dim=1)


class AdaptiveAttentionFusion(nn.Module):
    def __init__(self, tcn_dim: int, gru_dim: int, fusion_dim: int = 128):
        super().__init__()
        self.tcn_proj = nn.Linear(tcn_dim, fusion_dim)
        self.gru_proj = nn.Linear(gru_dim, fusion_dim)
        self.attn = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )
        self.last_alpha = None

    def forward(self, tcn_feat: torch.Tensor, gru_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t = self.tcn_proj(tcn_feat)
        g = self.gru_proj(gru_feat)
        alpha = self.attn(torch.cat([t, g], dim=1))
        fused = alpha * t + (1.0 - alpha) * g
        self.last_alpha = alpha
        return fused, alpha


class RhythmTCN_GRUAttNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        tcn_filters: List[int] = None,
        dilations: List[int] = None,
        kernel_size: int = 3,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        dense_units: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.tcn = TCNBranch(1, tcn_filters or [64, 64, 128, 128], kernel_size, dilations or [1, 2, 4, 8], dropout)
        self.bigru = BiGRUBranch(1, gru_hidden, gru_layers, dropout)
        self.fusion = AdaptiveAttentionFusion(self.tcn.out_dim, self.bigru.out_dim, dense_units)
        self.classifier = nn.Sequential(
            nn.Linear(dense_units, dense_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense_units, num_classes),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False, return_feature_map: bool = False):
        if x.ndim == 2:
            x_c = x.unsqueeze(1)      # [B, 1, T]
            x_r = x.unsqueeze(-1)     # [B, T, 1]
        elif x.ndim == 3 and x.shape[1] == 1:
            x_c = x
            x_r = x.squeeze(1).unsqueeze(-1)
        else:
            raise ValueError(f"Expected input [B,T] or [B,1,T], got {tuple(x.shape)}")
        tcn_feat, fmap = self.tcn(x_c)
        gru_feat = self.bigru(x_r)
        fused, alpha = self.fusion(tcn_feat, gru_feat)
        logits = self.classifier(fused)
        outputs = [logits]
        if return_attention:
            outputs.append(alpha)
        if return_feature_map:
            outputs.append(fmap)
        if len(outputs) == 1:
            return logits
        return tuple(outputs)


def build_model(config: dict, num_classes: int) -> RhythmTCN_GRUAttNet:
    mcfg = config.get("model", config)
    return RhythmTCN_GRUAttNet(
        num_classes=num_classes,
        tcn_filters=mcfg.get("tcn_filters", [64, 64, 128, 128]),
        dilations=mcfg.get("dilations", [1, 2, 4, 8]),
        kernel_size=mcfg.get("kernel_size", 3),
        gru_hidden=mcfg.get("gru_hidden", 128),
        gru_layers=mcfg.get("gru_layers", 2),
        dense_units=mcfg.get("dense_units", 128),
        dropout=mcfg.get("dropout", 0.3),
    )
