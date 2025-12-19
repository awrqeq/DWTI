from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
import pywt
import torch
import torch.nn.functional as F

from .dwt_utils import dwt_decompose, wpd_decompose, wpd_reconstruct
from .pca_utils import FrequencyStats, get_bands_for_dataset
from .color_utils import rgb_to_ycbcr, ycbcr_to_rgb


@dataclass
class FrequencyParams:
    stats: FrequencyStats
    dataset_name: str
    wavelet: str
    freq_repr: str = "wavelet"


def normalize_tensor(t: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (t - mean[:, None, None]) / std[:, None, None]


def denormalize_tensor(t: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return t * std[:, None, None] + mean[:, None, None]


def compute_psnr(x: torch.Tensor, y: torch.Tensor) -> float:
    mse = torch.mean((x - y) ** 2).item()
    if mse == 0:
        return float("inf")
    return 10 * np.log10(1.0 / mse)


def compute_ssim(x: torch.Tensor, y: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> float:
    """
    简单的 SSIM 计算（单张图像，C,H,W，值域[0,1]）。
    """
    assert x.shape == y.shape, "SSIM: shape mismatch"
    c, h, w = x.shape
    device = x.device

    # Gaussian window
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma * sigma))
    g = (g / g.sum()).unsqueeze(1)
    window_2d = (g @ g.t()).unsqueeze(0).unsqueeze(0)  # 1x1xKxK
    window = window_2d.expand(c, 1, window_size, window_size)

    padding = window_size // 2
    x_b = x.unsqueeze(0)
    y_b = y.unsqueeze(0)

    mu_x = F.conv2d(x_b, window, padding=padding, groups=c)
    mu_y = F.conv2d(y_b, window, padding=padding, groups=c)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x_b * x_b, window, padding=padding, groups=c) - mu_x2
    sigma_y2 = F.conv2d(y_b * y_b, window, padding=padding, groups=c) - mu_y2
    sigma_xy = F.conv2d(x_b * y_b, window, padding=padding, groups=c) - mu_xy

    C1 = 0.01 * 0.01
    C2 = 0.03 * 0.03

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / (
        (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2) + 1e-12
    )
    return ssim_map.mean().item()


class DWTTagger:
    """
    基于 DWT + PCA 最小方差方向的触发器。
    - 先对配置的子频带向量化并按频率标准差归一化
    - 沿 w 方向叠加 beta
    - 反归一化后重建图像
    """

    def __init__(self, params: FrequencyParams, beta: float):
        self.params = params
        self.beta = float(beta)
        self.w = torch.from_numpy(params.stats.w.astype(np.float64))
        self.freq_std = torch.from_numpy(params.stats.freq_std.astype(np.float64))
        self.mu = torch.from_numpy(params.stats.mu.astype(np.float64))
        self.level = getattr(params.stats, "level", 1)
        self.bands = params.stats.bands or get_bands_for_dataset(params.dataset_name, level=self.level)
        self.wpd_nodes = params.stats.wpd_nodes
        self.wpd_mode = params.stats.wpd_mode or "symmetric"
        self.wavelet = params.wavelet
        self.components = None

    def _vectorize_channel(self, c_coeff: Tuple) -> Tuple[torch.Tensor, List[Tuple[str, torch.Tensor]]]:
        # pywt.wavedec2 结构: [LLn, (LHn, HLn, HHn), ..., (LH1, HL1, HH1)]
        band_map = {}
        ll = c_coeff[0]
        details = c_coeff[1:]
        # details 顺序: 从最高层到最低层
        levels = len(details)
        for i, (lh, hl, hh) in enumerate(details, start=1):
            level = levels - i + 1  # 最高层对应 level=n
            band_map[f"LH{level}"] = torch.from_numpy(lh)
            band_map[f"HL{level}"] = torch.from_numpy(hl)
            band_map[f"HH{level}"] = torch.from_numpy(hh)

        slices = []
        flats = []
        for b in self.bands:
            if b not in band_map:
                raise ValueError(f"Band {b} not found. Available: {list(band_map.keys())}")
            sb = band_map[b].to(torch.float64)
            slices.append((b, sb))
            flats.append(sb.reshape(-1))
        return torch.cat(flats, dim=0), slices

    def _reshape_back(self, vector: torch.Tensor, slices: List[Tuple[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        out = {}
        offset = 0
        for name, sb in slices:
            size = sb.numel()
            out[name] = vector[offset : offset + size].reshape(sb.shape)
            offset += size
        return out

    def apply(self, img: torch.Tensor) -> torch.Tensor:
        """
        对单张 [0,1] 图像在配置的子频带上叠加固定方向。
        """
        img = torch.clamp(img, 0.0, 1.0).to(torch.float32)
        ycbcr = rgb_to_ycbcr(img)
        y_channel = ycbcr[0:1]
        use_wpd = (self.params.freq_repr == "wpd") or (self.wpd_nodes is not None)

        if use_wpd:
            if not self.wpd_nodes:
                raise ValueError("wpd_nodes is required for WPD trigger application.")
            coeffs = wpd_decompose(y_channel, wavelet=self.wavelet, level=self.level, mode=self.wpd_mode)
            shapes = []
            flats = []
            for node in self.wpd_nodes:
                if node not in coeffs:
                    raise ValueError(f"WPD node {node} not found. Available: {list(coeffs.keys())}")
                c = coeffs[node]
                shapes.append((node, c.shape))
                flats.append(c.reshape(-1))
            vector = torch.cat(flats, dim=0).to(torch.float64)
            if vector.numel() != self.w.numel():
                raise ValueError("Vector length mismatch, please重建 PCA stats.")
            vector_new = vector + self.beta * self.w.to(vector.device)

            # 先用原系数填充所有叶子，再替换选中的节点，避免其他子带丢失信息
            new_leaves = {k: v.clone() for k, v in coeffs.items()}
            offset = 0
            for node, shape in shapes:
                size = int(torch.tensor(shape).prod().item())
                slice_v = vector_new[offset : offset + size].reshape(shape)
                offset += size
                new_leaves[node] = slice_v
            rec_y = wpd_reconstruct(
                new_leaves,
                wavelet=self.wavelet,
                level=self.level,
                mode=self.wpd_mode,
                target_shape=(y_channel.shape[1], y_channel.shape[2]),
            ).to(torch.float32)
        else:
            coeffs = dwt_decompose(y_channel, wavelet=self.wavelet, level=self.level)

            per_channel_vectors = []
            per_channel_slices = []
            for c_coeff in coeffs:
                vec, slices = self._vectorize_channel(c_coeff)
                per_channel_vectors.append(vec)
                per_channel_slices.append(slices)

            vector = torch.cat(per_channel_vectors, dim=0).to(torch.float64)
            if vector.numel() != self.w.numel():
                raise ValueError("Vector length mismatch, please重建 PCA stats.")

            vector_new = vector + self.beta * self.w.to(vector.device)

            # 逐通道拆分回去
            rebuilt_coeffs = []
            offset = 0
            for c_idx, slices in enumerate(per_channel_slices):
                size = sum(s[1].numel() for s in slices)
                v_slice = vector_new[offset : offset + size]
                offset += size
                band_map = self._reshape_back(v_slice, slices)

                coeff_list = list(coeffs[c_idx])
                ll_top = coeff_list[0]
                details = list(coeff_list[1:])
                levels = len(details)
                new_details = []
                for i, (lh_np, hl_np, hh_np) in enumerate(details, start=1):
                    level = levels - i + 1
                    lh = torch.from_numpy(lh_np)
                    hl = torch.from_numpy(hl_np)
                    hh = torch.from_numpy(hh_np)
                    if f"LH{level}" in band_map:
                        lh = band_map[f"LH{level}"]
                    if f"HL{level}" in band_map:
                        hl = band_map[f"HL{level}"]
                    if f"HH{level}" in band_map:
                        hh = band_map[f"HH{level}"]
                    new_details.append(
                        (
                            lh.cpu().numpy() if isinstance(lh, torch.Tensor) else lh,
                            hl.cpu().numpy() if isinstance(hl, torch.Tensor) else hl,
                            hh.cpu().numpy() if isinstance(hh, torch.Tensor) else hh,
                        )
                    )

                rebuilt_coeffs.append(tuple([ll_top] + new_details))

            rec_channels = []
            for c_coeff in rebuilt_coeffs:
                rec = pywt.waverec2(c_coeff, wavelet=self.wavelet)
                rec_channels.append(torch.from_numpy(rec).to(torch.float32))
            rec_y = rec_channels[0]
        ycbcr = ycbcr.clone()
        ycbcr[0] = rec_y
        rec_rgb = ycbcr_to_rgb(ycbcr)
        return torch.clamp(rec_rgb, 0.0, 1.0)
