from __future__ import annotations

import pywt
import torch
from typing import Tuple, Dict


def dwt_decompose(img: torch.Tensor, wavelet: str = "haar", level: int = 2) -> Tuple[tuple, ...]:
    """
    对单张 (C,H,W) 图像做二维离散小波分解，返回每个通道的系数结构。
    结构同 pywt.wavedec2: [LLn, (LHn, HLn, HHn), ..., (LH1, HL1, HH1)]。
    """
    assert img.dim() == 3, "expect (C,H,W)"
    coeffs = []
    for c in range(img.shape[0]):
        arr = img[c].cpu().numpy()
        coeff = pywt.wavedec2(arr, wavelet=wavelet, level=level)
        coeffs.append(coeff)
    return tuple(coeffs)


def extract_subbands(coeffs, bands: Tuple[str, ...]) -> torch.Tensor:
    """
    从 wavedec2 结果按指定子频带提取，顺序为“通道优先，再按 bands 顺序”。
    bands 示例:
      - 一级 LH/HL: ("LH1","HL1")
      - 二级 LH/HL: ("LH2","HL2")
    返回 shape: (C * len(bands), H_band, W_band)
    """
    out = []
    for c_coeff in coeffs:
        ll = c_coeff[0]
        details = c_coeff[1:]
        levels = len(details)
        band_map = {}
        for i, (lh, hl, hh) in enumerate(details, start=1):
            level = levels - i + 1
            band_map[f"LH{level}"] = lh
            band_map[f"HL{level}"] = hl
            band_map[f"HH{level}"] = hh
        for b in bands:
            if b not in band_map:
                raise ValueError(f"Band {b} not found in coeffs (available: {list(band_map.keys())})")
            out.append(torch.from_numpy(band_map[b]))
    if not out:
        return torch.empty(0)
    return torch.stack(out, dim=0)


def wpd_decompose(
    img: torch.Tensor, wavelet: str = "haar", level: int = 2, mode: str = "symmetric"
) -> Dict[str, torch.Tensor]:
    """
    对单通道 (1,H,W) 图像做二维小波包分解，返回最深层各节点的系数字典 {path: tensor}。
    """
    assert img.dim() == 3 and img.shape[0] == 1, "expect (1,H,W) single channel"
    arr = img[0].cpu().numpy()
    wp = pywt.WaveletPacket2D(data=arr, wavelet=wavelet, mode=mode, maxlevel=level)
    leaves = wp.get_level(level, order="natural")
    return {node.path: torch.from_numpy(node.data) for node in leaves}


def wpd_reconstruct(
    leaves: Dict[str, torch.Tensor],
    wavelet: str = "haar",
    level: int = 2,
    mode: str = "symmetric",
    target_shape: Tuple[int, int] | None = None,
) -> torch.Tensor:
    """
    根据给定的叶子节点系数字典重建单通道图像。
    """
    wp = pywt.WaveletPacket2D(data=None, wavelet=wavelet, mode=mode, maxlevel=level)
    for path, coeff in leaves.items():
        wp[path] = coeff.cpu().numpy()
    rec = wp.reconstruct(update=False)
    rec_t = torch.from_numpy(rec).unsqueeze(0).to(torch.float32)
    if target_shape is not None:
        H, W = target_shape
        rec_t = rec_t[..., :H, :W]
    return rec_t
