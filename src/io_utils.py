from __future__ import annotations

import io
from typing import Any, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image, to_tensor


def _get_cfg_value(cfg: Any, key: str, default: Any = None) -> Any:
    if hasattr(cfg, key):
        return getattr(cfg, key)
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return default


def _flatten_zigzag(table: np.ndarray) -> list[int]:
    order = []
    bs = table.shape[0]
    for s in range(2 * bs - 1):
        if s % 2 == 0:
            r = min(s, bs - 1)
            c = s - r
            while r >= 0 and c < bs:
                order.append((r, c))
                r -= 1
                c += 1
        else:
            c = min(s, bs - 1)
            r = s - c
            while c >= 0 and r < bs:
                order.append((r, c))
                r += 1
                c -= 1
    return [int(table[u, v]) for (u, v) in order]


def simulate_save_load(img: torch.Tensor, cfg: Any, q_override: Sequence[Tuple[int, int]] | None = None) -> torch.Tensor:
    """
    模拟保存/读取:
    - uint8/ppm: 直接量化到 8bit
    - jpeg: 将对应频率的位置量化表设为 1，再保存/读取
    """
    data_cfg = _get_cfg_value(cfg, "data", cfg)
    image_format = _get_cfg_value(data_cfg, "image_format", None)
    if image_format is None:
        raise ValueError("image_format must be specified")

    if image_format in ["uint8", "ppm"]:
        # 对 ppm 不做压缩模拟；uint8 保持简单量化
        if image_format == "ppm":
            return img
        img_uint8 = (img * 255).round().clamp(0, 255).to(torch.uint8)
        return img_uint8.float() / 255.0

    if image_format == "jpeg":
        quality = int(_get_cfg_value(data_cfg, "jpeg_quality", 95))
        qy_base = np.array(
            [
                [16, 11, 10, 16, 24, 40, 51, 61],
                [12, 12, 14, 19, 26, 58, 60, 55],
                [14, 13, 16, 24, 40, 57, 69, 56],
                [14, 17, 22, 29, 51, 87, 80, 62],
                [18, 22, 37, 56, 68, 109, 103, 77],
                [24, 35, 55, 64, 81, 104, 113, 92],
                [49, 64, 78, 87, 103, 121, 120, 101],
                [72, 92, 95, 98, 112, 100, 103, 99],
            ],
            dtype=np.float64,
        )
        qc_base = np.array(
            [
                [17, 18, 24, 47, 99, 99, 99, 99],
                [18, 21, 26, 66, 99, 99, 99, 99],
                [24, 26, 56, 99, 99, 99, 99, 99],
                [47, 66, 99, 99, 99, 99, 99, 99],
                [99, 99, 99, 99, 99, 99, 99, 99],
                [99, 99, 99, 99, 99, 99, 99, 99],
                [99, 99, 99, 99, 99, 99, 99, 99],
                [99, 99, 99, 99, 99, 99, 99, 99],
            ],
            dtype=np.float64,
        )
        qy_custom = qy_base.copy()
        if q_override:
            for u, v in q_override:
                if u < qy_custom.shape[0] and v < qy_custom.shape[1]:
                    qy_custom[u, v] = 1

        qy_flat = _flatten_zigzag(qy_custom)
        qc_flat = _flatten_zigzag(qc_base)
        pil = to_pil_image(img)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", qtables=[qy_flat, qc_flat], subsampling=0, quality=quality)
        buf.seek(0)
        return to_tensor(Image.open(buf))

    raise ValueError(f"Unknown image_format: {image_format}")


def get_q_override_for_bands(bands: Sequence[str]) -> list[Tuple[int, int]]:
    """
    将指定的 DWT 子频带近似映射到 JPEG 8x8 量化表坐标，返回需要置 1 的 (u,v) 列表。
    近似规则（经验）:
      HL1 -> (0,1), LH1 -> (1,0)
      HL2 -> (0,2), LH2 -> (2,0)
    """
    mapping = {
        "HL1": (0, 1),
        "LH1": (1, 0),
        "HL2": (0, 2),
        "LH2": (2, 0),
    }
    out = []
    for b in bands:
        if b in mapping:
            out.append(mapping[b])
    return out
