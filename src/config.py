from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any, Dict


def as_bool(value: Any, default: bool = False) -> bool:
    """
    Robust bool parsing for YAML configs.
    Accepts bool/int/float and common string forms.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("1", "true", "ture", "yes", "y", "on"):
            return True
        if v in ("0", "false", "fasle", "no", "n", "off"):
            return False
    return default


def resolve_pca_stats_path(
    cfg: Dict[str, Any],
    *,
    dataset_name: str,
    model_name: str | None = None,
) -> Path:
    """
    根据配置生成 PCA 统计文件路径。
    DWT 不依赖 block_size，这里在文件名中编码数据集/模型/小波名。
    """
    pca_cfg = cfg.get("pca", {})
    wavelet = pca_cfg.get("wavelet", "haar")
    freq_repr = pca_cfg.get("freq_repr", "wavelet")
    raw_path = Path(pca_cfg.get("save_path", "./artifacts"))
    base_dir = raw_path if raw_path.suffix == "" else raw_path.parent

    parts = [dataset_name.lower()]
    if model_name:
        parts.append(model_name.lower())
    parts.append(freq_repr.lower())
    # 仅当显式设置 wpd_mode 时纳入文件名，避免影响既有 haar 实验
    if freq_repr.lower() == "wpd" and "wpd_mode" in pca_cfg:
        parts.append(str(pca_cfg.get("wpd_mode")).lower())
    parts.append(wavelet.lower())
    filename = "_".join(parts) + "_dwt_stats.pkl"
    return base_dir / filename


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def maybe_set_cuda_visible_devices(cfg: Dict[str, Any]) -> None:
    """
    支持在配置里指定 GPU：
      experiment.cuda_visible_devices: 例如 "0" / "1" / "0,1"
    该环境变量需要在 torch 初始化 CUDA 之前设置才会生效，因此在 main.py 里应尽早调用。
    """
    exp_cfg = cfg.get("experiment", {}) if isinstance(cfg, dict) else {}
    cuda_visible = exp_cfg.get("cuda_visible_devices", None)
    if cuda_visible is None:
        return
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_visible)


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)
