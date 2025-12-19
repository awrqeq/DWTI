from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dwt_utils import dwt_decompose, extract_subbands, wpd_decompose
from .color_utils import rgb_to_ycbcr


@dataclass
class FrequencyStats:
    mu: np.ndarray
    cov: np.ndarray
    eigvals: np.ndarray
    eigvecs: np.ndarray
    w: np.ndarray
    freq_std: np.ndarray
    dataset_name: str
    vector_length: int
    k_tail: int
    tail_range: Tuple[int, int] | None
    wavelet: str
    bands: Tuple[str, ...]
    wpd_nodes: Tuple[str, ...] | None
    wpd_mode: str | None
    level: int = 1
    freq_repr: str = "wavelet"

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mu": self.mu,
            "cov": self.cov,
            "eigvals": self.eigvals,
            "eigvecs": self.eigvecs,
            "w": self.w,
            "freq_std": self.freq_std,
            "dataset_name": self.dataset_name,
            "vector_length": self.vector_length,
            "k_tail": self.k_tail,
            "tail_range": self.tail_range,
            "wavelet": self.wavelet,
            "bands": self.bands,
            "wpd_nodes": self.wpd_nodes,
            "wpd_mode": self.wpd_mode,
            "level": self.level,
            "freq_repr": self.freq_repr,
        }
        with path.open("wb") as f:
            pickle.dump(payload, f)

    @staticmethod
    def load(path: str | Path) -> "FrequencyStats":
        with Path(path).open("rb") as f:
            data = pickle.load(f)
        return FrequencyStats(
            mu=data["mu"],
            cov=data["cov"],
            eigvals=data["eigvals"],
            eigvecs=data["eigvecs"],
            w=data["w"],
            freq_std=data.get("freq_std", np.ones_like(data["w"])),
            dataset_name=data.get("dataset_name", "cifar10"),
            vector_length=int(data.get("vector_length", len(data["w"]))),
            k_tail=int(data.get("k_tail", 4)),
            tail_range=tuple(data["tail_range"]) if "tail_range" in data else None,
            wavelet=data.get("wavelet", "haar"),
            bands=tuple(data.get("bands", ("LH1", "HL1"))),
            wpd_nodes=tuple(data.get("wpd_nodes")) if data.get("wpd_nodes") is not None else None,
            wpd_mode=data.get("wpd_mode", None),
            level=int(data.get("level", _infer_level_from_bands(data.get("bands")))),
            freq_repr=data.get("freq_repr", "wavelet"),
        )


def _infer_level_from_bands(bands_data) -> int:
    if bands_data is None:
        return 1
    bands = tuple(bands_data)
    for b in bands:
        if "2" in str(b):
            return 2
    return 1


def get_bands_for_dataset(name: str, level: int | None = None, override: Tuple[str, ...] | None = None) -> Tuple[str, ...]:
    if override is not None:
        return tuple(override)
    if level is None:
        level = 1
    name = name.lower()
    if name in ("cifar10", "gtsrb"):
        return ("LH1", "HL1") if level == 1 else ("LH2", "HL2")
    if name == "imagenette":
        return ("LH2", "HL2")
    raise ValueError(f"Unsupported dataset for bands: {name}")


def compute_top_wpd_nodes(
    loader: DataLoader,
    wavelet: str,
    level: int,
    top_k: int = 1,
    max_images: int | None = None,
    exclude_lowpass: bool = True,
    wpd_mode: str = "symmetric",
) -> Tuple[str, ...]:
    """
    统计最深层 WPD 节点能量，返回平均能量最高的 top_k 节点路径（从大到小排序）。
    """
    energy_sum: dict[str, float] = {}
    count = 0
    for images, _ in loader:
        for img in images:
            y_only = rgb_to_ycbcr(img)[0:1]
            coeffs = wpd_decompose(y_only, wavelet=wavelet, level=level, mode=wpd_mode)
            for path, coeff in coeffs.items():
                if exclude_lowpass and path == "a" * level:
                    continue
                e = float((coeff.float() ** 2).mean().item())
                energy_sum[path] = energy_sum.get(path, 0.0) + e
            count += 1
            if max_images is not None and count >= max_images:
                break
        if max_images is not None and count >= max_images:
            break
    if count == 0:
        return tuple()
    energy_avg = {k: v / count for k, v in energy_sum.items()}
    sorted_nodes = sorted(energy_avg.items(), key=lambda kv: kv[1], reverse=True)
    top_nodes = [p for p, _ in sorted_nodes[:top_k]]
    return tuple(top_nodes)


def collect_vectors(
    loader: DataLoader,
    dataset_name: str,
    bands: Tuple[str, ...] | None = None,
    wavelet: str = "haar",
    level: int = 1,
    use_wpd: bool = False,
    wpd_nodes: Tuple[str, ...] | None = None,
    wpd_mode: str = "symmetric",
    max_images_per_class: int = 2000,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    device = torch.device(device)

    class_to_count = {}
    if hasattr(loader.dataset, "classes"):
        class_to_count = {i: 0 for i in range(len(loader.dataset.classes))}

    collected: List[torch.Tensor] = []
    labels_out: List[int] = []
    total_expected = max_images_per_class * max(1, len(class_to_count) or 10)
    desc = "Collecting WPD vectors" if use_wpd else "Collecting DWT vectors"
    with tqdm(desc=desc, total=total_expected) as pbar:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.tolist()
            for img, y in zip(images, labels):
                if y not in class_to_count:
                    class_to_count[y] = 0
                if class_to_count[y] >= max_images_per_class:
                    continue
                y_only = rgb_to_ycbcr(img)[0:1]
                if use_wpd:
                    if wpd_nodes is None:
                        raise ValueError("wpd_nodes must be provided when use_wpd=True")
                    coeffs = wpd_decompose(y_only, wavelet=wavelet, level=level, mode=wpd_mode)
                    flats = []
                    for node in wpd_nodes:
                        if node not in coeffs:
                            raise ValueError(f"WPD node {node} not found (available: {list(coeffs.keys())})")
                        flats.append(coeffs[node].reshape(-1))
                    flat = torch.cat(flats, dim=0)
                else:
                    if bands is None:
                        raise ValueError("bands must be provided for wavelet collection")
                    coeffs = dwt_decompose(y_only, wavelet=wavelet, level=level)
                    subbands = extract_subbands(coeffs, bands=bands)
                    flat = subbands.reshape(-1)
                collected.append(flat.cpu())
                labels_out.append(int(y))
                class_to_count[y] += 1
                pbar.update(1)
                if all(v >= max_images_per_class for v in class_to_count.values()):
                    vectors = torch.stack(collected, dim=0)
                    return vectors.double().numpy(), np.array(labels_out, dtype=np.int64)
    if not collected:
        return np.empty((0, 0), dtype=np.float64), np.array([], dtype=np.int64)
    vectors = torch.stack(collected, dim=0)
    return vectors.double().numpy(), np.array(labels_out, dtype=np.int64)


def build_pca_trigger(
    vectors: np.ndarray,
    labels: np.ndarray,
    target_class: int,
    tail_dim: int = 64,
    seed: int = 42,
    dataset_name: str = "cifar10",
    wavelet: str = "haar",
    bands: Tuple[str, ...] | None = None,
    wpd_nodes: Tuple[str, ...] | None = None,
    wpd_mode: str | None = None,
    level: int = 1,
    freq_repr: str = "wavelet",
    raw_mean: np.ndarray | None = None,
    raw_std: np.ndarray | None = None,
) -> FrequencyStats:
    """
    1) 仅做去中心化（不再除以标准差）
    2) 在非目标类的协方差尾部子空间里做“反向 LDA”，找到最不具区分性的方向
    3) 支持 tail_dim 为整数或区间 [start, end)，决定使用哪段低方差子空间
    """
    # 只去中心化，不做逐维标准差归一化
    mu_norm = np.mean(vectors, axis=0)
    centered = vectors - mu_norm
    cov = (centered.T @ centered) / centered.shape[0]
    eigvals, eigvecs = np.linalg.eigh(cov)

    # 处理 tail_dim 参数：可以是 int（取 [0, K)）或区间 [start, end)
    if isinstance(tail_dim, (list, tuple)) and len(tail_dim) >= 2:
        tail_start = int(tail_dim[0])
        tail_end = int(tail_dim[1])
    else:
        tail_start = 0
        tail_end = int(tail_dim)

    w = compute_non_target_tail_reverse_lda_direction(
        freq_feats=vectors,
        labels=labels,
        target_class=target_class,
        tail_start=tail_start,
        tail_end=tail_end,
        eps=1e-5,
    )

    if bands is None and freq_repr == "wavelet":
        bands = get_bands_for_dataset(dataset_name, level=level)

    k_tail = max(1, int(tail_end - tail_start))
    stats = FrequencyStats(
        mu=mu_norm if raw_mean is None else raw_mean,
        cov=cov,
        eigvals=eigvals,
        eigvecs=eigvecs,
        w=w,
        freq_std=np.ones_like(w) if raw_std is None else raw_std,
        dataset_name=dataset_name,
        vector_length=int(vectors.shape[1]),
        k_tail=k_tail,
        tail_range=(tail_start, tail_end),
        wavelet=wavelet,
        bands=bands if bands is not None else (),
        wpd_nodes=wpd_nodes,
        wpd_mode=wpd_mode,
        level=int(level),
        freq_repr=freq_repr,
    )
    return stats


def compute_non_target_tail_reverse_lda_direction(
    freq_feats: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    target_class: int,
    num_tail: int = 64,
    tail_start: int = 0,
    tail_end: int | None = None,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    在非目标类样本上：
      1) 取协方差尾部子空间（支持指定排名区间）
      2) 在尾部子空间内做“反向 LDA”，找到最不区分非目标类的方向
    返回单位向量 (d_s,)
    """
    if not torch.is_tensor(freq_feats):
        X = torch.from_numpy(freq_feats)
    else:
        X = freq_feats
    if not torch.is_tensor(labels):
        y_all = torch.from_numpy(labels)
    else:
        y_all = labels

    X = X.to(torch.float64)
    y_all = y_all.to(torch.long)
    device = X.device

    mask_nt = y_all != int(target_class)
    X_nt = X[mask_nt]
    y_nt = y_all[mask_nt]
    if X_nt.numel() == 0:
        raise ValueError("No non-target samples found for tail reverse LDA.")
    N_nt, d_s = X_nt.shape
    mu = X_nt.mean(dim=0, keepdim=True)
    Z = X_nt - mu
    Sigma_nt = (Z.T @ Z) / float(N_nt)

    eigvals, eigvecs = torch.linalg.eigh(Sigma_nt)
    # 选择尾部子空间的区间 [tail_start, tail_end)
    tail_start = max(0, int(tail_start))
    if tail_end is None:
        tail_end = tail_start + int(num_tail)
    tail_end = min(int(tail_end), d_s)
    if tail_end <= tail_start:
        tail_end = min(d_s, tail_start + 1)

    U_tail = eigvecs[:, tail_start:tail_end]  # smallest eigenvalues first
    K0 = U_tail.shape[1]
    Z_tail = Z @ U_tail  # (N_nt, K0)

    classes_nt = torch.unique(y_nt)
    S_b = torch.zeros(K0, K0, device=device, dtype=torch.float64)
    S_w = torch.zeros(K0, K0, device=device, dtype=torch.float64)
    N_nt_f = float(N_nt)

    for c in classes_nt:
        idx = y_nt == c
        Z_c = Z_tail[idx]
        n_c = Z_c.shape[0]
        if n_c == 0:
            continue
        p_c = float(n_c) / N_nt_f
        m_c = Z_c.mean(dim=0, keepdim=True)
        Zc_centered = Z_c - m_c
        cov_c = (Zc_centered.T @ Zc_centered) / float(n_c)
        S_b += p_c * (m_c.T @ m_c)
        S_w += p_c * cov_c

    S_w = S_w + eps * torch.eye(K0, device=device, dtype=torch.float64)
    eigvals_w, eigvecs_w = torch.linalg.eigh(S_w)
    eigvals_w = torch.clamp(eigvals_w, min=eps)
    D_inv_sqrt = torch.diag(1.0 / torch.sqrt(eigvals_w))
    S_w_inv_sqrt = eigvecs_w @ D_inv_sqrt @ eigvecs_w.T

    S_b_whitened = S_w_inv_sqrt @ S_b @ S_w_inv_sqrt.T
    eigvals_b, eigvecs_b = torch.linalg.eigh(S_b_whitened)
    v0 = eigvecs_b[:, 0]
    q = S_w_inv_sqrt.T @ v0
    q = q / (q.norm() + 1e-12)

    v = U_tail @ q
    v = v / (v.norm() + 1e-12)
    return v.cpu().numpy()
