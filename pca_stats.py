from __future__ import annotations

import argparse
import torch

from src.config import load_config, resolve_pca_stats_path, ensure_dir
from src.datasets import build_pca_loader
from src.frequency import collect_vectors, build_pca_trigger, get_bands_for_dataset, compute_top_wpd_nodes
from src.config import as_bool


def parse_args():
    parser = argparse.ArgumentParser(description="Compute PCA stats for trigger (DWT/WPD)")
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--max-images", type=int, default=None, help="每类采样的最大图片数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    dataset_name = cfg["data"]["name"].lower()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 固定随机性：pca_stats 重算时使用给定种子，DataLoader 不打乱
    torch.manual_seed(args.seed)
    try:
        import numpy as np
        np.random.seed(args.seed)
    except ImportError:
        pass

    wavelet = cfg["pca"].get("wavelet", "haar")
    wpd_mode = cfg.get("pca", {}).get("wpd_mode", "symmetric")
    level = int(cfg.get("pca", {}).get("level", 1))
    override_bands = cfg.get("pca", {}).get("bands_override", None)
    wpd_nodes_override = cfg.get("pca", {}).get("wpd_nodes_override", None)
    target_class = int(cfg["data"].get("target_class", 0))
    tail_dim = cfg.get("pca", {}).get("tail_dim", 64)
    decomp = cfg.get("pca", {}).get("decomp", "wpd").lower()
    top_energy_nodes = int(cfg.get("pca", {}).get("top_energy_nodes", 1))
    exclude_lowpass = as_bool(cfg.get("pca", {}).get("exclude_lowpass_nodes", True), default=True)
    loader = build_pca_loader(cfg, shuffle=False)
    max_per_class = int(cfg["data"].get("pca_sample_images", 500))
    if args.max_images is not None:
        max_per_class = args.max_images

    raw_mean = None
    raw_std = None
    bands = None
    wpd_nodes = None
    if decomp == "wpd":
        if wpd_nodes_override:
            wpd_nodes = tuple(wpd_nodes_override)
            print(f"[WPD] using override nodes: {wpd_nodes}")
        else:
            wpd_nodes = compute_top_wpd_nodes(
                loader,
                wavelet=wavelet,
                level=level,
                top_k=top_energy_nodes,
                max_images=max_per_class,
                exclude_lowpass=exclude_lowpass,
                wpd_mode=wpd_mode,
            )
        print(f"[WPD] nodes={wpd_nodes}")
    else:
        bands = override_bands if override_bands else None
        if bands is None:
            bands = get_bands_for_dataset(dataset_name, level=level)

    vectors, labels = collect_vectors(
        loader,
        dataset_name=dataset_name,
        bands=bands,
        wavelet=wavelet,
        level=level,
        use_wpd=(decomp == "wpd"),
        wpd_nodes=wpd_nodes,
        wpd_mode=wpd_mode,
        max_images_per_class=max_per_class,
        device=device,
        seed=args.seed,
    )

    print(f"Collected vectors: {vectors.shape}, labels: {labels.shape}")

    method = cfg.get("pca", {}).get("method", "pca")
    stats = build_pca_trigger(
        vectors=vectors,
        labels=labels,
        target_class=target_class,
        tail_dim=tail_dim,
        seed=args.seed,
        dataset_name=dataset_name,
        wavelet=wavelet,
        bands=bands,
        wpd_nodes=wpd_nodes,
        wpd_mode=wpd_mode if decomp == "wpd" else None,
        level=level,
        freq_repr="wpd" if decomp == "wpd" else "wavelet",
        raw_mean=raw_mean,
        raw_std=raw_std,
    )

    pca_path = resolve_pca_stats_path(cfg, dataset_name=dataset_name, model_name=cfg["model"].get("name", "resnet18"))
    ensure_dir(pca_path.parent)
    stats.save(pca_path)
    print(f"Saved {method.upper()} stats to: {pca_path}")


if __name__ == "__main__":
    main()
