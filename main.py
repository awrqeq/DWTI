from __future__ import annotations

import argparse
import os
import random
import time

import numpy as np
import yaml

from src.config import (
    ensure_dir,
    load_config,
    resolve_pca_stats_path,
    maybe_set_cuda_visible_devices,
    as_bool,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DWT frequency backdoor training (config-driven)")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/cifar10_resnet18_haar.yaml",
        help="配置文件路径 (YAML)",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help='可选：覆盖 config 的 experiment.cuda_visible_devices，例如 "0" 或 "1" 或 "0,1"',
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(cfg_device: str) -> torch.device:
    import torch

    if cfg_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg_device)


def main():
    args = parse_args()

    # 1) 配置 / 随机种子 / 设备
    cfg = load_config(args.config)
    if args.gpu is not None:
        cfg.setdefault("experiment", {})["cuda_visible_devices"] = args.gpu
    # 必须在 import torch 之前设置，否则可能导致 CUDA 初始化状态不一致
    maybe_set_cuda_visible_devices(cfg)

    import torch
    from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR

    from src.frequency import FrequencyParams, FrequencyStats
    from src.model import build_densenet121, build_resnet18, build_vit
    from src.poison_builder import build_dataloaders, build_datasets
    from src.trainer import create_optimizer, train_and_evaluate

    set_seed(cfg["experiment"]["seed"])
    device = resolve_device(cfg["experiment"]["device"])
    print(f"Using device: {device}")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.enabled = True

    dataset_name = cfg["data"]["name"].lower()
    model_name = cfg["model"].get("name", "resnet18").lower()

    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    exp_root = "experiments"
    exp_name = f"{dataset_name}_{model_name}_{timestamp}"
    exp_dir = os.path.join(exp_root, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg, f)

    # 频域统计路径
    pca_path = resolve_pca_stats_path(
        cfg,
        dataset_name=dataset_name,
        model_name=model_name,
    )
    ensure_dir(pca_path.parent)

    if pca_path.exists():
        stats = FrequencyStats.load(pca_path)
        print(f"Loaded DWT frequency stats from {pca_path}")
    else:
        raise FileNotFoundError(
            f"Stats {pca_path} not found. Have you run pca_stats.py?"
        )

    freq_params = FrequencyParams(
        stats=stats,
        dataset_name=dataset_name,
        wavelet=cfg["pca"].get("wavelet", "haar"),
        freq_repr=cfg.get("pca", {}).get("freq_repr", stats.freq_repr),
    )

    # 4) 构建数据集 + DataLoader
    poison_ratio = float(cfg["data"].get("marked_ratio", 0.0))
    enable_marked_test = poison_ratio > 0

    datasets_bundle = build_datasets(cfg, freq_params=freq_params, enable_marked_test=enable_marked_test)
    (
        clean_train_loader,
        clean_test_loader,
        marked_test_loader,
    ) = build_dataloaders(cfg, datasets_bundle)

    # 5) 构建模型
    num_classes = int(cfg["model"].get("num_classes", 10))
    img_size = int(cfg["data"].get("img_size", 32))

    if model_name == "resnet18":
        model = build_resnet18(num_classes=num_classes, img_size=img_size).to(device)
    elif model_name == "densenet121":
        model = build_densenet121(num_classes=num_classes, cifar_like=(img_size <= 64)).to(device)
    elif model_name in ("vit", "vit_b_16"):
        vit_cfg = cfg.get("model", {})
        patch_size = vit_cfg.get("patch_size", None)
        patch_size = int(patch_size) if patch_size is not None else None
        embed_dim = int(vit_cfg.get("embed_dim", 768))
        depth = int(vit_cfg.get("depth", 12))
        num_heads = int(vit_cfg.get("num_heads", 12))
        mlp_ratio = float(vit_cfg.get("mlp_ratio", 4.0))
        dropout = float(vit_cfg.get("dropout", 0.0))
        attention_dropout = float(vit_cfg.get("attention_dropout", 0.0))
        model = build_vit(
            num_classes=num_classes,
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attention_dropout=attention_dropout,
        ).to(device)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    # 6) 优化器 & 学习率调度器 (SGD + Cosine)
    train_cfg = cfg["train"]
    epochs = int(train_cfg.get("epochs", 100))

    optimizer = create_optimizer(
        model.parameters(),
        name=train_cfg.get("optimizer", "sgd"),
        lr=float(train_cfg.get("lr", 0.1)),
        weight_decay=float(train_cfg.get("weight_decay", 5e-4)),
        momentum=float(train_cfg.get("momentum", 0.9)),
    )

    scheduler_name = str(train_cfg.get("scheduler", "none")).lower()
    if scheduler_name == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=float(train_cfg.get("eta_min", 1e-4)),
        )
        print(f"Using CosineAnnealingLR: T_max={epochs}, eta_min={train_cfg.get('eta_min', 1e-4)}")
    elif scheduler_name in ("multistep", "multi_step", "multi-step"):
        milestones = train_cfg.get("milestones", [int(epochs * 0.5), int(epochs * 0.75)])
        if not isinstance(milestones, (list, tuple)) or not milestones:
            raise ValueError("train.milestones must be a non-empty list of epoch indices")
        milestones = [int(m) for m in milestones]
        gamma = float(train_cfg.get("gamma", 0.2))
        scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
        print(f"Using MultiStepLR: milestones={milestones}, gamma={gamma}")
    else:
        scheduler = None
        print("No LR scheduler is used (scheduler=none)")

    # 7) 日志 / ckpt 目录
    ensure_dir(cfg["log"]["ckpt_dir"])

    # 8) 训练 & 评估
    train_and_evaluate(
        model=model,
        clean_train_loader=clean_train_loader,
        clean_test_loader=clean_test_loader,
        marked_test_loader=marked_test_loader,
        target_class=int(cfg["data"]["target_class"]),
        optimizer=optimizer,
        device=device,
        epochs=epochs,
        scheduler=scheduler,
        use_amp=as_bool(train_cfg.get("amp", True), default=True),
        exp_dir=exp_dir,
        dataset_name=dataset_name,
        model_name=model_name,
    )


if __name__ == "__main__":
    main()
