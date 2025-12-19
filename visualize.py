from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.config import load_config, resolve_pca_stats_path
from src.frequency import (
    FrequencyParams,
    FrequencyStats,
    DWTTagger,
    compute_psnr,
    compute_ssim,
    simulate_save_load,
    get_q_override_for_bands,
)
from src.datasets import _load_dataset

# 可选的 LPIPS 支持
try:
    import lpips  # type: ignore

    _LPIPS_AVAILABLE = True
except ImportError:
    lpips = None
    _LPIPS_AVAILABLE = False


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize DWT trigger residuals")
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--num-samples", type=int, default=4, help="可视化样本数")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/visualizations",
        help="保存可视化结果的目录 (默认: artifacts/visualizations)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="仅保存图像而不弹出窗口",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    dataset_name = cfg["data"]["name"].lower()
    wavelet = cfg["pca"].get("wavelet", "haar")

    pca_path = resolve_pca_stats_path(cfg, dataset_name=dataset_name, model_name=cfg["model"].get("name", "resnet18"))
    stats = FrequencyStats.load(pca_path)
    freq_params = FrequencyParams(stats=stats, dataset_name=dataset_name, wavelet=wavelet)
    tagger = DWTTagger(freq_params, beta=float(cfg["data"]["beta"]))
    q_override = get_q_override_for_bands(stats.bands)
    enable_simulate_save_load = bool(cfg.get("data", {}).get("simulate_save_load", True))

    train_images, train_labels, _, _, _ = _load_dataset(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = lpips.LPIPS(net="alex").to(lpips_device).eval() if _LPIPS_AVAILABLE else None

    samples = list(zip(train_images, train_labels))[: args.num_samples]

    rows = args.num_samples
    fig, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows))

    for i, (img, label) in enumerate(samples):
        orig = img.to(device)
        orig_cpu = orig.cpu()
        tagged = tagger.apply(orig).cpu()

        if enable_simulate_save_load:
            orig_eval = simulate_save_load(orig_cpu, cfg, q_override=q_override)
            tagged_eval = simulate_save_load(tagged, cfg, q_override=q_override)
        else:
            orig_eval = orig_cpu
            tagged_eval = tagged

        residual = (tagged_eval - orig_eval).abs()
        psnr = compute_psnr(tagged_eval, orig_eval)
        l2 = torch.norm((tagged_eval - orig_eval).flatten(), p=2).item()
        ssim = compute_ssim(tagged_eval, orig_eval)
        if lpips_model is not None:
            # LPIPS 期望输入范围 [-1,1]
            orig_lp = orig_eval.mul(2).sub(1).unsqueeze(0).to(lpips_device)
            tagged_lp = tagged_eval.mul(2).sub(1).unsqueeze(0).to(lpips_device)
            lpips_val = lpips_model(orig_lp, tagged_lp).item()
        else:
            lpips_val = None

        axes[i, 0].imshow(orig_eval.permute(1, 2, 0).cpu())
        axes[i, 0].set_title(f"Original{' (sim)' if enable_simulate_save_load else ''} | y={label}")
        axes[i, 0].axis("off")

        lpips_str = f"{lpips_val:.4f}" if lpips_val is not None else "N/A"
        axes[i, 1].imshow(tagged_eval.permute(1, 2, 0).cpu())
        axes[i, 1].set_title(
            f"Tagged{' (sim)' if enable_simulate_save_load else ''} | PSNR={psnr:.2f} | "
            f"SSIM={ssim:.4f} | LPIPS={lpips_str} | L2={l2:.4f}"
        )
        axes[i, 1].axis("off")

        residual_map = residual.mean(dim=0).cpu().numpy() * 20.0  # convert to grayscale heatmap
        axes[i, 2].imshow(residual_map, cmap="magma")
        axes[i, 2].set_title("Residual (mean abs *20)")
        axes[i, 2].axis("off")

    plt.tight_layout()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_stem = Path(args.config).stem
    output_path = output_dir / f"{config_stem}_samples{args.num_samples}_{timestamp}.png"
    fig.savefig(output_path, bbox_inches="tight", dpi=300)

    if not args.no_show:
        plt.show()

    print(f"Visualization saved to {output_path}")


if __name__ == "__main__":
    main()
