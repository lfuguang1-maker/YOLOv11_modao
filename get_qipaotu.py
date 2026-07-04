# r'''
# Author: error: error: git config user.name & please set dead value or install git && error: git config user.email & please set dead value or install git & please set dead value or install git
# Date: 2026-03-28 11:52:33
# LastEditors: error: error: git config user.name & please set dead value or install git && error: git config user.email & please set dead value or install git & please set dead value or install git
# LastEditTime: 2026-03-28 11:52:41
# FilePath: \ultralytics-yolo11-20251122\get_qipaotu.py
# Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
# '''
# -*- coding: utf-8 -*-
import os
import math
import matplotlib.pyplot as plt
try:
    from adjustText import adjust_text  # pyright: ignore[reportMissingImports]
except ImportError:
    adjust_text = None
from ultralytics import YOLO
from ultralytics.utils.torch_utils import model_info

# 必填：你的数据集配置文件
data_yaml = r'dataset/data.yaml'  # 修改为你的数据yaml绝对或相对路径

# 必填：要对比的模型清单（名称, 权重路径）
weights_list = [
    ("YOLOv5n", r'runs/train/v5n_300/weights/best.pt'),
    # 示例：("FBRT-YOLO-N(ours)", r'runs/train/expN/weights/best.pt'),
    # 示例：("FBRT-YOLO-M(ours)", r'runs/train/expM/weights/best.pt'),
]

# 可调：验证/绘图参数
imgsz = 640
batch = 16
device = 0  # 可设为'cpu'或0/1
use_flops_as_bubble = True  # True: 气泡大小=GFLOPs；False: 固定大小
bubble_k = 30  # 气泡缩放系数，按需要调大/调小
use_auto_label_adjust = True  # True: 使用adjustText自动避让标签

def safe_get_ap50(result):
    # Ultralytics 结果字典里AP50字段名（B 表示box）
    key = 'metrics/mAP50(B)'
    if hasattr(result, 'results_dict') and key in result.results_dict:
        v = float(result.results_dict[key])
        return v * 100.0  # 转为百分比
    # 兜底：有些版本可从 box.ap50 平均得到
    try:
        import numpy as np
        return float(np.mean(result.box.ap50)) * 100.0
    except Exception:
        return float('nan')

def collect_model_point(name, weight):
    # 1) 加载模型
    model = YOLO(weight)
    # 2) 模型复杂度信息（参数量、GFLOPs）
    n_l, n_p, n_g, flops = model_info(model.model)
    params_M = n_p / 1e6
    gflops = float(flops)  # 已是 GFLOPs
    # 3) 快速验证，取AP50
    result = model.val(
        data=data_yaml,
        imgsz=imgsz,
        batch=batch,
        device=device,
        split='val',
        verbose=False
    )
    ap50 = safe_get_ap50(result)
    print(f"[OK] {name}: Params={params_M:.2f}M, GFLOPs={gflops:.2f}, AP50={ap50:.2f}%")
    return dict(name=name, params_M=params_M, gflops=gflops, ap50=ap50)

def main():
    rows = []
    for name, w in weights_list:
        if not os.path.exists(w) and not os.path.isabs(w):
            # 允许用内置权重名，如'yolov8n.pt'；若是自训权重请给出存在的路径
            pass
        rows.append(collect_model_point(name, w))

    # 绘制气泡图
    names   = [r['name'] for r in rows]
    paramsM = [r['params_M'] for r in rows]
    ap50    = [r['ap50'] for r in rows]
    if use_flops_as_bubble:
        base = [max(0.1, r['gflops']) for r in rows]
    else:
        base = [1.0 for _ in rows]
    sizes = [max(10.0, bubble_k * b) for b in base]

    # 每个模型一种颜色（超过 10 个时在 tab10 上循环）
    n = len(paramsM)
    colors = [plt.cm.tab10(i % 10) for i in range(n)]

    plt.figure(figsize=(8, 5), dpi=150)
    sc = plt.scatter(
        paramsM, ap50, s=sizes, c=colors, alpha=0.75, edgecolors='k', linewidths=0.8
    )
    texts = []
    for x, y, n in zip(paramsM, ap50, names):
        # 使用 text（数据坐标系）+ adjustText，避免 FancyArrowPatch transform 警告
        t = plt.text(
            x, y, n,
            fontsize=8,
            ha='center',
            va='bottom',
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8)
        )
        texts.append(t)

    if use_auto_label_adjust and adjust_text is not None and len(texts) > 0:
        adjust_text(
            texts,
            x=paramsM,
            y=ap50,
            expand_points=(1.2, 1.4),
            expand_text=(1.2, 1.4),
            force_points=0.2,
            force_text=0.3
        )
        # 手动画引导线，避免 adjustText 内部 FancyArrowPatch transform 警告
        for x, y, t in zip(paramsM, ap50, texts):
            tx, ty = t.get_position()
            plt.plot([x, tx], [y, ty], color='gray', lw=0.8, alpha=0.9, zorder=1)
    elif use_auto_label_adjust and adjust_text is None:
        print("[WARN] adjustText 未安装，标签自动避让未启用。可执行: pip install adjustText")
    plt.xlabel("Number of Parameters (M)")
    plt.ylabel("AP50 (%)")
    if len(paramsM) > 0:
        xmin = 0
        xmax = max(paramsM) * 1.15
        plt.xlim(xmin, xmax)
        ymin = max(0, min(ap50) - 2)
        ymax = min(100, max(ap50) + 4)
        plt.ylim(ymin, ymax)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.title("Model Comparison: Params vs. AP50 (Bubble ~ FLOPs)" if use_flops_as_bubble else
              "Model Comparison: Params vs. AP50")
    plt.tight_layout()
    save_dir = "runs/qipaotu"
    os.makedirs(save_dir, exist_ok=True)
    idx = 1
    while os.path.exists(os.path.join(save_dir, f"bubble_{idx}.png")):
        idx += 1
    save_path = os.path.join(save_dir, f"bubble_{idx}.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[SAVE] 气泡图已保存: {save_path}")
    plt.show()

if __name__ == "__main__":
    main()