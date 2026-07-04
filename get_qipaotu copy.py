# '''
# Author: error: error: git config user.name & please set dead value or install git && error: git config user.email & please set dead value or install git & please set dead value or install git
# Date: 2026-03-28 11:52:33
# LastEditors: error: error: git config user.name & please set dead value or install git && error: git config user.email & please set dead value or install git & please set dead value or install git
# LastEditTime: 2026-03-28 11:52:41
# FilePath: \ultralytics-yolo11-20251122\get_qipaotu.py
# Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
# '''
# -*- coding: utf-8 -*-
import os
import inspect
import math

import matplotlib.pyplot as plt

try:
    from adjustText import adjust_text  # pyright: ignore[reportMissingImports]
except ImportError:
    adjust_text = None

from ultralytics import YOLO
from ultralytics.utils.torch_utils import model_info

# 必填：你的数据集配置文件
# data_yaml = r'dataset/data.yaml'  # 修改为你的数据yaml绝对或相对路径
data_yaml = r'/root/VisDrone/data.yaml'

# 必填：要对比的模型清单（名称, 权重路径）
weights_list = [
    # ("YOLOv5n", r'runs/train/v5n_300/weights/best.pt'),
    ("YOLOv5s", r'runs/train/v5s_300/weights/best.pt'),
    # ("YOLOv8n", r'runs/train/v8n_300/weights/best.pt'),
    # ("YOLOv8n_HPM", r'runs/train/v8n_FCM_300/weights/best.pt'),
    ("YOLOv8s", r'runs/train/v8s_300/weights/best.pt'),
    # ("YOLOv9m", r'runs/train/v9m_300/weights/best.pt'),
    # ("YOLOv10s", r'runs/train/v10s/weights/best.pt'),
    # ("YOLOv11n", r'runs/train/v11n_300/weights/best.pt'),
    ("YOLOv11s", r'runs/train/v11s_300/weights/best.pt'),
    ("YOLOv11s_HPM", r'runs/train/v11s_FCM_300/weights/best.pt'),
    # ("YOLOv11m", r'runs/train/v11m_300/weights/best.pt'),
    # ("YOLOv1n_HPM", r'runs/train/v11n_FCM_300/weights/best.pt'),
    # ("YOLOv12n", r'runs/train/v12n_300/weights/best.pt'),
    # ("YOLOv12n_HPM", r'runs/train/v12n_FCM_200/weights/best.pt'),
    ("YOLOv12s", r'runs/train/v12s_300/weights/best.pt'),
    # ("YOLOv13n", r'runs/train/v13n_300/weights/best.pt'),
    ("YOLOv13s", r'runs/train/v13s_300/weights/best.pt'),
]

# 可调：验证/绘图参数
imgsz = 640
batch = 16
device = 0  # 可设为'cpu'或0/1
use_flops_as_bubble = True  # True: 气泡大小=GFLOPs；False: 固定大小
bubble_k = 30  # 气泡缩放系数，按需要调大/调小

# 标签：adjustText 自动避让散点与其它文字（换 weights_list 也适用）；需 pip install adjustText
label_figsize = (10, 6)
# 略减小排斥半径，标签更易留在气泡附近，引导线更短
label_expand_points = (1.22, 1.52)
label_expand_text = (1.18, 1.48)
label_force_points = 0.45
label_force_text = 0.58
# 新版 adjustText：拉回初值附近的力，越大标签越靠近初始锚点（线更短）
label_force_pull = 0.12
# 新版 adjustText 用 iter_lim；旧版无此参数则忽略
label_iter_lim = 280
# 引导线：数据平面内最大长度（Param 与 AP50 混合尺度），超出则朝向文字方向截断
leader_len_x_frac = 0.48
leader_len_y_frac = 0.52
leader_len_pad_x = 0.18
leader_len_pad_y = 0.15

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


def _leader_endpoint(x0, y0, x1, y1, cap):
    """将 (x0,y0)→(x1,y1) 截断在长度 cap 内，cap 为数据坐标近似尺度。"""
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 1e-12 or L <= cap:
        return x1, y1
    s = cap / L
    return x0 + s * dx, y0 + s * dy


def _run_adjust_text(ax, texts, paramsM, ap50, sc):
    """兼容 adjustText 0.7x（expand_points）与 1.x（force_static / objects）。"""
    if adjust_text is None or not texts:
        return
    params = inspect.signature(adjust_text).parameters
    if "expand_points" in params:
        kw = dict(
            texts=texts,
            x=paramsM,
            y=ap50,
            ax=ax,
            expand_points=label_expand_points,
            expand_text=label_expand_text,
            force_points=label_force_points,
            force_text=label_force_text,
        )
        if "objects" in params:
            kw["objects"] = sc
        elif "add_objects" in params:
            kw["add_objects"] = [sc]
        adjust_text(**kw)
    elif "force_static" in params:
        ex = (
            max(label_expand_points[0], label_expand_text[0]),
            max(label_expand_points[1], label_expand_text[1]),
        )
        kw_new = dict(
            texts=texts,
            ax=ax,
            x=list(paramsM),
            y=list(ap50),
            target_x=list(paramsM),
            target_y=list(ap50),
            objects=sc,
            force_static=(label_force_points, label_force_points * 1.08),
            force_text=(label_force_text, label_force_text * 1.08),
            expand=ex,
            iter_lim=label_iter_lim,
            time_lim=None,
        )
        if "force_pull" in params:
            kw_new["force_pull"] = (label_force_pull, label_force_pull)
        adjust_text(**kw_new)
    else:
        adjust_text(texts, x=paramsM, y=ap50, ax=ax)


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
    if n < 1:
        print("[WARN] 无有效模型点，跳过绘图")
        return
    colors = [plt.cm.tab10(i % 10) for i in range(n)]

    plt.figure(figsize=label_figsize, dpi=150)
    ax = plt.gca()
    ax.set_axisbelow(True)
    sc = ax.scatter(
        paramsM,
        ap50,
        s=sizes,
        c=colors,
        alpha=0.75,
        edgecolors="k",
        linewidths=0.85,
        zorder=2,
    )

    span_x = max(paramsM) - min(paramsM) if n > 1 else 1.0
    span_y = max(ap50) - min(ap50) if n > 1 else 1.0
    texts = []
    for i, (x, y, name, c) in enumerate(zip(paramsM, ap50, names, colors)):
        ang = 2 * math.pi * i / max(n, 1)
        dx = 0.14 * span_x * math.cos(ang) + 0.03 * span_x * (i % 3)
        dy = 0.5 * span_y / max(n, 1) ** 0.45 + 0.32 * span_y * math.sin(ang) + 0.12 * span_y * (i % 4)
        t = ax.text(
            x + dx,
            y + dy,
            name,
            fontsize=9,
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=c, lw=1.1, alpha=0.93),
            zorder=6,
        )
        texts.append(t)

    mx, Mx = min(paramsM), max(paramsM)
    my, My = min(ap50), max(ap50)
    pad_x = 0.08 * span_x + 0.35
    pad_y = max(2.8, 0.16 * span_y + 1.2)
    ax.set_xlim(0, Mx + pad_x + 0.08 * (Mx - mx))
    ax.set_ylim(max(0, my - 2), min(100, My + pad_y))
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_xlabel("Number of Parameters (M)")
    ax.set_ylabel("AP50 (%)")

    if adjust_text is None:
        print("[WARN] 未安装 adjustText，标签可能重叠。请执行: pip install adjustText")

    _run_adjust_text(ax, texts, paramsM, ap50, sc)

    leader_cap = math.hypot(
        leader_len_x_frac * span_x + leader_len_pad_x,
        leader_len_y_frac * span_y + leader_len_pad_y,
    )
    for x, y, t, c in zip(paramsM, ap50, texts, colors):
        tx, ty = t.get_position()
        ex, ey = _leader_endpoint(x, y, tx, ty, leader_cap)
        ax.plot(
            [x, ex],
            [y, ey],
            color=c,
            lw=1.05,
            alpha=0.75,
            solid_capstyle="round",
            zorder=3,
        )

    ax.set_title(
        "Model Comparison: Params vs. AP50 (Bubble ~ FLOPs)" if use_flops_as_bubble else
        "Model Comparison: Params vs. AP50"
    )
    plt.tight_layout()
    #plt.savefig("runs/qipaotu/bubble.png", dpi=300, bbox_inches="tight")#路径"runs/bubble.png"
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
