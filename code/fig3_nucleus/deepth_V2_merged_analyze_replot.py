import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import glob
import gc
import json
import numpy as np
import pandas as pd
import tifffile as tiff

import matplotlib
try:
    matplotlib.use("Qt5Agg")
except Exception:
    pass
import matplotlib.pyplot as plt
from matplotlib.widgets import PolygonSelector
from matplotlib.patches import Circle
from matplotlib.path import Path

from cellpose import models
from skimage import measure, exposure, filters
from skimage.segmentation import find_boundaries
from scipy import ndimage as ndi


# ================= 配置区域 =================
DATA_DIR = r"T:\thirst\vim_YAP\20260125"
# DATA_DIR = r"T:\thirst\vim_YAP\20260213"
TAG_405 = "_ch00"   # DAPI

GPU_USE = True

# ---- 标定：确认的像素尺寸 ----
PIXEL_SIZE_UM = 0.18  # um/px (X、Y一致)

# ---- 分层 bins（单位：µm）----
DIST_BINS_UM = [0, 20, 60, 100, 140, 180, 220, 260, 300, 340, 380]
EDGE_RASTER_WIDTH_PX = 3

# nuclei 预处理
PREPROCESS_METHOD = "combined"
PREPROCESS_KWARGS = {
    "sigma": 1.0,
    "gamma": 0.6,
    "clip_limit": 0.02,
    "clahe_kernel": (127, 127),
    "background_percentile": 40,
}

# Cellpose 参数
NUC_PARAMS = {
    "diameter": 30,
    "flow_threshold": 0.8,
    "cellprob_threshold": 0.0,
    "min_size": 15,
    "channels": [0, 0],
}

TARGET_LIST = [
    "hyper-1", "hyper-2", "hyper-3", "hyper-4",
    "iso-1", "iso-2", "iso-3", "iso-4",
]

RESULT_DIR = os.path.join(DATA_DIR, "analysis_results_integrated_deep_um_cache_final")
os.makedirs(RESULT_DIR, exist_ok=True)
# ===========================================================


# ================= 交互选择器 =================
class MultiROISelector:
    """多 ROI 多边形（ROI需要闭合）"""
    def __init__(self, ax):
        self.ax = ax
        self.rois = []

        self.line_props = dict(color="white", linewidth=2, linestyle="--")
        self.marker_props = dict(marker="o", markersize=5,
                                 markerfacecolor="white", markeredgecolor="white")

        try:
            self.selector = PolygonSelector(
                ax, self.onselect, useblit=True,
                props=self.line_props, handle_props=self.marker_props
            )
        except TypeError:
            try:
                self.selector = PolygonSelector(
                    ax, self.onselect, useblit=True,
                    lineprops=self.line_props, markerprops=self.marker_props
                )
            except TypeError:
                self.selector = PolygonSelector(ax, self.onselect, useblit=True)

        print("\n=== ROI 操作指南 ===")
        print("  1) 左键点击: 添加顶点")
        print("  2) 右键点击: 删除上一个顶点")
        print("  3) Enter: 保存当前 ROI")
        print("  4) Esc 或 关闭窗口: 完成 ROI 选择")

        self.ax.figure.canvas.mpl_connect("key_press_event", self.on_key)

    def onselect(self, verts):
        self.current_verts = verts

    def on_key(self, event):
        if event.key == "enter":
            if hasattr(self, "current_verts") and len(self.current_verts) > 2:
                self.rois.append(np.array(self.current_verts))
                roi_id = len(self.rois)
                print(f"  >>> 已保存第 {roi_id} 个 ROI")

                # 画一个静态补丁，避免虚线叠加变粗
                poly_patch = plt.Polygon(self.current_verts, fill=None,
                                         edgecolor="white", linewidth=2, linestyle="--")
                self.ax.add_patch(poly_patch)

                x0, y0 = self.current_verts[0]
                self.ax.text(
                    x0, y0, str(roi_id),
                    color="red", fontsize=14, fontweight="bold",
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none")
                )
                
                # 隐藏前一个 interactive selector，并断开事件
                self.selector.set_visible(False)
                self.selector.disconnect_events()
                
                self.ax.figure.canvas.draw()

                try:
                    self.selector = PolygonSelector(
                        self.ax, self.onselect, useblit=True,
                        props=self.line_props, handle_props=self.marker_props
                    )
                except TypeError:
                    try:
                        self.selector = PolygonSelector(
                            self.ax, self.onselect, useblit=True,
                            lineprops=self.line_props, markerprops=self.marker_props
                        )
                    except TypeError:
                        self.selector = PolygonSelector(self.ax, self.onselect, useblit=True)


class MultiPolylineClickSelector:
    """
    点点点画折线（不需要闭合）
    """
    def __init__(self, ax):
        self.ax = ax
        self.lines = []
        self._pts = []
        self._temp_line, = ax.plot([], [], color="deepskyblue", linewidth=1.5)
        self._temp_scatter = ax.scatter([], [], s=15, c="deepskyblue")

        print("\n=== 边界线操作指南（点点点，不闭合） ===")
        print("  左键点击：加点")
        print("  右键点击：删除最后一个点")
        print("  Enter：保存当前折线")
        print("  Esc 或 关闭窗口：完成")

        ax.figure.canvas.mpl_connect("button_press_event", self._on_click)
        ax.figure.canvas.mpl_connect("key_press_event", self._on_key)

    def _redraw_temp(self):
        if len(self._pts) == 0:
            self._temp_line.set_data([], [])
            self._temp_scatter.set_offsets(np.zeros((0, 2)))
        else:
            pts = np.array(self._pts, dtype=float)
            self._temp_line.set_data(pts[:, 0], pts[:, 1])
            self._temp_scatter.set_offsets(pts[:, :2])
        self.ax.figure.canvas.draw_idle()

    def _on_click(self, event):
        if event.inaxes != self.ax:
            return
        if event.button == 1:
            self._pts.append((event.xdata, event.ydata))
            self._redraw_temp()
        elif event.button == 3:
            if len(self._pts) > 0:
                self._pts.pop()
                self._redraw_temp()

    def _on_key(self, event):
        if event.key == "enter":
            if len(self._pts) < 2:
                print("  [Warn] 点太少，无法保存")
                return
            line = np.array(self._pts, dtype=np.float32)
            self.lines.append(line)
            lid = len(self.lines)
            print(f"  >>> 已保存第 {lid} 条边界线 (points={len(line)})")

            self.ax.plot(line[:, 0], line[:, 1], color="deepskyblue", linewidth=1.5)
            x0, y0 = line[0]
            self.ax.text(x0, y0, f"Edge{lid}", color="yellow", fontsize=12,
                         bbox=dict(facecolor="black", alpha=0.5, edgecolor="none"))
            self._pts = []
            self._redraw_temp()


# ================= 工具函数 =================
def safe_load_preview(path, scale=10):
    with tiff.TiffFile(path) as tif:
        img = tif.pages[0].asarray(out="memmap")[::scale, ::scale]
        if img.ndim == 3:
            img_small = np.max(img, axis=2)
        else:
            img_small = img
        shape = tif.pages[0].shape
    return img_small, shape


def safe_load_crop_bbox(path, bbox, shape):
    min_y, min_x, max_y, max_x = bbox
    if len(shape) == 3:
        h, w, _ = shape
    else:
        h, w = shape

    y1 = max(0, int(min_y)); x1 = max(0, int(min_x))
    y2 = min(h, int(max_y)); x2 = min(w, int(max_x))

    if not os.path.exists(path):
        return None

    with tiff.TiffFile(path) as tif:
        crop_raw = tif.pages[0].asarray(out="memmap")[y1:y2, x1:x2]
        if crop_raw.ndim == 3:
            crop = np.max(crop_raw, axis=2)
        else:
            crop = crop_raw
    return crop


def normalize_for_view(img):
    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    if p99 == p1:
        return img.astype(np.float32)
    x = (np.clip(img, p1, p99) - p1) / (p99 - p1)
    return x.astype(np.float32)


def preprocess_image(image, method="combined", **kwargs):
    if method is None or method == "none":
        return image
    processed = image.astype(np.float32).copy()

    bgp = kwargs.get("background_percentile", 0)
    if bgp and bgp > 0:
        thr = np.percentile(processed, bgp)
        processed[processed < thr] = 0

    sigma = kwargs.get("sigma", None)
    if sigma is not None and sigma > 0:
        processed = filters.gaussian(processed, sigma=sigma, preserve_range=True).astype(np.float32)

    gamma = kwargs.get("gamma", 1.0)
    if gamma != 1.0:
        p_min, p_max = processed.min(), processed.max()
        if p_max > p_min:
            norm = (processed - p_min) / (p_max - p_min)
            processed = (np.power(norm, gamma)).astype(np.float32)

    if method in ("clahe", "combined"):
        clip_limit = kwargs.get("clip_limit", 0.03)
        kernel_size = kwargs.get("clahe_kernel", (127, 127))
        processed = exposure.equalize_adapthist(
            processed, clip_limit=clip_limit, kernel_size=kernel_size
        ).astype(np.float32)

    lo, hi = np.percentile(processed, (0.5, 99.5))
    if hi > lo:
        processed = np.clip((processed - lo) / (hi - lo), 0, 1).astype(np.float32)
    else:
        processed = np.zeros_like(processed, dtype=np.float32)
    return processed


def poly_to_mask(poly_verts_xy: np.ndarray, shape_hw) -> np.ndarray:
    h, w = shape_hw
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.vstack((xx.ravel(), yy.ravel())).T
    path = Path(poly_verts_xy)
    return path.contains_points(pts).reshape((h, w))


def rasterize_polyline_to_mask(line_xy: np.ndarray, shape_hw, width_px: int = 3) -> np.ndarray:
    h, w = shape_hw
    edge = np.zeros((h, w), dtype=bool)
    if line_xy is None or len(line_xy) < 2:
        return edge

    for (x0, y0), (x1, y1) in zip(line_xy[:-1], line_xy[1:]):
        dx, dy = (x1 - x0), (y1 - y0)
        n = int(max(abs(dx), abs(dy))) + 1
        xs = np.linspace(x0, x1, n)
        ys = np.linspace(y0, y1, n)
        xi = np.clip(np.round(xs).astype(int), 0, w - 1)
        yi = np.clip(np.round(ys).astype(int), 0, h - 1)
        edge[yi, xi] = True

    if width_px and width_px > 1:
        edge = ndi.binary_dilation(edge, iterations=int((width_px - 1) // 2 + 1))
    return edge

# ========== Final版后处理函数前置封装 ==========
def extend_and_rasterize_edge(edge_line, shape_hw, width_px=3):
    """向两端无限延长边界线，彻底切断 ROI，防止漏色到不分析的一侧"""
    if edge_line is None or len(edge_line) < 2:
        return np.zeros(shape_hw, dtype=bool)
    
    # 延长起始段
    p0, p1 = edge_line[0], edge_line[1]
    v_start = p0 - p1
    v_start = v_start / (np.linalg.norm(v_start) + 1e-9)
    p_ext_start = p0 + v_start * 10000

    # 延长末尾段
    pn2, pn1 = edge_line[-2], edge_line[-1]
    v_end = pn1 - pn2
    v_end = v_end / (np.linalg.norm(v_end) + 1e-9)
    p_ext_end = pn1 + v_end * 10000

    new_line = np.vstack([p_ext_start, edge_line, p_ext_end])
    
    h, w = shape_hw
    edge_mask = np.zeros((h, w), dtype=bool)
    for (x0, y0), (x1, y1) in zip(new_line[:-1], new_line[1:]):
        dx, dy = (x1 - x0), (y1 - y0)
        n = int(max(abs(dx), abs(dy))) + 1
        if n > 0:
            xs = np.linspace(x0, x1, n)
            ys = np.linspace(y0, y1, n)
            xi = np.clip(np.round(xs).astype(int), 0, w - 1)
            yi = np.clip(np.round(ys).astype(int), 0, h - 1)
            edge_mask[yi, xi] = True

    if width_px > 1:
        edge_mask = ndi.binary_dilation(edge_mask, iterations=int((width_px - 1) // 2 + 1))
    return edge_mask
# ===============================================

def distance_to_polyline_map(shape_hw, line_xy: np.ndarray, chunk=20000):
    h, w = shape_hw
    if line_xy is None or len(line_xy) < 2:
        return np.full((h, w), 1e9, dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)

    seg_a = line_xy[:-1].astype(np.float32)
    seg_b = line_xy[1:].astype(np.float32)
    d2_min = np.full((pts.shape[0],), np.inf, dtype=np.float32)

    for i0 in range(0, pts.shape[0], chunk):
        p = pts[i0:i0 + chunk]
        pa = p[:, None, :] - seg_a[None, :, :]
        ba = seg_b - seg_a
        ba2 = (ba[:, 0] ** 2 + ba[:, 1] ** 2) + 1e-12

        t = (pa[..., 0] * ba[None, :, 0] + pa[..., 1] * ba[None, :, 1]) / ba2[None, :]
        t = np.clip(t, 0.0, 1.0).astype(np.float32)

        proj = seg_a[None, :, :] + t[..., None] * ba[None, :, :]
        diff = p[:, None, :] - proj
        d2 = diff[..., 0] ** 2 + diff[..., 1] ** 2

        d2_min[i0:i0 + chunk] = np.minimum(d2_min[i0:i0 + chunk], d2.min(axis=1).astype(np.float32))

    return np.sqrt(d2_min).reshape((h, w)).astype(np.float32)


def add_scalebar(ax, um_per_px=0.18, length_um=50, location="lower right",
                 pad=0.03, bar_height_px=6, color="black", lw=0, fontsize=12):
    """支持将位置放在图像外侧的新版 add_scalebar"""
    try:
        import matplotlib.patches as mpatches
    except Exception:
        from matplotlib import patches as mpatches

    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()

    width = abs(x1 - x0)
    height = abs(y1 - y0)

    length_px = float(length_um) / float(um_per_px) if um_per_px else float(length_um)
    length_px = max(1.0, length_px)

    xpad = pad * width
    ypad = pad * height
    offset = 0.02 * height

    max_y, min_y = max(y0, y1), min(y0, y1)
    max_x, min_x = max(x0, x1), min(x0, x1)

    # 确定Y坐标
    if "lower" in location:
        y = max_y - ypad - bar_height_px
        ty = y - offset
        va = "bottom"
    else:
        y = min_y + ypad
        ty = y + bar_height_px + offset
        va = "top"

    # 确定X坐标
    if "outside right" in location:
        x = max_x + xpad  
        tx = x + length_px / 2
        ha = "center"
    elif "right" in location:
        x = max_x - xpad - length_px
        tx = x + length_px / 2
        ha = "center"
    else:
        x = min_x + xpad
        tx = x + length_px / 2
        ha = "center"

    rect = mpatches.Rectangle((x, y), length_px, bar_height_px,
                              facecolor=color, edgecolor=color, linewidth=lw,
                              transform=ax.transData, clip_on=False, zorder=100)
    ax.add_patch(rect)
    label = f"{int(length_um) if float(length_um).is_integer() else length_um:g} µm"
    ax.text(tx, ty, label, color=color, ha=ha, va=va,
            fontsize=fontsize, transform=ax.transData, clip_on=False, zorder=100)


def pick_seed_point_by_click(img_bg: np.ndarray, title="Click once on CELL side; close to confirm"):
    fig, ax = plt.subplots(figsize=(8, 8))
    p1, p99 = np.percentile(img_bg, (1, 99.8))
    ax.imshow(img_bg, cmap="gray", vmin=p1, vmax=p99)
    add_scalebar(ax, um_per_px=0.18, length_um=50, location="lower right", color="white")
    ax.set_title(title)
    ax.axis("off")

    clicked = {"xy": None}

    def _on_click(event):
        if event.inaxes != ax:
            return
        clicked["xy"] = (event.xdata, event.ydata)
        ax.plot([event.xdata], [event.ydata], "yo", ms=8)
        fig.canvas.draw_idle()
        print(f"  >>> Seed at ({event.xdata:.1f},{event.ydata:.1f})")

    cid = fig.canvas.mpl_connect("button_press_event", _on_click)
    plt.show(block=True)
    fig.canvas.mpl_disconnect(cid)
    plt.close(fig)
    return clicked["xy"]


def roi_side_by_flood_fill(roi_mask: np.ndarray, wall_mask: np.ndarray, seed_xy):
    h, w = roi_mask.shape
    if seed_xy is None:
        return roi_mask.copy()

    x, y = seed_xy
    sx = int(np.clip(round(x), 0, w - 1))
    sy = int(np.clip(round(y), 0, h - 1))

    if (not roi_mask[sy, sx]) or wall_mask[sy, sx]:
        ys, xs = np.where(roi_mask & (~wall_mask))
        if len(xs) == 0:
            return np.zeros_like(roi_mask, dtype=bool)
        d2 = (xs - sx) ** 2 + (ys - sy) ** 2
        k = int(np.argmin(d2))
        sx, sy = int(xs[k]), int(ys[k])

    allowed = roi_mask & (~wall_mask)
    visited = np.zeros_like(roi_mask, dtype=bool)

    from collections import deque
    q = deque([(sy, sx)])
    visited[sy, sx] = True

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and (not visited[ny, nx]) and allowed[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    return visited


def process_and_measure(masks, poly_path, min_x, min_y, roi_id, label_name):
    props = measure.regionprops(masks)
    clean_mask = np.zeros_like(masks)
    data_list = []
    for prop in props:
        y_c, x_c = prop.centroid
        if poly_path.contains_point((x_c, y_c)):
            clean_mask[masks == prop.label] = prop.label
            major = float(prop.major_axis_length)
            minor = float(prop.minor_axis_length)
            ar = major / minor if minor > 0 else np.nan
            area_px = int(prop.area)
            data_list.append({
                "ROI_ID": int(roi_id),
                "Type": label_name,
                "Cell_ID": int(prop.label),
                "Centroid_X": float(x_c + min_x),
                "Centroid_Y": float(y_c + min_y),
                "Area_Px": area_px,
                "Area_Um2": float(area_px * (PIXEL_SIZE_UM ** 2)),
                "Major_Axis_Length_Px": major,
                "Minor_Axis_Length_Px": minor,
                "Major_Axis_Length_Um": major * PIXEL_SIZE_UM,
                "Minor_Axis_Length_Um": minor * PIXEL_SIZE_UM,
                "Aspect_Ratio": float(ar) if np.isfinite(ar) else np.nan,
            })
    return clean_mask, data_list


def assign_objects_to_layers_by_centroid(clean_mask: np.ndarray,
                                        dist_map_px: np.ndarray,
                                        roi_mask: np.ndarray,
                                        bins_um: list,
                                        pixel_size_um: float) -> pd.DataFrame:
    props = measure.regionprops(clean_mask)
    rows = []
    for p in props:
        y, x = p.centroid
        yi = int(np.clip(round(y), 0, clean_mask.shape[0] - 1))
        xi = int(np.clip(round(x), 0, clean_mask.shape[1] - 1))
        if roi_mask is not None and not roi_mask[yi, xi]:
            continue

        d_px = float(dist_map_px[yi, xi])
        d_um = d_px * pixel_size_um

        layer_id = None
        layer_from_um = None
        layer_to_um = None
        for li, (a, b) in enumerate(zip(bins_um[:-1], bins_um[1:]), start=1):
            if (d_um >= a) and (d_um < b):
                layer_id = int(li)
                layer_from_um = float(a)
                layer_to_um = float(b)
                break
        if layer_id is None:
            continue

        rows.append({
            "Cell_ID": int(p.label),
            "Dist_To_Edge_Px": d_px,
            "Dist_To_Edge_Um": d_um,
            "Layer_ID": layer_id,
            "Layer_From_Um": layer_from_um,
            "Layer_To_Um": layer_to_um,
        })

    if not rows:
        return pd.DataFrame(columns=[
            "Cell_ID", "Dist_To_Edge_Px", "Dist_To_Edge_Um",
            "Layer_ID", "Layer_From_Um", "Layer_To_Um"
        ])
    return pd.DataFrame(rows)


def merge_layer_into_morph_table(df_morph: pd.DataFrame, df_layer: pd.DataFrame) -> pd.DataFrame:
    if df_morph is None or df_morph.empty:
        return df_morph
    if df_layer is None or df_layer.empty:
        for c in ["Dist_To_Edge_Px", "Dist_To_Edge_Um", "Layer_ID", "Layer_From_Um", "Layer_To_Um"]:
            df_morph[c] = np.nan
        return df_morph

    df_layer = df_layer.drop_duplicates(subset=["Cell_ID"]).copy()
    return df_morph.merge(df_layer, on="Cell_ID", how="left")


def add_band_overlay_and_contours_um(ax, roi_mask, dist_map_px, bins_um, pixel_size_um,
                                    edge_line_xy=None, alpha=0.3, split_lw=1.2, edge_lw=1.6):
    
    colors = [
        (0.80, 0.40, 0.00), (0.60, 0.60, 0.00), (0.80, 0.10, 0.10), (0.80, 0.20, 0.60),
        (0.50, 0.20, 0.60), (0.45, 0.45, 0.45), (0.15, 0.55, 0.15), (0.70, 0.20, 0.20),
        (0.20, 0.40, 0.70), (0.50, 0.25, 0.10),
    ]
    
    from matplotlib.lines import Line2D
    handles, labels = [], []
    dm_um = dist_map_px.astype(np.float32) * pixel_size_um
    for li, (a, b) in enumerate(zip(bins_um[:-1], bins_um[1:]), start=1):
        band = roi_mask & (dm_um >= a) & (dm_um < b)
        if band.sum() == 0:
            continue
        c = colors[(li - 1) % len(colors)]
        overlay = np.zeros((band.shape[0], band.shape[1], 4), dtype=np.float32)
        overlay[..., 0] = c[0]
        overlay[..., 1] = c[1]
        overlay[..., 2] = c[2]
        overlay[..., 3] = alpha * band.astype(np.float32)
        ax.imshow(overlay)
        handles.append(Line2D([0], [0], color=c, lw=3))
        labels.append(f"L{li}")

    dm_show = dm_um.copy()
    dm_show[~roi_mask] = np.nan
    split_levels = list(bins_um[1:])
    ax.contour(dm_show, levels=split_levels, colors="white", linewidths=split_lw)

    if edge_line_xy is not None and len(edge_line_xy) >= 2:
        ax.plot(edge_line_xy[:, 0], edge_line_xy[:, 1],
                color="red", linewidth=edge_lw, solid_capstyle="round", zorder=10)

    if handles:
        ax.legend(handles, labels, bbox_to_anchor=(1.05, 1), loc='upper left', framealpha=0.6, fontsize=9)


# ================= 完美融合Final版可视化输出的核心方法 =================
def save_fixed_separated_result_plot(img, mask, roi_coords, roi_id, title, save_path_prefix,
                                     roi_mask=None, dist_map_px=None, bins_um=None,
                                     edge_line_xy=None, pixel_size_um=0.18):
    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    if p99 <= p1:
        p99 = p1 + 1e-6

    # 1. 绘制完美修复的Layer层可视化 (带外界黑色比例尺)
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    ax1.imshow(img, cmap="gray", vmin=p1, vmax=p99)
    ax1.set_title(f"{title} - Layer Visual")
    
    patch = plt.Polygon(roi_coords, fill=False, edgecolor="white", linewidth=1.2, linestyle="--")
    ax1.add_patch(patch)
    x0, y0 = roi_coords[0]
    ax1.text(x0, y0, str(roi_id), color="white", fontsize=12, fontweight="bold",
             bbox=dict(facecolor="black", alpha=0.5, edgecolor="none"))

    if roi_mask is not None and dist_map_px is not None and bins_um is not None:
        add_band_overlay_and_contours_um(
            ax1, roi_mask, dist_map_px, bins_um, pixel_size_um, edge_line_xy=edge_line_xy
        )
    
    # 使用新版 add_scalebar 放置于外部右侧，颜色设为黑
    add_scalebar(ax1, um_per_px=pixel_size_um, length_um=50, location="lower outside right", color="black")
    ax1.axis("off")
    fig1.savefig(f"{save_path_prefix}_Layer_visual_fixed.png", dpi=150, bbox_inches="tight")
    fig1.savefig(f"{save_path_prefix}_Layer_visual_fixed.pdf", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # 2. 绘制重新设计的Mask掩膜轮廓可视化图 (灰度底 + 轮廓线 + 内部白色比例尺)
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    ax2.imshow(img, cmap="gray", vmin=p1, vmax=p99)
    
    # 绘制 Nuclei Outlines
    boundaries = find_boundaries(mask, mode='outer')
    overlay_mask = np.zeros((*mask.shape, 4), dtype=np.float32)
    overlay_mask[boundaries, 0] = 1.0 
    overlay_mask[boundaries, 1] = 1.0 
    overlay_mask[boundaries, 3] = 0.5 
    ax2.imshow(overlay_mask)

    ax2.set_title("DAPI Grayscale with Nuclei Outlines")
    add_scalebar(ax2, um_per_px=pixel_size_um, length_um=50, location="lower right", color="white")
    ax2.axis("off")
    fig2.savefig(f"{save_path_prefix}_Mask_visual_grayscale.png", dpi=150, bbox_inches="tight")
    fig2.savefig(f"{save_path_prefix}_Mask_visual_grayscale.pdf", dpi=150, bbox_inches="tight")
    plt.close(fig2)


# ================= 主流程 =================
def analyze_pair(path_405, model_nuc):
    fname = os.path.basename(path_405)
    base_name = os.path.splitext(fname)[0]
    print(f"\n{'='*50}\n处理文件: {fname}")

    SCALE = 10
    try:
        img_nuc_small, full_shape = safe_load_preview(path_405, scale=SCALE)
    except Exception as e:
        print(f"读取预览图错误: {e}")
        return

    fig_sel, ax_sel = plt.subplots(figsize=(10, 10))
    ax_sel.set_title(f"{fname}\nROI Selection (White Box with ID)")
    
    ax_sel.imshow(normalize_for_view(img_nuc_small), cmap="gray")
    add_scalebar(ax_sel, um_per_px=PIXEL_SIZE_UM * SCALE, length_um=500, color="white")

    selector_tool = MultiROISelector(ax_sel)
    print("等待用户选择 ROI... 完成后请关闭窗口")
    plt.show(block=True)

    rois_list = selector_tool.rois
    if rois_list:
        preview_save_path = os.path.join(RESULT_DIR, f"{fname}_ROI_Locations.png")
        fig_sel.savefig(preview_save_path, dpi=150)
        
        preview_save_path_pdf = os.path.join(RESULT_DIR, f"{fname}_ROI_Locations.pdf")
        fig_sel.savefig(preview_save_path_pdf, dpi=150)
        
        print(f"  >>> ROI 位置预览图已保存: {preview_save_path} 及 .pdf")
    plt.close(fig_sel)

    if not rois_list:
        print("  >>> 未选择任何 ROI，跳过。")
        return

    print(f"  >>> 共选择了 {len(rois_list)} 个 ROI，开始逐个分析...")

    for i, roi_verts_preview in enumerate(rois_list):
        roi_id = i + 1
        print(f"\n  --- 处理 ROI #{roi_id} ---")

        roi_verts_full = roi_verts_preview * SCALE
        min_x, min_y = np.min(roi_verts_full, axis=0)
        max_x, max_y = np.max(roi_verts_full, axis=0)
        bbox = (min_y, min_x, max_y, max_x)

        crop_nuc = safe_load_crop_bbox(path_405, bbox, full_shape)
        if crop_nuc is None or crop_nuc.size == 0:
            print("    [Warn] Crop 区域为空，跳过")
            continue

        save_base_name = f"{fname}_ROI_{roi_id}"

        crop_save_path = os.path.join(RESULT_DIR, f"{save_base_name}_crop.tif")
        mask_nuc_path = os.path.join(RESULT_DIR, f"{save_base_name}_seg_nuc.npy")

        # ---- Phase1 缓存：ROI/edge bundle ----
        roi_json_path      = os.path.join(RESULT_DIR, f"{save_base_name}_roi.json")
        edge_line_path     = os.path.join(RESULT_DIR, f"{save_base_name}_edge_line.npy")
        seed_path          = os.path.join(RESULT_DIR, f"{save_base_name}_seed_xy.npy")
        roi_mask_path      = os.path.join(RESULT_DIR, f"{save_base_name}_roi_mask.npy")
        roi_mask_full_path = os.path.join(RESULT_DIR, f"{save_base_name}_roi_mask_full.npy")
        edge_mask_path     = os.path.join(RESULT_DIR, f"{save_base_name}_edge_mask.npy")
        dist_map_path      = os.path.join(RESULT_DIR, f"{save_base_name}_dist_map_px.npy")

        tiff.imwrite(crop_save_path, crop_nuc.astype(np.float32), photometric="minisblack")
        print(f"    [Save] Crop图像已保存: {os.path.basename(crop_save_path)}")

        roi_poly_rel_xy = (roi_verts_full - [min_x, min_y]).astype(float)
        roi_payload = {
            "file": fname,
            "roi_id": int(roi_id),
            "scale_preview_to_full": int(SCALE),
            "min_x_global": float(min_x),
            "min_y_global": float(min_y),
            "roi_verts_full_xy": roi_verts_full.astype(float).tolist(),
            "roi_verts_rel_xy": roi_poly_rel_xy.tolist(),
            "pixel_size_um": float(PIXEL_SIZE_UM),
            "dist_bins_um": DIST_BINS_UM,
            "dist_map_unit": "px",
        }
        with open(roi_json_path, "w", encoding="utf-8") as f:
            json.dump(roi_payload, f, ensure_ascii=False, indent=2)

        roi_mask_full = poly_to_mask(roi_poly_rel_xy, crop_nuc.shape)

        dist_map_px = None
        roi_mask = None
        edge_line = None
        edge_mask = None
        seed_xy = None

        def _load_edge_bundle_cache():
            nonlocal dist_map_px, roi_mask, edge_line, edge_mask, seed_xy
            required = [edge_line_path, seed_path, roi_mask_path, dist_map_path]
            if not all(os.path.exists(p) for p in required):
                return False
            try:
                edge_line = np.load(edge_line_path).astype(np.float32)
                seed_xy_arr = np.load(seed_path).astype(np.float32).ravel()
                seed_xy = (float(seed_xy_arr[0]), float(seed_xy_arr[1]))
                roi_mask = np.load(roi_mask_path).astype(bool)
                dist_map_px = np.load(dist_map_path).astype(np.float32)
                if os.path.exists(edge_mask_path):
                    edge_mask = np.load(edge_mask_path).astype(bool)
                else:
                    edge_mask = extend_and_rasterize_edge(edge_line, crop_nuc.shape, width_px=EDGE_RASTER_WIDTH_PX)

                if roi_mask.shape != crop_nuc.shape or dist_map_px.shape != crop_nuc.shape:
                    print("    [Cache] edge bundle shape mismatch, ignore cache.")
                    return False
                if edge_line.ndim != 2 or edge_line.shape[1] != 2 or edge_line.shape[0] < 2:
                    print("    [Cache] bad edge_line, ignore cache.")
                    return False

                print("    [Cache] 命中 edge_line/seed/roi_mask/dist_map 缓存，跳过交互画线/点seed/算dist_map")
                return True
            except Exception as e:
                print(f"    [Cache] 读取 edge bundle 失败，回退交互：{e}")
                return False

        has_edge_bundle = _load_edge_bundle_cache()

        if not has_edge_bundle:
            fig_edge, ax_edge = plt.subplots(figsize=(8, 8))
            p1, p99 = np.percentile(crop_nuc, (1, 99.8))
            ax_edge.imshow(crop_nuc, cmap="gray", vmin=p1, vmax=p99)
            add_scalebar(ax_edge, um_per_px=PIXEL_SIZE_UM, length_um=50, color="white")
            ax_edge.set_title(f"{fname} | ROI #{roi_id}\nClick-to-draw Edge (Enter=save line; close=done)")
            ax_edge.axis("off")

            edge_selector = MultiPolylineClickSelector(ax_edge)
            plt.show(block=True)
            edge_lines = edge_selector.lines
            plt.close(fig_edge)

            if not edge_lines:
                print("    [Warn] 未画边界线：将不做分层（仍继续分割/形态输出）")
            else:
                edge_line = edge_lines[0].astype(np.float32)
                dist_map_px = distance_to_polyline_map(crop_nuc.shape, edge_line)

                # ========= 应用 Final 版中的阻断漏色逻辑核心修复：延展并生成 wall =========
                extended_wall = extend_and_rasterize_edge(edge_line, crop_nuc.shape, width_px=EDGE_RASTER_WIDTH_PX)

                seed_xy = pick_seed_point_by_click(
                    img_bg=crop_nuc,
                    title=f"ROI #{roi_id}: Click on CELL side (this side will be kept), then close."
                )
                
                # 使用严苛墙壁获取单侧掩码，避免生成 Excel 数据时误包含
                roi_mask = roi_side_by_flood_fill(roi_mask_full, extended_wall, seed_xy)

                np.save(edge_line_path, edge_line.astype(np.float32))
                np.save(seed_path, np.array(seed_xy, dtype=np.float32))
                np.save(roi_mask_full_path, roi_mask_full.astype(np.uint8))
                np.save(roi_mask_path, roi_mask.astype(np.uint8))
                np.save(edge_mask_path, extended_wall.astype(np.uint8))
                np.save(dist_map_path, dist_map_px.astype(np.float32))
                print("    [Save] edge_line/seed/roi_mask/dist_map 已存盘（下次可跳过交互）")

        # ========= Cellpose 分割 (仅核) =========
        crop_nuc_processed = preprocess_image(crop_nuc, method=PREPROCESS_METHOD, **PREPROCESS_KWARGS)

        need_run_nuc = True
        if os.path.exists(mask_nuc_path):
            try:
                loaded_mask = np.load(mask_nuc_path)
                if loaded_mask.shape == crop_nuc_processed.shape:
                    masks_nuc = loaded_mask
                    need_run_nuc = False
                    print("    [Cache] 命中缓存，跳过 Nuclei 分割")
            except Exception:
                pass
        if need_run_nuc:
            print("    正在运行模型 (Nuclei - 405)...")
            masks_nuc, _, _ = model_nuc.eval(
                crop_nuc_processed,
                diameter=NUC_PARAMS["diameter"],
                channels=NUC_PARAMS["channels"],
                flow_threshold=NUC_PARAMS["flow_threshold"],
                cellprob_threshold=NUC_PARAMS["cellprob_threshold"],
                min_size=NUC_PARAMS["min_size"],
            )
            np.save(mask_nuc_path, masks_nuc)
            print("    [Save] Nuclei Mask 已保存")


        # ========= ROI 内 clean mask & 形态 =========
        poly_path_relative = Path(roi_poly_rel_xy)
        roi_coords_relative = roi_poly_rel_xy

        clean_mask_nuc, data_nuc = process_and_measure(
            masks_nuc, poly_path_relative, min_x, min_y, roi_id, "Nuclei"
        )
        np.save(os.path.join(RESULT_DIR, f"{save_base_name}_seg_nuc_final.npy"), clean_mask_nuc)

        df_nuc_morph = pd.DataFrame(data_nuc) if data_nuc else pd.DataFrame()

        # ========= 分层 (由于前面应用了严苛防漏色，数据直接准确了) =========
        df_nuc_layer = pd.DataFrame()
        df_layer_summary_nuc = pd.DataFrame()

        if dist_map_px is not None and roi_mask is not None:
            df_nuc_layer = assign_objects_to_layers_by_centroid(clean_mask_nuc, dist_map_px, roi_mask, DIST_BINS_UM, PIXEL_SIZE_UM)

            if not df_nuc_layer.empty:
                df_layer_summary_nuc = (df_nuc_layer.groupby(["Layer_ID", "Layer_From_Um", "Layer_To_Um"])
                                        .agg(Count=("Cell_ID", "count"))
                                        .reset_index())
        else:
            print("    [Info] 本ROI无边界距离图：不会包含 Layer 信息。")

        df_nuc_merged = merge_layer_into_morph_table(df_nuc_morph, df_nuc_layer)

        # ========= Meta + Excel =========
        meta = pd.DataFrame([{
            "File": fname,
            "ROI_ID": int(roi_id),
            "Pixel_Size_UmPerPx": float(PIXEL_SIZE_UM),
            "Dist_Bins_Um": str(DIST_BINS_UM),
            "Dist_Map_Unit": "px",
            "Edge_Raster_Width_Px": int(EDGE_RASTER_WIDTH_PX),
            "MinX_Global": float(min_x),
            "MinY_Global": float(min_y),
        }])

        out_one_xlsx = os.path.join(RESULT_DIR, f"{base_name}_ROI_{roi_id}_All.xlsx")
        with pd.ExcelWriter(out_one_xlsx) as writer:
            meta.to_excel(writer, sheet_name="Meta", index=False)
            df_nuc_merged.to_excel(writer, sheet_name="Nuclei", index=False)

            if dist_map_px is not None and roi_mask is not None:
                df_nuc_layer.to_excel(writer, sheet_name="Nuclei_Layers", index=False)
                df_layer_summary_nuc.to_excel(writer, sheet_name="Layer_Summary_Nuc", index=False)

        print(f"    [Saved] 合并Excel: {os.path.basename(out_one_xlsx)}")

        # ========= 整合版的绘图：调用封装的后处理可视化逻辑 =========
        save_fixed_separated_result_plot(
            img=crop_nuc,
            mask=clean_mask_nuc,
            roi_coords=roi_coords_relative,
            roi_id=roi_id,
            title=f"ROI #{roi_id} Nuclei (405)",
            save_path_prefix=os.path.join(RESULT_DIR, f"{fname}_ROI_{roi_id}_Nuclei"),
            roi_mask=roi_mask,
            dist_map_px=dist_map_px,
            bins_um=DIST_BINS_UM,
            edge_line_xy=edge_line,
            pixel_size_um=PIXEL_SIZE_UM
        )

    del img_nuc_small
    gc.collect()


def main():
    print("初始化模型中...")
    try:
        model_nuc = models.CellposeModel(gpu=GPU_USE, model_type="nuclei")
    except Exception:
        model_nuc = models.Cellpose(gpu=GPU_USE, model_type="nuclei")

    print(f"结果将保存至: {RESULT_DIR}")
    print(f"目标文件数: {len(TARGET_LIST)}")

    for target_name in TARGET_LIST:
        search_pattern = os.path.join(DATA_DIR, f"*{target_name}*{TAG_405}*.tif")
        found_files = glob.glob(search_pattern)

        if not found_files:
            print(f"XXX [警告] 未找到匹配文件: {target_name}")
            continue

        f405 = found_files[0]
        analyze_pair(f405, model_nuc)

if __name__ == "__main__":
    main()