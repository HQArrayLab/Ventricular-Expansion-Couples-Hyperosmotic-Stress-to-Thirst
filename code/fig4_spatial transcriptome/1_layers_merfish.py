


#%%
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from shapely.geometry import Point, Polygon, MultiPoint
from shapely.ops import unary_union 
import matplotlib.patches as mpatches
import os

# =========================================================
# 1. 基础参数与全局路径设置
# =========================================================
# 确保绝对路径，无论从哪里运行，layer 文件夹都在脚本同级目录下
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET_DIR = os.path.join(BASE_DIR, "layer")
os.makedirs(TARGET_DIR, exist_ok=True)

PIXEL_TO_UM = 0.1  
bins_um = [0, 20, 60, 100, 140, 180, 220, 260, 300, 340, 380]
labels = ['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L7', 'L8', 'L9', 'L10']
layer_order = labels
bins_for_cut = [0, 20, 60, 100, 140, 180, 220, 260, 300, 340, 380, np.inf]

# 严格还原原图颜色映射
color_map = {
    'L1':  (0.80, 0.40, 0.00),   
    'L2':  (0.60, 0.60, 0.00),   
    'L3':  (0.80, 0.10, 0.10),   
    'L4':  (0.80, 0.20, 0.60),   
    'L5':  (0.50, 0.20, 0.60),   
    'L6':  (0.45, 0.45, 0.45),   
    'L7':  (0.15, 0.55, 0.15),   
    'L8':  (0.70, 0.20, 0.20),   
    'L9':  (0.20, 0.40, 0.70),   
    'L10': (0.50, 0.25, 0.10)    
}

# 🌟 离子通道：严格仅保留 "Focused" 
ion_channel_sets = {
    "Focused": {
        "kv_channels": ["Kcnk2", "Kcnk10"],
        "trp_channels": ["Trpv4"],
        "mechanosensitive_osmotic_channels": ["Piezo1", "Piezo2", "Tmem63b"],
    }
}

# ---------------------------------------------------------
# 2. 辅助绘图函数 (保持与原脚本一致)
# ---------------------------------------------------------
def save_figs(filepath_without_ext, **kwargs):
    plt.savefig(f"{filepath_without_ext}.png", **kwargs)
    plt.savefig(f"{filepath_without_ext}.pdf", format='pdf', **kwargs)

def add_scalebar(ax, scale_um=1000, color='black'):
    plt.draw()
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()

    length_px = scale_um / PIXEL_TO_UM
    x_start = x_max - (x_max - x_min)*0.05 - length_px
    x_end = x_start + length_px
    y_pos = y_min + (y_max - y_min)*0.05

    sb_line, = ax.plot([x_start, x_end], [y_pos, y_pos],
                       color=color, lw=4, zorder=10000)

    label_text = '1 mm' if scale_um == 1000 else f'{scale_um} $\\mu$m'
    sb_text = ax.text((x_start + x_end)/2, y_pos + (y_max - y_min)*0.015, label_text,
                      color=color, ha='center', va='bottom',
                      fontsize=14, weight='bold', zorder=10000)

    return sb_line, sb_text

def plot_polygon_boundary(ax, geom, color='white', linewidth=1.2, linestyle='--', alpha=0.85, zorder=20):
    if geom.is_empty: return
    if geom.geom_type in ['Polygon', 'LineString', 'LinearRing']: 
        geoms = [geom]
    elif geom.geom_type in ['MultiPolygon', 'MultiLineString', 'GeometryCollection']: 
        geoms = geom.geoms
    else: 
        return

    for g in geoms:
        if g.geom_type == 'Polygon':
            x, y = g.exterior.xy
            ax.plot(x, y, color=color, linewidth=linewidth, linestyle=linestyle, alpha=alpha, zorder=zorder)
            for interior in g.interiors:
                x, y = interior.xy
                ax.plot(x, y, color=color, linewidth=linewidth, linestyle=linestyle, alpha=alpha, zorder=zorder)
        elif g.geom_type in ['LineString', 'LinearRing']:
            x, y = g.xy
            ax.plot(x, y, color=color, linewidth=linewidth, linestyle=linestyle, alpha=alpha, zorder=zorder)

def plot_polygon_patch(ax, geom, facecolor, edgecolor='none', alpha=0.4):
    if geom.is_empty: return
    if geom.geom_type == 'Polygon': geoms = [geom]
    elif geom.geom_type == 'MultiPolygon': geoms = geom.geoms
    elif geom.geom_type == 'GeometryCollection': 
        geoms = [g for g in geom.geoms if g.geom_type in ['Polygon', 'MultiPolygon']]
    else: return

    for g in geoms:
        vertices, codes = [], []
        ext_v = list(g.exterior.coords)
        vertices.extend(ext_v)
        codes += [Path.MOVETO] + [Path.LINETO]*(len(ext_v)-2) + [Path.CLOSEPOLY]
        for interior in g.interiors:
            int_v = list(interior.coords)[::-1] 
            vertices.extend(int_v)
            codes += [Path.MOVETO] + [Path.LINETO]*(len(int_v)-2) + [Path.CLOSEPOLY]
        
        path = Path(vertices, codes)
        patch = PathPatch(path, facecolor=facecolor, edgecolor=edgecolor, lw=0, alpha=alpha, zorder=2)
        ax.add_patch(patch)


# =========================================================
# 3. 核心处理逻辑 (仅针对 0.15M-0.71mm 单切片，严格还原原图生成)
# =========================================================
def process_single_slice(adata_m, slice_name='0.15M-0.71mm'):
    print(f"\n🚀 开始处理目标切片: {slice_name}")
    
    # 提取当前切片数据
    adata_sub = adata_m[adata_m.obs['use_name'] == slice_name].copy()
    if len(adata_sub) == 0:
        raise ValueError(f"❌ 数据中未找到切片 {slice_name} 的数据，请核对。")

    # 🌟 统一边界文件名：对应你截图中的 boundary_MultiROI_v4_0.15M-0.71mm.csv 并放置在 layer 文件夹
    csv_boundary = os.path.join(TARGET_DIR, f'boundary_MultiROI_v4_{slice_name}.csv')
    all_rois_coords = []

    # 自动获取已有的边界
    if os.path.exists(csv_boundary):
        print(f"✅ 找到已保存的边界文件，直接读取: {csv_boundary}")
        df_bound = pd.read_csv(csv_boundary)
        for roi_id, group in df_bound.groupby('ROI_id'):
            all_rois_coords.append(group[['X', 'Y']].values.tolist())
    else:
        print(f"⚠️ 未找到已保存边界，即将启动交互画图。")
        print("👉 交互画线指南（请画【闭合的圈】，双击或回车结束）：")
        plt.switch_backend('TkAgg')
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sc.pl.embedding(adata_sub, basis='spatial', color='cell_type', show=False, ax=ax, s=10)
        plt.show(block=False)
        
        current_roi = []
        while True:
            pt = plt.ginput(n=1, timeout=0, show_clicks=False)
            if not pt:  
                if len(current_roi) > 2:
                    all_rois_coords.append(current_roi)
                    current_roi = [] 
                elif len(current_roi) > 0:
                    current_roi = []
                else:
                    break
            else:
                new_x, new_y = pt[0]
                current_roi.append((new_x, new_y))
                if len(current_roi) == 1:
                    ax.plot(new_x, new_y, color='black', marker='+', markersize=10, markeredgewidth=2)
                else:
                    prev_x, prev_y = current_roi[-2]
                    ax.plot([prev_x, new_x], [prev_y, new_y], color='black', marker='+', markersize=10, markeredgewidth=2, linewidth=2)
                fig.canvas.draw()
        plt.close()
        
        if len(all_rois_coords) == 0: 
            print("⚠️ 未完成任何画线操作，程序终止。")
            return
            
        records = [{'ROI_id': i, 'X': x, 'Y': y} for i, coords in enumerate(all_rois_coords) for x, y in coords]
        pd.DataFrame(records).to_csv(csv_boundary, index=False)
        print(f"边界坐标已成功保存到: {csv_boundary}")

    # 用 Agg 模式在后台进行后续所有绘图
    plt.switch_backend('Agg') 

    polygons = [Polygon(coords).buffer(0) for coords in all_rois_coords]
    union_poly = unary_union(polygons) 
    spatial_coords = adata_sub.obsm['spatial']
    global_dists = np.array([Point(x, y).distance(union_poly) * PIXEL_TO_UM for x, y in spatial_coords])
    adata_sub.obs['global_distance'] = global_dists

    # =========================================================
    # 3.2 图 A: 0_Global_MultiROI_Overview_Basic.png
    # =========================================================
    print("绘制 0_Global_MultiROI_Overview_Basic...")
    fig, ax = plt.subplots(figsize=(14, 10), facecolor='white')
    sc.pl.embedding(adata_sub, basis='spatial', color='cell_type', show=False, ax=ax, s=8, alpha=0.8)

    for i, poly in enumerate(polygons):
        if poly.geom_type == 'Polygon':
            x_c, y_c = poly.exterior.xy
            ax.plot(x_c, y_c, color='black', linewidth=1.5, zorder=5)
            ax.text(poly.centroid.x, poly.centroid.y, f"{i+1}", color='red', weight='bold', fontsize=16,
                    ha='center', va='center', zorder=6, bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', boxstyle='round,pad=0.2'))

    ax.set_aspect('equal')
    ax.set_title(f"Global Multi-ROI Overview ({slice_name})", fontsize=18, pad=15)
    ax.set_xlabel("spatial1"); ax.set_ylabel("spatial2")
    add_scalebar(ax, scale_um=1000, color='black')  
    save_figs(os.path.join(TARGET_DIR, '0_Global_MultiROI_Overview_Basic'), dpi=300, bbox_inches='tight')
    plt.close()

    # =========================================================
    # 3.3 图 B: 黑底全局重叠层级概览图系列 (100% 还原原版多版本输出逻辑)
    # =========================================================
    print("绘制 黑底全局重叠层级概览图多版本...")
    fig, ax = plt.subplots(figsize=(15, 15), facecolor='black')
    ax.set_facecolor('black')

    ax.scatter(spatial_coords[:, 0], spatial_coords[:, 1], c='#AAAAAA', s=1.5, alpha=0.45, zorder=1)

    for j in reversed(range(len(bins_um)-1)):
        d_outer = bins_um[j+1] / PIXEL_TO_UM
        layer_name = labels[j]
        c = color_map[layer_name]
        for poly in polygons:
            layer_poly = poly.buffer(d_outer)
            if layer_poly.geom_type == 'Polygon':
                x, y = layer_poly.exterior.xy
                ax.fill(x, y, color=c, alpha=0.25, zorder=len(bins_um)-j)
            elif layer_poly.geom_type == 'MultiPolygon':
                for geom in layer_poly.geoms:
                    x, y = geom.exterior.xy
                    ax.fill(x, y, color=c, alpha=0.25, zorder=len(bins_um)-j)

    adata_global = adata_sub.copy()
    adata_global.obs['Layer'] = pd.cut(adata_global.obs['global_distance'], bins=bins_for_cut,
                                       labels=labels + ['L_Deep'], include_lowest=False)

    for layer_name in reversed(labels):
        cells_in_layer = adata_global[adata_global.obs['Layer'] == layer_name]
        if len(cells_in_layer) > 0:
            coords = cells_in_layer.obsm['spatial']
            ax.scatter(coords[:, 0], coords[:, 1], c=color_map[layer_name],
                       s=2.5, alpha=0.9, edgecolors='none', zorder=999)

    for i, poly in enumerate(polygons):
        if poly.geom_type == 'Polygon':
            x_center, y_center = poly.exterior.xy
            ax.fill(x_center, y_center, color='black', zorder=len(bins_um)+1)
            ax.plot(x_center, y_center, color='white', linewidth=0.6, zorder=len(bins_um)+2)
            ax.text(poly.centroid.x, poly.centroid.y, f"{i+1}", color='white', weight='bold',
                    fontsize=16, ha='center', va='center', zorder=9999)

    legend_handles = [mpatches.Patch(color=color_map[l], label=l) for l in labels]
    legend = ax.legend(handles=legend_handles, loc='upper right', bbox_to_anchor=(1.12, 1),
                       facecolor='black', edgecolor='white', title="Layers", framealpha=1)
    plt.setp(legend.get_texts(), color='white', fontsize=12)
    plt.setp(legend.get_title(), color='white', fontsize=14, weight='bold')

    ax.set_aspect('equal')
    ax.axis('off')
    plt.title(f"Global View: Overlapping Spatial Layers ({slice_name})", color='white', pad=20, fontsize=20)

    sb_line, sb_text = add_scalebar(ax, scale_um=1000, color='white')

    # ── 版本 1：0_Global_All_ROIs_Colored_Layers (无轮廓线) ──
    save_figs(os.path.join(TARGET_DIR, '0_Global_All_ROIs_Colored_Layers'),
              dpi=300, bbox_inches='tight', facecolor='black')

    # ── 版本 2：0_Global_All_ROIs_Colored_Layers_no_legend_scalebar (无轮廓线、无图例) ──
    legend.remove()
    ax.set_title('')
    sb_line.remove()    
    sb_text.remove()    
    save_figs(os.path.join(TARGET_DIR, '0_Global_All_ROIs_Colored_Layers_no_legend_scalebar'),
              dpi=300, bbox_inches='tight', facecolor='black')

    # ── 版本 3：恢复图例并叠画轮廓边界线 (对应截图 2 样式) ──
    legend = ax.legend(handles=legend_handles, loc='upper right', bbox_to_anchor=(1.12, 1),
                       facecolor='black', edgecolor='white', title="Layers", framealpha=1)
    plt.setp(legend.get_texts(), color='white', fontsize=12)
    plt.setp(legend.get_title(), color='white', fontsize=14, weight='bold')
    plt.title(f"Global View: Overlapping Spatial Layers ({slice_name})", color='white', pad=20, fontsize=20)
    sb_line, sb_text = add_scalebar(ax, scale_um=1000, color='white')

    for j in reversed(range(1, len(bins_um))):
        d_outer = bins_um[j] / PIXEL_TO_UM
        combined_layer_poly = unary_union([poly.buffer(d_outer) for poly in polygons])
        plot_polygon_boundary(ax, combined_layer_poly.boundary,
                              color='white', linewidth=0.8, linestyle='--', alpha=0.8, zorder=1000)

    # 保存 0_Global_All_ROIs_Colored_Layers_with_boundaries
    save_figs(os.path.join(TARGET_DIR, '0_Global_All_ROIs_Colored_Layers_with_boundaries'),
              dpi=300, bbox_inches='tight', facecolor='black')

    # ── 版本 4：0_Global_All_ROIs_Colored_Layers_with_boundaries_no_legend_scalebar ──
    legend.remove()
    ax.set_title('')
    sb_line.remove()    
    sb_text.remove()    
    save_figs(os.path.join(TARGET_DIR, '0_Global_All_ROIs_Colored_Layers_with_boundaries_no_legend_scalebar'),
              dpi=300, bbox_inches='tight', facecolor='black')

    plt.close()

    # =========================================================
    # 3.4 按 ROI 独立生成局部放大图和分析图 (仅 Focused 基因)
    # =========================================================
    focused_genes = [g for sublist in ion_channel_sets["Focused"].values() for g in sublist if g in adata_sub.var_names]
    print(f"有效的 Focused 基因列表: {focused_genes}")

    all_rois_adata_list = []

    for i, poly in enumerate(polygons):
        roi_name = f"ROI_{i + 1}"
        print(f"\n🚀 正在独立处理 {roi_name}...")
        
        out_dir = os.path.join(TARGET_DIR, roi_name)
        os.makedirs(out_dir, exist_ok=True)
        
        adata_roi = adata_sub.copy()
        dist_curr = np.array([Point(x, y).distance(poly) * PIXEL_TO_UM for x, y in adata_roi.obsm['spatial']])
        
        mask_exclusive = dist_curr <= (adata_roi.obs['global_distance'].values + 0.1)
        adata_roi = adata_roi[mask_exclusive].copy()
        dist_curr = dist_curr[mask_exclusive]
        
        adata_roi.obs['distance'] = dist_curr
        adata_roi.obs['Layer'] = pd.cut(adata_roi.obs['distance'], bins=bins_for_cut, labels=labels + ['L_Deep'], include_lowest=False)
        adata_roi = adata_roi[adata_roi.obs['Layer'].isin(labels)].copy()
        if len(adata_roi) == 0: continue
        
        adata_roi.obs['Layer'] = adata_roi.obs['Layer'].astype('category').cat.reorder_categories(layer_order)
        adata_roi.obs['Layer'] = adata_roi.obs['Layer'].cat.remove_unused_categories()
        adata_roi.obs['ROI_ID'] = roi_name
        all_rois_adata_list.append(adata_roi.copy())

        # 空间凸包计算
        c_coords = adata_roi.obsm['spatial']
        hull = MultiPoint(c_coords).convex_hull.buffer(200 / PIXEL_TO_UM) if len(adata_roi) > 0 else poly.buffer(280 / PIXEL_TO_UM)
        other_polys = [p for k, p in enumerate(polygons) if k != i]
        others_union = unary_union(other_polys) if other_polys else None

        # ── 1. 局部掩码图：1_Spatial_Masks_ROI_X 无边界 & 带边界两版本 (严格对应原版命名) ──
        fig, ax = plt.subplots(figsize=(10, 10), facecolor='black')
        ax.set_facecolor('black')
        bands_geom_list = []

        for j in range(len(bins_um)-1):
            d_in = bins_um[j] / PIXEL_TO_UM
            d_out = bins_um[j+1] / PIXEL_TO_UM
            band = poly.buffer(d_out).difference(poly.buffer(d_in))
            if others_union is not None:
                band = band.difference(others_union.buffer(d_in))
            try: band = band.intersection(hull)
            except: pass
            bands_geom_list.append(band) 
            plot_polygon_patch(ax, band, facecolor=color_map[labels[j]], edgecolor='none', alpha=0.5)

        x_center, y_center = poly.exterior.xy
        ax.fill(x_center, y_center, color='black', zorder=10) 
        ax.plot(x_center, y_center, color='white', linewidth=0.8, zorder=11) 

        for p in other_polys:
            if p.geom_type == 'Polygon':
                x_o, y_o = p.exterior.xy
                ax.fill(x_o, y_o, color='black', zorder=10)
                ax.plot(x_o, y_o, color='white', linewidth=0.8, zorder=11, alpha=0.5)

        for layer_name in labels:
            cells_in_layer = adata_roi[adata_roi.obs['Layer'] == layer_name]
            if len(cells_in_layer) > 0:
                c_coords = cells_in_layer.obsm['spatial']
                ax.scatter(c_coords[:, 0], c_coords[:, 1], c=color_map[layer_name], s=4, alpha=0.9, edgecolors='none', zorder=15)

        max_poly = poly.buffer(280 / PIXEL_TO_UM)
        minx, miny, maxx, maxy = max_poly.bounds
        ax.set_xlim(minx, maxx); ax.set_ylim(miny, maxy)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_aspect('equal')
        ax.set_title(f"{roi_name} Spatial Masks", color='white', pad=20, fontsize=16)

        legend_handles = [mpatches.Patch(color=color_map[labels[j]], label=f"{labels[j]} [{bins_um[j]},{bins_um[j+1]}) μm", alpha=0.5) for j in range(len(labels))]
        legend = ax.legend(handles=legend_handles, loc='center left', bbox_to_anchor=(1.02, 0.5), facecolor='black', edgecolor='white', framealpha=1)
        for text in legend.get_texts(): text.set_color('white')

        # 保存 1_Spatial_Masks_ROI_X
        save_figs(os.path.join(out_dir, f'1_Spatial_Masks_{roi_name}'), dpi=300, bbox_inches='tight', facecolor='black')
        
        # 叠加细点虚线轮廓
        for band in bands_geom_list:
            plot_polygon_boundary(ax, band.boundary, color='white', linewidth=0.8, linestyle='--', alpha=0.85, zorder=20)
        
        # 保存 1_Spatial_Masks_ROI_X_with_boundaries (对应截图 4)
        save_figs(os.path.join(out_dir, f'1_Spatial_Masks_{roi_name}_with_boundaries'), dpi=300, bbox_inches='tight', facecolor='black')
        plt.close()

        # ── 2. 细胞比例条形图 (2_CellType_Fraction_ROI_X) ──
        layer_cell_counts = adata_roi.obs.groupby(['Layer', 'cell_type']).size().unstack(fill_value=0)
        if not layer_cell_counts.empty:
            layer_cell_frac = layer_cell_counts.div(layer_cell_counts.sum(axis=1), axis=0) * 100
            layer_cell_frac.plot(kind='bar', stacked=True, figsize=(10, 5), colormap='tab20')
            plt.title(f"{roi_name} Cell Type Composition")
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            save_figs(os.path.join(out_dir, f'2_CellType_Fraction_{roi_name}'), dpi=300)
            plt.close()

        # ── 3. Focused 基因的 DotPlot & Violin Plot (3_IonChannels_ROI_X_Focused) ──
        if focused_genes:
            figsize_width = max(8, len(focused_genes) * 0.4)
            # Dotplot
            dp = sc.pl.dotplot(adata_roi, var_names=focused_genes, groupby='Layer', standard_scale='var', 
                               title=f"{roi_name} Ion Channels (Focused)", return_fig=True, figsize=(figsize_width, None))
            dp.style(cmap='Reds', dot_edge_color='black', dot_edge_lw=0.5)
            dp.savefig(os.path.join(out_dir, f'3_IonChannels_{roi_name}_Focused.png'), dpi=300, bbox_inches='tight')
            dp.savefig(os.path.join(out_dir, f'3_IonChannels_{roi_name}_Focused.pdf'), format='pdf', bbox_inches='tight')

            # Violin Plot
            sv = sc.pl.stacked_violin(adata_roi, var_names=focused_genes, groupby='Layer', 
                                      title=f"{roi_name} Gene Expression Distribution (Focused)", return_fig=True, figsize=(figsize_width, 6))
            sv.savefig(os.path.join(out_dir, f'4_Expression_Violin_{roi_name}_Focused.png'), dpi=300, bbox_inches='tight')
            sv.savefig(os.path.join(out_dir, f'4_Expression_Violin_{roi_name}_Focused.pdf'), format='pdf', bbox_inches='tight')

        # ── 4. 空间表达分布图 (5_Spatial_Expression_ROI_X_GeneName) ──
        if focused_genes:
            print(f"    - 正在绘制 {roi_name} 的空间梯度表达分布图...")
            for gene in focused_genes:
                fig, ax = plt.subplots(figsize=(8, 8), facecolor='black')
                ax.set_facecolor('black')
                
                x_center, y_center = poly.exterior.xy
                ax.fill(x_center, y_center, color='none', zorder=10) 
                ax.plot(x_center, y_center, color='white', linewidth=1.5, zorder=21)
                
                for j in range(1, len(bins_um)):
                    d_out = bins_um[j] / PIXEL_TO_UM
                    layer_boundary = poly.buffer(d_out)
                    layer_line = layer_boundary.boundary
                    if others_union is not None:
                        layer_line = layer_line.difference(others_union)
                    try: 
                        layer_line = layer_line.intersection(hull)
                    except: pass
                    plot_polygon_boundary(ax, layer_line, color='white', linewidth=1.2, linestyle='--', alpha=0.85, zorder=20)
                
                expr_values = adata_roi[:, gene].X
                expr_values = expr_values.toarray().flatten() if hasattr(expr_values, "toarray") else np.array(expr_values).flatten()
                
                mask_expressed = expr_values > 0
                if mask_expressed.sum() > 0:
                    sc_coords = adata_roi.obsm['spatial'][mask_expressed]
                    sc_expr = expr_values[mask_expressed]
                    scatter = ax.scatter(sc_coords[:, 0], sc_coords[:, 1], c=sc_expr, s=15, cmap='autumn', edgecolors='none', zorder=15)
                    cbar = plt.colorbar(scatter, ax=ax, shrink=0.7, pad=0.02)
                    cbar.ax.yaxis.set_tick_params(color='white')
                    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
                
                ax.set_aspect('equal')
                ax.axis('off')
                ax.set_title(f"{roi_name} Spatial Expression: {gene} (Expressed Only)", color='white', pad=20, fontsize=16)
                ax.set_xlim(minx, maxx); ax.set_ylim(miny, maxy)
                save_figs(os.path.join(out_dir, f'5_Spatial_Expression_{roi_name}_{gene}'), dpi=300, bbox_inches='tight', facecolor='black')
                plt.close()

    # =========================================================
    # 3.5 跨 ROI 联合对比图 (6_Comparison_CellType & 7_Comparison_IonChannels_Focused)
    # =========================================================
    if len(all_rois_adata_list) > 1:
        print(f"\n📈 正在生成跨 ROI 的联合对比分析图 (完全还原多图并列样式)...")
        adata_compare = sc.concat(all_rois_adata_list)
        adata_compare.obs['Layer'] = adata_compare.obs['Layer'].astype('category').cat.reorder_categories(layer_order)
        
        num_rois = len(all_rois_adata_list)
        
        # ── 1. 细胞类型对比柱状图拼图 (6_Comparison_CellType，对应截图 1 样式) ──
        fig, axes = plt.subplots(1, num_rois, figsize=(6 * num_rois, 6), sharey=True)
        if num_rois == 1: axes = [axes]
        
        roi_names_list = [f"ROI_{idx+1}" for idx in range(num_rois)]
        for idx, r_name in enumerate(roi_names_list):
            df_sub = adata_compare.obs[adata_compare.obs['ROI_ID'] == r_name]
            if df_sub.empty: continue
            
            counts = df_sub.groupby(['Layer', 'cell_type']).size().unstack(fill_value=0)
            if counts.empty: continue
            
            fracs = counts.div(counts.sum(axis=1), axis=0) * 100
            fracs.plot(kind='bar', stacked=True, ax=axes[idx], colormap='tab20', legend=False, width=0.8)
            axes[idx].set_title(f"{r_name} Composition", fontsize=14)
            axes[idx].set_xlabel("Spatial Layer")
            if idx == 0: axes[idx].set_ylabel("Percentage (%)")
            
        handles, labels_leg = axes[-1].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels_leg, loc='center right', bbox_to_anchor=(1.12, 0.5), title="Cell Type")
        plt.tight_layout(rect=[0, 0, 0.9, 1])
        save_figs(os.path.join(TARGET_DIR, '6_Comparison_CellType'), dpi=300, bbox_inches='tight')
        plt.close()

        # ── 2. 跨 ROI 基因表达 Dotplot (7_Comparison_IonChannels_Focused) ──
        adata_compare.obs['ROI_Layer'] = adata_compare.obs['ROI_ID'].astype(str) + " | " + adata_compare.obs['Layer'].astype(str)
        cat_order = []
        for r in roi_names_list:
            for l in layer_order:
                if f"{r} | {l}" in adata_compare.obs['ROI_Layer'].values:
                    cat_order.append(f"{r} | {l}")
        adata_compare.obs['ROI_Layer'] = pd.Categorical(adata_compare.obs['ROI_Layer'], categories=cat_order, ordered=True)
        
        if focused_genes:
            figsize_width_comp = max(8, len(focused_genes) * 0.4)
            dp = sc.pl.dotplot(adata_compare, var_names=focused_genes, groupby='ROI_Layer', standard_scale='var', 
                               title=f"Cross-ROI Ion Channels Expression ({slice_name} - Focused)", return_fig=True, figsize=(figsize_width_comp, None))
            dp.style(cmap='Reds', dot_edge_color='black', dot_edge_lw=0.5)
            dp.savefig(os.path.join(TARGET_DIR, f'7_Comparison_IonChannels_Focused.png'), dpi=300, bbox_inches='tight')
            dp.savefig(os.path.join(TARGET_DIR, f'7_Comparison_IonChannels_Focused.pdf'), format='pdf', bbox_inches='tight')


# =========================================================
# 4. 主程序入口
# =========================================================
if __name__ == "__main__":
    print("⏳ 正在加载原始 H5AD 数据...")
    adata_m = sc.read_h5ad('./adata_4_sample_final.h5ad')
    
    # 🌟 仅处理目标 '0.15M-0.71mm' 切片
    process_single_slice(adata_m, '0.15M-0.71mm')

    print("\n🎉 运行完成！所有图表及文件命名已被 100% 还原为默认标准输出，并安全存储至 ./layer 文件夹。")

#%%