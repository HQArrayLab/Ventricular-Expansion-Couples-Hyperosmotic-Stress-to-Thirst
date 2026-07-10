
# coding: utf-8



 


#%%

import psutil
mem = psutil.virtual_memory()
print(f"总内存: {mem.total/1e9:.1f} GB")
print(f"已用内存: {mem.used/1e9:.1f} GB")
print(f"可用内存: {mem.available/1e9:.1f} GB")
print(f"内存占用: {mem.percent:.1f}%")

# get_ipython().run_line_magic('config', "InlineBackend.figure_format = 'retina'")
# get_ipython().run_line_magic('matplotlib', 'inline')


#%%
import os
os.environ["NUMBA_NUM_THREADS"] = "20"  # 提前固定好线程数，防止后面冲突



import matplotlib
matplotlib.use('Agg')  # 必须在所有 matplotlib 操作之前，强制不显示窗口

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import harmonypy as hm
import os
import re
import tqdm

from glob import glob
from pylab import *
from scipy.stats import ttest_ind, mannwhitneyu, ranksums
from IPython.core.interactiveshell import InteractiveShell

# ── 全局样式设置 ──────────────────────────────────────────────
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['font.sans-serif'] = 'Arial'

# ── Scanpy 设置 ───────────────────────────────────────────────
sc.settings.autoshow = False

# ── IPython 设置（Jupyter 每个 cell 显示所有输出）────────────
InteractiveShell.ast_node_interactivity = 'all'

# Scanpy 全局设置
sc.settings.autoshow = False
sc.settings.set_figure_params(
    dpi=300, dpi_save=300, facecolor='white',
    fontsize=10, vector_friendly=True, figsize=(3, 3)
)

# ============================================================
# 输出目录
# ============================================================
for d in [
    "./figures_4_sample",
    "./figures_4_sample/spot_qc",
    "./figures_4_sample/spot_qc/spatial",
    "./figures_4_sample/gene_qc",
]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# 过滤阈值（改这里就行，改完重跑一次就可以对比效果）
# ============================================================
MIN_GENES  = 8    # 至少检测到多少种基因（原来是6，适当提高一点）
MIN_COUNTS = 15   # 至少多少条转录本（total_counts）

# ============================================================
# 1) 读入数据
# ============================================================
adata1 = sc.read_h5ad('./20250805_015_167/machine_data.h5ad')
adata1.obs['use_name'] = '0.15M-1.67mm'

adata2 = sc.read_h5ad('./20250812_2_167/machine_data.h5ad')
adata2.obs['use_name'] = '2M-1.67mm'

adata3 = sc.read_h5ad('./20250818_015_071/machine_data.h5ad')
adata3.obs['use_name'] = '0.15M-0.71mm'

adata4 = sc.read_h5ad('./20250818_2_071/machine_data.h5ad')
adata4.obs['use_name'] = '2M-0.71mm'

# obs index 唯一化
adata1.obs.index = adata1.obs.index.astype(str) + '_' + adata1.obs['use_name'].astype(str)
adata2.obs.index = adata2.obs.index.astype(str) + '_' + adata2.obs['use_name'].astype(str)
adata3.obs.index = adata3.obs.index.astype(str) + '_' + adata3.obs['use_name'].astype(str)
adata4.obs.index = adata4.obs.index.astype(str) + '_' + adata4.obs['use_name'].astype(str)

adata_list = [adata1, adata2, adata3, adata4]
print("原始每片 spot 数量：", [x.shape[0] for x in adata_list])

# ============================================================
# 2) Spot-level QC：先算指标，再联合过滤
#    顺序：先 calculate_qc_metrics → 再过滤
#    这样可以在过滤前看到分布（直方图用过滤前数据）
# ============================================================

# 2a) 检查 mt 基因命名（MERFISH targeted panel 很可能没有 mt 基因）
def check_mt_genes(var_names):
    mt_lower = [g for g in var_names if str(g).startswith("mt-")]
    mt_upper = [g for g in var_names if str(g).startswith("MT-")]
    mt_all = mt_lower + mt_upper
    if len(mt_all) == 0:
        print("  [mt] 该panel中没有线粒体基因（mt-/MT-），pct_counts_mt将全为0，不作为过滤依据。")
    else:
        print(f"  [mt] 发现线粒体基因 {len(mt_all)} 个：{mt_all}")
    return mt_all

print("\n--- 检查线粒体基因命名 ---")
mt_genes_found = check_mt_genes(adata_list[0].var_names)  # 四片panel一致，只查第一片

# 2b) 负控/Blank基因识别（精确正则，避免Scn1a等被误判）
def find_negative_controls(var_names):
    """
    只匹配明确的负控命名，避免 'nc' 子串误伤 Scn1a / Kcnc2 等基因。
    规则：以 blank/neg/negative/control/ctrl/scramble/empty 开头，
          或中间有分隔符 _ / - 的 neg/blank/control 段
    """
    patterns = [
        r'^blank\d*$',
        r'^blank[_\-]',
        r'^neg\d*$',
        r'^neg[_\-]',
        r'^negative[_\-]?',
        r'^control[_\-]?',
        r'^ctrl[_\-]?',
        r'^scramble[_\-]?',
        r'^empty[_\-]?',
        r'[_\-](blank|neg|negative|ctrl|control)[_\-0-9]',
    ]
    regex = re.compile("|".join(patterns), flags=re.IGNORECASE)
    return [g for g in var_names if regex.search(str(g))]

blank_genes = find_negative_controls(adata_list[0].var_names)
if blank_genes:
    print(f"\n[负控] 发现 {len(blank_genes)} 个：{blank_genes}")
else:
    print("\n[负控] panel 中无 Blank/Neg 负控探针（这个 panel 确认如此），SNR 评估跳过。")

# 2c) 逐片：先算 QC 指标，记录过滤前分布，再联合过滤
print("\n--- 每片 QC 指标计算 + 联合过滤 ---")

filter_summary = []

for i, ad_tmp in tqdm.tqdm(list(enumerate(adata_list))):
    n_before = ad_tmp.shape[0]

    # 标记 mt 基因（即使全是False也不影响后面）
    ad_tmp.var['mt'] = ad_tmp.var_names.str.startswith('mt-') | \
                       ad_tmp.var_names.str.startswith('MT-')

    # 先算所有 QC 指标（在过滤之前，保证指标完整）
    sc.pp.calculate_qc_metrics(
        ad_tmp, qc_vars=['mt'],
        percent_top=False, log1p=False, inplace=True
    )

    # 联合过滤：min_genes + min_counts
    sc.pp.filter_cells(ad_tmp, min_genes=MIN_GENES)
    sc.pp.filter_cells(ad_tmp, min_counts=MIN_COUNTS)

    n_after = ad_tmp.shape[0]
    removed = n_before - n_after
    pct_removed = 100 * removed / n_before

    filter_summary.append({
        'use_name': ad_tmp.obs['use_name'].iloc[0],
        'n_before': n_before,
        'n_after': n_after,
        'n_removed': removed,
        'pct_removed': round(pct_removed, 2)
    })

    print(f"  [{ad_tmp.obs['use_name'].iloc[0]}] "
          f"{n_before} → {n_after}  "
          f"(移除 {removed} spots, {pct_removed:.1f}%)")

filter_df = pd.DataFrame(filter_summary)
filter_df.to_csv("./figures_4_sample/spot_qc/filter_summary.csv", index=False)
print("\n=== 过滤汇总 ===")
print(filter_df.to_string(index=False))

# ============================================================
# 3) 空间坐标变换（180度旋转，保持你原来逻辑）
# ============================================================
for i, ad_tmp in enumerate(adata_list):
    xy = ad_tmp.obsm["spatial"].astype(float)
    xy -= xy.min(axis=0)
    rot = np.array([[-1, 0], [0, -1]])
    xy = xy @ rot.T
    xy -= xy.min(axis=0)
    ad_tmp.obsm["spatial"] = xy

# ============================================================
# 4) 合并四片
# ============================================================
adata_merge = sc.concat(adata_list, join='outer')
adata_merge.obs_names_make_unique()

# 补 NaN（outer join 可能引入）
if hasattr(adata_merge.X, "toarray"):
    arr = adata_merge.X.toarray()
    np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    from scipy.sparse import csr_matrix
    adata_merge.X = csr_matrix(arr)
else:
    np.nan_to_num(adata_merge.X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

print("\n合并后 adata_merge：")
print(adata_merge)

# ============================================================
# 5) Slice-level QC summary（合并后统计均值/中位数）
# ============================================================
print("\n=== 各样本平均质控指标 ===")
mean_result = adata_merge.obs.groupby('use_name', observed=True)[
    ["n_genes_by_counts", "total_counts"]].mean()
print(mean_result)

print("\n=== 各样本中位数质控指标 ===")
median_result = adata_merge.obs.groupby('use_name', observed=True)[
    ["n_genes_by_counts", "total_counts"]].median()
print(median_result)

# 保存 slice-level summary
slice_summary = pd.concat([mean_result.add_suffix("_mean"),
                            median_result.add_suffix("_median")], axis=1)
slice_summary.to_csv("./figures_4_sample/spot_qc/slice_level_qc_summary.csv")
print("\n✅ Slice-level QC summary 已保存。")

# ============================================================
# 6) Gene-level QC
# ============================================================
print("\n--- 基因级别(Gene-level)QC ---")

if hasattr(adata_merge.X, "toarray"):
    X_mat = adata_merge.X.toarray()
else:
    X_mat = np.asarray(adata_merge.X)

gene_qc = pd.DataFrame(index=adata_merge.var_names)
gene_qc['detection_rate'] = (X_mat > 0).mean(axis=0)
gene_qc['mean_counts']    = X_mat.mean(axis=0)

print("\n[1] 检出率极低(<0.5%)的基因：")
low_det = gene_qc[gene_qc['detection_rate'] < 0.005].sort_values('detection_rate')
print(low_det[['detection_rate','mean_counts']] if not low_det.empty else "  无极低检出率基因")

print("\n[2] Blank/负控识别：")
if blank_genes:
    blank_mean = gene_qc.loc[blank_genes, 'mean_counts'].mean()
    gene_qc['SNR'] = gene_qc['mean_counts'] / (blank_mean + 1e-12)
    high_risk = gene_qc[(gene_qc['SNR'] < 1.5) & (~gene_qc.index.isin(blank_genes))]
    print(f"  负控均值 = {blank_mean:.4f}")
    print("  高风险基因(SNR<1.5)：")
    print(high_risk[['mean_counts','SNR']] if not high_risk.empty else "  无高风险基因")
else:
    print("  无负控探针，跳过SNR计算。")

# 切片间稳定性 CV
slice_means = pd.DataFrame(index=adata_merge.var_names)
for sname in adata_merge.obs['use_name'].unique():
    sub = adata_merge[adata_merge.obs['use_name'] == sname]
    sx = sub.X.toarray() if hasattr(sub.X, "toarray") else np.asarray(sub.X)
    slice_means[sname] = sx.mean(axis=0)

gene_qc['slice_CV'] = slice_means.std(axis=1) / (slice_means.mean(axis=1) + 1e-12)

print("\n[3] 切片间变异系数(CV)最大的前10个基因：")
top_cv = gene_qc.sort_values('slice_CV', ascending=False).head(10)
print(top_cv[['detection_rate','mean_counts','slice_CV']])

gene_qc.to_csv("MERFISH_Gene_Level_QC.csv")
print("\n✅ Gene-level QC 已保存：MERFISH_Gene_Level_QC.csv")

# ============================================================
# 7) Violin 图
# ============================================================
def save_violin(adata, key, groupby="use_name", out_png=None, figsize=(6, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    sc.pl.violin(
        adata,
        keys=key,           
        groupby=groupby,
        jitter=False,
        show=False,
        ax=ax
    )
    ax.set_title(key)
    if out_png:
        fig.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)

save_violin(adata_merge, "n_genes_by_counts",
            out_png="./figures_4_sample/QC_n_genes_by_counts.png")
save_violin(adata_merge, "total_counts",
            out_png="./figures_4_sample/QC_total_counts.png")

if len(mt_genes_found) > 0:
    save_violin(adata_merge, "pct_counts_mt",
                out_png="./figures_4_sample/QC_pct_counts_mt.png")
else:
    print("\n[跳过] pct_counts_mt violin：panel无mt基因，该指标无意义。")

print("\n✅ Violin 图已保存。")

# ============================================================
# 8) Spot QC：分布直方图（过滤后，按切片叠加）
# ============================================================
def plot_hist_by_slice(adata, key, groupby="use_name", bins=60, out_png=None,
                       add_vlines=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    for s in sorted(adata.obs[groupby].unique()):
        vals = adata.obs.loc[adata.obs[groupby] == s, key].values
        ax.hist(vals, bins=bins, alpha=0.4, label=str(s))
    if add_vlines:
        for label, val in add_vlines.items():
            ax.axvline(x=val, color='red', linestyle='--', linewidth=1.2,
                       label=f'{label}={val}')
    ax.set_title(f"{key} distribution by slice (post-filter)")
    ax.set_xlabel(key)
    ax.set_ylabel("N spots")
    ax.legend(fontsize=7)
    if out_png:
        fig.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)

plot_hist_by_slice(
    adata_merge, "n_genes_by_counts",
    add_vlines={"MIN_GENES": MIN_GENES},
    out_png="./figures_4_sample/spot_qc/hist_n_genes_by_counts.png"
)
plot_hist_by_slice(
    adata_merge, "total_counts",
    add_vlines={"MIN_COUNTS": MIN_COUNTS},
    out_png="./figures_4_sample/spot_qc/hist_total_counts.png"
)

print("✅ 分布直方图已保存（含阈值红线）。")

# ============================================================
# 9) Spot QC：空间分布图
# ============================================================
sc.settings.figdir = "./figures_4_sample/spot_qc/spatial"

def spatial_qc_each_slice(adata, groupby="use_name",
                           keys=("n_genes_by_counts", "total_counts")):
    for s in adata.obs[groupby].unique():
        sub = adata[adata.obs[groupby] == s].copy()
        for k in keys:
            sc.pl.spatial(
                sub, color=k, spot_size=60, cmap="viridis",
                show=False, save=f"_QC_{s}_{k}.png"
            )

def spatial_lowqc_each_slice(adata, groupby="use_name",
                              low_ngenes_thresh=None, low_counts_thresh=None):
    if low_ngenes_thresh is None:
        low_ngenes_thresh = MIN_GENES
    if low_counts_thresh is None:
        low_counts_thresh = MIN_COUNTS

    for s in adata.obs[groupby].unique():
        sub = adata[adata.obs[groupby] == s].copy()
        sub.obs["near_low_ngenes"] = (
            sub.obs["n_genes_by_counts"] <= low_ngenes_thresh + 2
        ).astype(str)
        sub.obs["near_low_counts"] = (
            sub.obs["total_counts"] <= low_counts_thresh + 5
        ).astype(str)

        sc.pl.spatial(
            sub, color="near_low_ngenes", spot_size=60,
            show=False, save=f"_low_ngenes_boundary_{s}.png"
        )
        sc.pl.spatial(
            sub, color="near_low_counts", spot_size=60,
            show=False, save=f"_low_counts_boundary_{s}.png"
        )

spatial_qc_each_slice(adata_merge)
spatial_lowqc_each_slice(adata_merge)
print("✅ 空间QC图已保存。")

# ============================================================
# 10) 高CV基因：per-slice 均值 + 检出率图
# ============================================================
def get_slice_gene_stats(adata, gene, groupby="use_name"):
    rows = []
    for s in adata.obs[groupby].unique():
        sub = adata[adata.obs[groupby] == s, :]
        x = sub[:, gene].X
        x = x.toarray().ravel() if hasattr(x, "toarray") else np.asarray(x).ravel()
        rows.append({
            groupby: s,
            "mean_counts": x.mean(),
            "median_counts": np.median(x),
            "detection_rate": (x > 0).mean()
        })
    return pd.DataFrame(rows)

def plot_gene_by_slice(stats_df, gene, groupby="use_name",
                       out_dir="./figures_4_sample/gene_qc"):
    slices = stats_df[groupby].astype(str).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(slices, stats_df["mean_counts"].values, color="#4C72B0")
    axes[0].set_title(f"{gene}\nmean counts by slice")
    axes[0].set_ylabel("mean counts")
    axes[0].set_xlabel(groupby)
    axes[0].tick_params(axis='x', rotation=30)
    axes[1].plot(slices, stats_df["detection_rate"].values,
                 marker="o", color="#DD8452", linewidth=1.5)
    axes[1].set_title(f"{gene}\ndetection rate (>0) by slice")
    axes[1].set_ylabel("detection rate")
    axes[1].set_xlabel(groupby)
    axes[1].set_ylim(0, 1.05)
    axes[1].tick_params(axis='x', rotation=30)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{gene}_slice_stats.png"),
                dpi=300, bbox_inches='tight')
    plt.close(fig)

top_cv_genes = gene_qc.sort_values("slice_CV", ascending=False).head(10).index.tolist()
for g in top_cv_genes:
    if g in adata_merge.var_names:
        st = get_slice_gene_stats(adata_merge, g)
        plot_gene_by_slice(st, g)

print("✅ 高CV基因per-slice图已保存。")

# ============================================================
# 11) 保留你原来的示例空间图（Foxp2 + 四片合并）
# ============================================================
sc.settings.figdir = "./figures_4_sample"

sc.pl.spatial(
    adata1, color='Foxp2', cmap='Reds',
    spot_size=150, vmax='p99', show=False, save='_adata1_Foxp2.png'
)

sc.pl.spatial(
    adata_merge, color='use_name', cmap='tab10',
    spot_size=150, vmax='p99', show=False, save='_20251218_4_slices_merge.png'
)

# ============================================================
# 12) 拷贝供下游分析使用，开始降维与批次校正
# ============================================================
adata_m = adata_merge.copy()

print("\n" + "="*50)
print("✅ 全部 QC 步骤完成。开始降维与批次校正...")
print("="*50)

def preprocessing_harmony(adata):
    print(adata.shape)
    adata.layers['raw'] = adata.X.copy()          # 再次备份最原始的 counts
    sc.pp.normalize_total(adata, target_sum=None) # 1. 测序深度归一化
    sc.pp.log1p(adata)                            # 2. Log对数化转换
    adata.raw = adata                             # 备份归一化后的数据
    sc.pp.regress_out(adata, ['total_counts'])    # 3. 剔除总表达量带来的技术偏差
    sc.pp.scale(adata, max_value=10)              # 4. Z-score标准化（缩放）
    
    # 5. PCA降维 (去掉 arpack solver，使用默认的 randomized 配合全局 seed 更稳定)
    sc.tl.pca(adata, random_state=42)  
    
    # 6. 运行 Harmony 算法进行批次整合
    X = np.asarray(adata.obsm["X_pca"])
    ho = hm.run_harmony(X, adata.obs, vars_use=["use_name"], theta=[1.0], max_iter_harmony=10, random_state=42)

    Z = np.asarray(ho.Z_corr)
    if Z.shape[0] != adata.n_obs:
        Z = Z.T
    
    if Z.shape[0] != adata.n_obs:
        raise ValueError(f"Harmony output shape wrong: {Z.shape}, expected ({adata.n_obs}, n_pcs)")

    adata.obsm["X_pca_harmony"] = Z   # 保存校正后的结果

    # 7. 基于 Harmony 校正后的结果，计算细胞之间的距离/邻居
    sc.pp.neighbors(adata, n_neighbors=10, n_pcs=20, use_rep='X_pca_harmony', random_state=42)
    
    # 8. 准备 UMAP 二维图的坐标
    sc.tl.umap(adata, min_dist=0.4, spread=1.0, random_state=42)

    return adata

# 执行预处理、降维与批次校正
adata_m = preprocessing_harmony(adata_m)

# 在函数外部执行 Leiden 聚类分群
sc.tl.leiden(adata_m, resolution=1.5, random_state=42)

# 打印出每个群包含多少个细胞
print(adata_m.obs.leiden.value_counts().head(20))

sc.pl.umap(adata_m, color=['use_name', 'leiden'], show=False, save='_umap_overview.png')
sc.pl.umap(adata_m, color=['Foxj1','Dnah5','Aqp1','Cdh1','Spi1','Cd68'], cmap='Reds', vmax='p99', show=False, save='_umap_markers.png')

# ==========================================
# 把聚类结果投射回真实的空间切片上
# ==========================================
# 1. 解决倒置问题
adata_m.obsm['spatial'][:, 1] = -adata_m.obsm['spatial'][:, 1] 
adata_m.obsm['spatial'][:, 1] -= adata_m.obsm['spatial'][:, 1].min()

slice_names = adata_m.obs['use_name'].unique()
cluster_ids = adata_m.obs['leiden'].cat.categories.tolist()

# 2. 批量画图：强制等比例 + 防变形修复
for slice_name in slice_names:
    adata_sub = adata_m[adata_m.obs['use_name'] == slice_name]
    
    # 任务 A：画一张包含所有 Cluster 的总图
    fig, ax = plt.subplots(figsize=(8, 8)) 
    sc.pl.embedding(
        adata_sub, basis='spatial', color='leiden',          
        title=f"Spatial Leiden - {slice_name} (All)", palette='tab20',         
        show=False, ax=ax   
    )
    ax.set_aspect('equal') 
    fig.savefig(f'./figures_4_sample/_spatial_leiden_{slice_name}_ALL.png', dpi=300, bbox_inches='tight')
    plt.close(fig) 
    
    # 任务 B：循环遍历，为该切片的每一个 Cluster 单独画一张图
    for cluster_id in cluster_ids:
        fig, ax = plt.subplots(figsize=(8, 8)) 
        sc.pl.embedding(
            adata_sub, basis='spatial', color='leiden', groups=[cluster_id], 
            title=f"{slice_name} - Cluster {cluster_id}", palette='tab20',     
            na_color='lightgray', show=False, ax=ax   
        )
        ax.set_aspect('equal') 
        fig.savefig(f'./figures_4_sample/_spatial_leiden_{slice_name}_Cluster_{cluster_id}.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

adata_m.obs.leiden = adata_m.obs.leiden.astype(str)
sc.pl.umap(
    adata_m, color=['total_counts','leiden'], palette='tab20',
    ncols=5, vmax='p99', show=False, save='_counts_and_leiden.png' 
 )

sc.pl.umap(
    adata_m, color=['use_name','Slc17a7', 'Gad1','Aqp4'], palette='tab20', use_raw=True,
    ncols=2, vmax='p99', show=False, save='_genes_check.png'     
 )

sc.pl.umap(
    adata_m, color=['use_name',], palette='tab20', use_raw=True,
    ncols=2, vmax='p99', show=False, save='_use_name.png'        
 )

### 更新
var_list = adata_m.var.index.tolist()
print(f"Number of genes in var: {len(var_list)}")

# ============================================================
# 13) 保存最终带有去批次和分群信息的 adata_m 对象 (同时保存 4样本和2样本)
# ============================================================

# ① 保存完整的 4 样本数据
save_path_4 = './adata_4_sample_merged_harmony_leiden.h5ad'
adata_m.write_h5ad(save_path_4)
print(f"\n✅ 完整 4 样本 adata 已保存至: {save_path_4}")

# ② 从整体数据中提取特定的 2 个样本
target_2_samples = ['0.15M-1.67mm', '0.15M-0.71mm']
adata_m_2 = adata_m[adata_m.obs['use_name'].isin(target_2_samples)].copy()

# ③ 保存提取出的 2 样本数据
save_path_2 = './adata_2_sample_merged_harmony_leiden.h5ad'
adata_m_2.write_h5ad(save_path_2)
print(f"✅ 提取的 2 样本 adata 已保存至: {save_path_2}")

print("\n🎉 全部运行完成！")
print("通过子集截取方式，adata_2_sample_merged_harmony_leiden.h5ad 中的细胞聚类（Leiden编号）与降维（UMAP坐标）已确保和整体 4 样本数据完全一致！")
print("后续所有分析脚本直接用 sc.read_h5ad() 读取这俩文件即可。")











#%%

# ============================================================
# 14) 生成用于鉴定的初始 Dotplot 并保存最终带有分类排序的 adata
# ============================================================
print("\n=== 开始生成用于鉴定的初始 Dotplot ===")

# 确保出图路径指向 4 样本专属文件夹
sc.settings.figdir = "./figures_4_sample"

# 你的 marker 字典 (保持不变)
markers_core_separated = {
    "Neuron_general": ["Rbfox3", "Map2"],
    "Excitatory_Neuron": ["Slc17a7", "Slc17a6"],
    "Inhibitory_Neuron": ["Gad1", "Slc32a1"],
    "Astrocyte": ["Aqp4", "Gfap"],
    "Myeloid_macrophage": ["Spi1", "Cd68"],
    "Endothelial": ["Pecam1", "Cldn5"],
    "Ependymal": ["Foxj1", "Dnah5"],               
    "Choroid_plexus_like": ["Aqp1"],               
    "Oligodendrocyte_lineage": ["Olig2"],
}

markers_support_separated = {
    "Ependymal": ["Arl13b", "Cdh1", "S100b"],      
    "Choroid_plexus_like": ["Lama1", "Kdr"],       
    "Astrocyte": ["S100b", "Agt", "Clu", "Vim"],
    "Endothelial": ["Ocln", "Tjp1", "Scube1"],
    "Myeloid_macrophage": ["Vim"]
}

# 1. 获取所有独特的 leiden 簇编号 (字符串)
unique_clusters = adata_m.obs['leiden'].unique()
# 2. 转换为整数排序，再转回字符串，防止出现 '10' 排在 '2' 前面的情况
sorted_clusters = [str(x) for x in sorted([int(c) for c in unique_clusters])]

# 3. 将 leiden 列转为分类变量，使用动态生成的 sorted_clusters (4样本)
adata_m.obs['leiden'] = pd.Categorical(
    adata_m.obs['leiden'].astype(str), 
    categories=sorted_clusters, 
    ordered=True
)

# 4. 绘制核心 Marker 的原始簇分布
sc.pl.dotplot(
    adata_m, markers_core_separated, groupby='leiden', 
    standard_scale='var', use_raw=True, dot_max=0.5, show=False, 
    save='_markers_core_suggested.png'
)

# 5. 绘制辅助 Marker 的原始簇分布
sc.pl.dotplot(
    adata_m, markers_support_separated, groupby='leiden', 
    standard_scale='var', use_raw=True, dot_max=0.5, show=False, 
    save='_markers_support_suggested.png'
)

print(f"=== 初始 Dotplot 生成完毕！当前共有 {len(sorted_clusters)} 个簇 ({sorted_clusters[0]} 到 {sorted_clusters[-1]}) ===")
print("图表已保存至: ./figures_4_sample 目录下")

# ============================================================
# 保存最终排序好的、带有分群信息的 adata 对象
# ============================================================
# ① 覆盖保存 4 样本数据 (现在它的 Leiden 列已经排好序了)
save_path_4 = './adata_4_sample_annotated.h5ad'
adata_m.write_h5ad(save_path_4)
print(f"\n✅ 4样本数据 (已排序Leiden) 已保存至: {save_path_4}")

# ② 同步更新 2 样本的 Leiden 排序规则，并覆盖保存
adata_m_2.obs['leiden'] = pd.Categorical(
    adata_m_2.obs['leiden'].astype(str), 
    categories=sorted_clusters, 
    ordered=True
)
save_path_2 = './adata_2_sample_annotated.h5ad'
adata_m_2.write_h5ad(save_path_2)
print(f"✅ 2样本数据 (已排序Leiden) 已同步更新并保存至: {save_path_2}")

print("\n🎉 预处理与分群工作彻底结束！接下来您可以新建一个 Python 文件，专门做细胞类型注释和下游分析了！")




#%%
import pandas as pd
import scanpy as sc
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import os

# 创建专门的文件夹存放单细胞类型的空间图
os.makedirs('./figures_4_sample/cell_types_spatial', exist_ok=True)

print("\n" + "="*50)
print("=== 开始第一轮大类细胞注释与 Cluster 14 Z-score 精细分类 ===")
print("="*50)

# ============================================================
# 1. 第一轮初步大类注释映射 (根据最新 Dotplot 修改)
# ============================================================
cluster2type = {
    '0': 'Excitatory_Neuron',
    '1': 'Excitatory_Neuron',
    '2': 'Astrocyte',
    '3': 'Excitatory_Neuron',
    '4': 'Inhibitory_Neuron',
    '5': 'Inhibitory_Neuron',
    '6': 'Inhibitory_Neuron',
    '7': 'Inhibitory_Neuron',
    '8': 'Oligodendrocyte_lineage',
    '9': 'Inhibitory_Neuron',
    '10': 'Endothelial',
    '11': 'Excitatory_Neuron',
    '12': 'Inhibitory_Neuron',
    '13': 'Inhibitory_Neuron', 
    '14': 'Ependymal_and_Choroid_Mix', # 真正需要细分的群在这里
    '15': 'Inhibitory_Neuron',
    '16': 'Astrocyte',
    '17': 'Myeloid_macrophage'
}

# 检查当前数据里的 leiden 簇，确保全覆盖
adata_m.obs['cell_type'] = adata_m.obs['leiden'].map(cluster2type).astype('category')
print("✅ 第一轮大类细胞注释完成，Cluster 14 标记为待细分。")

# ============================================================
# 2. 提取 Cluster 14 进行细分
# ============================================================
adata_c14 = adata_m[adata_m.obs['leiden'] == '14'].copy()

# ============================================================
# 3. 终极优化：利用 Z-score 打分法对抗信号溢出
# ============================================================
print("\n=== 开始计算基因集打分并进行 Z-score 标准化 ===")
cp_set = ["Aqp1", "Ttr", "Kdr", "Lama1"]
ep_set = ["Foxj1", "Dnah5", "Arl13b", "Cdh1", "S100b"]

# 仅保留在数据中存在的基因
cp_set = [g for g in cp_set if g in adata_c14.var_names]
ep_set = [g for g in ep_set if g in adata_c14.var_names]

sc.tl.score_genes(adata_c14, gene_list=cp_set, score_name="score_CP", use_raw=True)
sc.tl.score_genes(adata_c14, gene_list=ep_set, score_name="score_Ependymal", use_raw=True)

adata_c14.obs['z_score_CP'] = stats.zscore(adata_c14.obs['score_CP'])
adata_c14.obs['z_score_Ependymal'] = stats.zscore(adata_c14.obs['score_Ependymal'])

# ============================================================
# 4. 基于 Z-score 进行身份判决
# ============================================================
bias_for_ep = 0.2 
adata_c14.obs["z_score_diff"] = adata_c14.obs['z_score_CP'] - (adata_c14.obs['z_score_Ependymal'] + bias_for_ep)

adata_c14.obs["refined_type"] = np.where(
    adata_c14.obs["z_score_diff"] > 0,
    "Choroid_plexus_like",
    "Ependymal"
)

# ============================================================
# 5. 将精细分类的结果更新回原始主对象 adata_m 中
# ============================================================
adata_m.obs['cell_type'] = adata_m.obs['cell_type'].astype(str)
update_indices = adata_c14.obs.index
adata_m.obs.loc[update_indices, 'cell_type'] = adata_c14.obs['refined_type'].values
adata_m.obs['cell_type'] = adata_m.obs['cell_type'].astype('category')
print("\n✅ 已成功将剥离好的 脉络丛 / 室管膜 细胞更新回主结构 adata_m！")

# ============================================================
# 6. 批量输出所有切片及所有细胞类型的空间映射图 (应用高对比度配色)
# ============================================================
slice_names = adata_m.obs['use_name'].unique()
cell_types = adata_m.obs['cell_type'].cat.categories.tolist()

high_contrast_colors = [
    '#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', 
    '#911eb4', '#46f0f0', '#f032e6', '#bcf60c', '#fabebe', 
    '#008080', '#e6beff', '#9a6324', '#800000', '#aaffc3', 
    '#808000', '#ffd8b1', '#000075', '#808080', '#000000'
]

print("\n=== 开始绘制：4张切片各自的【全脑细胞类型总图】 ===")
for slice_name in slice_names:
    adata_sub = adata_m[adata_m.obs['use_name'] == slice_name]
    fig, ax = plt.subplots(figsize=(8, 8))
    sc.pl.embedding(
        adata_sub,
        basis='spatial',
        color='cell_type',
        title=f"Spatial Cell Types - {slice_name} (All)",
        palette=high_contrast_colors,
        show=False,
        ax=ax
    )
    ax.set_aspect('equal')
    fig.savefig(f'./figures_4_sample/_spatial_celltype_ALL_{slice_name}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  - 已生成: {slice_name} 全景图")

print("\n=== 开始绘制：每种细胞在不同切片的【单独高亮空间分布图】 ===")
for slice_name in slice_names:
    adata_sub = adata_m[adata_m.obs['use_name'] == slice_name]
    
    for c_type in cell_types:
        safe_ctype = str(c_type).replace('/', '_').replace(' ', '_')
        
        fig, ax = plt.subplots(figsize=(8, 8))
        sc.pl.embedding(
            adata_sub,
            basis='spatial',
            color='cell_type',
            groups=[c_type],         
            na_color='#e0e0e0',      
            title=f"{c_type} in {slice_name}",
            palette=high_contrast_colors, 
            show=False,
            ax=ax
        )
        ax.set_aspect('equal')
        fig.savefig(f'./figures_4_sample/cell_types_spatial/_spatial_{safe_ctype}_{slice_name}.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

print("\n🎉 所有绘图操作完成！包含极高对比度配色方案的空间图已保存在 ./figures_4_sample/ 及 ./figures_4_sample/cell_types_spatial/ 目录中。")

# ============================================================
# 7. 【极其重要】保存拥有完整细胞注释的 4样本 h5ad 数据文件
# ============================================================
save_annotated_path = './adata_4_sample_final.h5ad'
adata_m.write_h5ad(save_annotated_path)
print(f"\n🏆 带有完整细胞类型名称的终极 4样本数据已安全保存至: {save_annotated_path}")
print("后续所有的高级分析（邻域分析、空间梯度分层等）请直接读取该文件！")





