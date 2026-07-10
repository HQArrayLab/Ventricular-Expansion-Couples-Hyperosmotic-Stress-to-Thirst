# Ventricular-Expansion-Couples-Hyperosmotic-Stress-to-Thirst

Part 1: MATLAB ROI Extraction & Quantitative Analyzer (fig1_fig2_roi)
This analytical pipeline processes multi-frame time-lapse fluorescence image sequence stacks (.mat format). It applies targeted contrast enhancement to dynamically shifting tissue regions, and performs morphometric profiling as well as temporal signal extraction within user-defined Regions of Interest (ROIs).

1. File Descriptions
ROI_extraction.m:
Automatically matches and loads raw time-lapse .mat image sequences from the workspace directory.
Generates a normalized mean intensity projection from the first 500 frames, applies custom histogram stretching, and prompts an interactive GUI for manual polygonal ROI selection.
Extracts raw temporal pixel trajectories while exporting dynamic-range normalized, high-contrast video sequences (.avi).
ROI_analyzer.m:
Identifies connected components within pre-established masks after manual delineation of target ventricular regions.
Computes spatial morphometrics: local pixel densities, actual physical Area, and boundary Perimeter.
Saves visualization plots as interactive MATLAB figures (.fig) and exports structured tables directly into Excel spreadsheets (.xlsx).
2. Requirements & Usage
Execution Environment: MATLAB R2021a or later.
Required Toolboxes: Image Processing Toolbox, Signal Processing Toolbox.
How to Run:
Run ROI_extraction.m first. When the interactive window pops up, use the mouse pointer to click and trace the target boundaries (double-click to close and save the ROI selection).
Run ROI_analyze.m next to compute, visualize, and export the morphometric and quantitative statistical indicators.

Part 2: Cellpose Cell Segmentation & Baseline-Relative Depth Profiling (fig3_nucleus)
This pipeline leverages the Cellpose deep-learning framework to perform high-fidelity segmentation of cells or nuclei. It quantitatively maps cellular spatial metrics—such as local cell density and channel-specific fluorescent marker intensities—as a continuous function of physical distance (Depth) relative to user-defined anatomical baselines (e.g., ventricular surface, tissue boundaries).

1. File Descriptions
deepth_V2_merged_analyze_replot.py:
Invokes the Cellpose neural network model (supporting active GPU acceleration) to perform high-precision boundary segmentation on multi-channel .tif confocal images.
Integrates dual interactive GUI utilities:
MultiROISelector: Allows manual drawing of closed polygons to constrain downstream analysis to specific tissue/lesion domains.
MultiPolylineClickSelector: Enables interactive click-to-draw mapping of open, complex anatomical baselines (e.g., the ependymal lining of ventricles).
Automatically calculates orthogonal spatial depth vectors from cellular centroids to the baseline polyline, assigns cells into discrete physical distance intervals (Binning), and automatically plots/saves spatial distribution curves representing "Cell Density vs. Depth" and "Fluorescence Intensity vs. Depth."
2. Environment Setup
Since this script does not rely on an external requirements file, you can set up a dedicated Python 3.10 virtual environment and install all core dependencies directly using:

bash
# Create and activate the conda environment
conda create -n cellpose_env python=3.10 -y
conda activate cellpose_env

# Install Cellpose, PyTorch (with CUDA support for GPU acceleration), and essential plotting libraries
pip install cellpose torch torchvision torchaudio opencv-python matplotlib numpy scipy

Part 3: MERFISH Spatial Layering & Gradient Profiling (fig4_spatial_transcriptome)
This pipeline profiles spatial transcriptomics (MERFISH) datasets. By establishing a baseline of specific anatomical boundaries (such as the third ventricle or outer ependymal lining), it programmatically constructs outward, multi-tiered concentric spatial bands to evaluate single-cell gene expression gradients and spatial heterogeneity.

The source directory fig4_spatial_transcriptome/ contains both the core upstream data integration pipeline and the downstream spatial gradient analysis.

1. File Descriptions
1_sample_4_harmony_analisis.py:
Upstream Processing & Integration: Serves as the preprocessing and integration script to generate the benchmark single-cell object (adata_4_sample_final.h5ad).
Batch-Effect Correction: Integrates multiple raw MERFISH samples, applies standard quality control (QC), normalization, and log-transformation via scanpy.
Harmony Alignment: Invokes the Harmony integration algorithm to robustly correct for batch effects across distinct samples/slices, preserving biological variance.
Clustering & Dim-Reduction: Performs highly resolved neighborhood graph construction, UMAP dimensional reduction, and unsupervised clustering (Leiden) to define cellular identities.
1_layers_merfish.py:
Spatial Spatial Partitioning: Ingests the Harmony-integrated MERFISH single-cell spatial dataset (adata_4_sample_final.h5ad).
Boundary Integration: Seamlessly and non-interactively imports pre-defined anatomical boundary coordinate matrices (e.g., boundary_MultiROI_v4_0.15M-0.71mm.csv) without requiring manual GUI prompts during runtime.
Concentric Band Construction: Programmatically projects outward and constructs consecutive, multi-tiered concentric spatial bands with customizable, high-resolution physical intervals (e.g., 380 μm).
Gradient Expression Mapping: Quantifies and visualizes spatial expression gradients of key mechanosensitive and osmotic ion channel genes (such as Kcnk2, Kcnk10, Trpv4, Piezo1, Piezo2, and Tmem63b) at single-cell resolution across successive spatial layers.
2. Environment Setup
You can set up a dedicated Python 3.9 environment for spatial analysis and install all necessary single-cell libraries using:

bash
# Create and activate the conda environment
conda create -n merfish_env python=3.9 -y
conda activate merfish_env

# Install Scanpy, Harmony-pytorch, and essential data-science packages
pip install scanpy harmony-pytorch matplotlib numpy pandas seaborn anndata
