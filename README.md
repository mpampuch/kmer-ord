# kmer-ord

## A tool for pre-assembly deconvolution of complex genomic mixtures using dimensionality reduction of k-mer profiles

This repository provides a reference-free workflow for deconvoluting long-read sequencing datasets prior to genome assembly. The approach uses k-mer frequency profiles combined with dimensionality-reduction (DR) methods to partition sequencing reads into genome-specific bins without relying on reference databases or trained models.

`kmer-ord` employs modern DR techniques, including t-SNE, UMAP, TriMAP, PacMAP, and LocalMAP, to allow to effectively separate reads originating from multiple eukaryotic nuclear genomes, organelles, symbionts, and associated microbial communities. Local-structure-preserving methods (e.g. UMAP, t-SNE) often resolve reads along continuous trajectories corresponding to chromosomal structure, while global-structure-preserving methods (e.g. TriMAP) are well suited for distinguishing species-level differences in complex samples.

The resulting bins can be assembled independently (“bin-then-assemble”), enabling targeted genome reconstruction and improved assembly quality from mixed or symbiotic samples where physical separation is impractical.

Documentation and tutorials for kmer-ord https://fdboever.github.io/kmer-ord-docs/

## Overview

![Workflow overview](images/overview.png)

## Install

### 1. Clone the repository

```bash
git clone <repo-url>
cd kmer-ord
```

### 2. Create a fresh conda environment

Option A (recommended): use the provided `environment.yml`

```bash
conda env create -f environment.yml
conda activate kmerord-env
```

Option B: manual setup

```bash
conda create -n kmerord-env python=3.11 -c conda-forge
conda activate kmerord-env

conda install -c conda-forge numpy pandas scikit-learn umap-learn pacmap numba llvmlite biopython typer libspatialite python-igraph hnswlib hdbscan scipy leidenalg matplotlib seaborn setuptools==65.5.0
```

Tip: You can replace `conda` with `mamba` for faster installs.

### 3. Install the package

First ensure you are inside the kmer-ord directory, and activated the conda environment

For users

```bash
pip install .
```

For developers (editable install with test dependencies)

```bash
pip install -e ".[dev]"
```

Run the test suite with `pytest`. Per-stage RAM/time benchmarks can be run
with `python benchmarks/run_benchmarks.py run --tier small`.

### 4. Set up external tools and databases

Finally, use kmer-ord to set up internal environments for external tools and downloading rRNA databases (this can take a while, so consider grabbing yourself a coffee)

```bash
kmer-ord setup
```

### 5. Verify installation

```bash
kmer-ord --help
```

## Usage

### Logs and benchmarks

Every command writes the same three things to its output folder (for `visualise` and `inject`, the folder of the database unless `--output` is given):

- `kmer-ord.log`: a timestamped copy of everything printed. It starts with the command line, version, host, the CPUs and memory available to the job, and ends with a stage summary, the runtime, peak memory and the exit status, also when the command fails.
- `benchmarking/benchmark_log.tsv`: wall time, CPU time and peak RAM per stage (and per inner step), in raw seconds and bytes. Each command adds one `<command>_total` row for the whole run.
- `benchmarking/benchmark_hr_log.tsv`: the same rows with byte columns scaled to B/KB/MB/GB/TB/PB.

### Interactive binning

```bash
kmer-ord bin --db out/kmerord.sqlite --output out/bins --host 127.0.0.1 --port 8050
```

- `--threads` sets the reader threads used when exporting bins (default: the CPUs available to the job, at most 4). Threads help when the database is not already in the page cache; on a fully cached database one or two threads are as fast.
- `--export-chunk-size` sets how many reads are fetched per query during export (default 900).
- `--no-cache` turns off the in-memory copy of embedding coordinates and used feature columns. With the cache, only the first plot update reads the database.

Exported bins are streamed to disk, so export memory does not depend on the size of a bin. Each bin is written as `<bin>.csv` plus `<bin>.fastq` (when every read has qualities) or `<bin>.fasta`. A file being written has a `.partial` suffix until it is complete.

The session log `<output>/kmer-ord.log` records each plot update, inspect, bin creation and export in plain words, and `<output>/benchmarking/` holds one row per plot update and per exported bin.

A bin can be renamed before export: edit its name in the bin list and press Enter.

To make rDNA reads easier to see, set "rDNA Style" to "Highlight rDNA reads", colour by an `rdna_*` column and press Update Plots. Other reads become faint small dots and rDNA reads are drawn larger, with counts of the displayed reads in the legend; "rDNA Point Size" sets how large. Filters do not change a group's colour. Other columns, and the default "Standard" style, are drawn as before.

#### Screened embedding versions

When the project was run with `--screen_params`, each embedding selected under "Coordinate Systems" gets a "hyperparameters" picker listing `default` and every screened combination (for example `n_neighbors=10 · FP_ratio=0.1`). Each chosen version is drawn as its own panel, and a bin can be drawn on any of them. The bin list and the log record which version a bin was drawn on.

The binner takes a screened version from the database when it is stored there, and otherwise reads its TSV from `dr/<normalisation>/<method>/parameter_screen/` beside the database (or under `--screen-root`). Bins export the same reads either way.

- By default nothing is added to the database and the TSV files are read on demand.
- `kmer-ord project --screen_params --screen-to-db` (also `build-db` and `clustering`) stores the screened versions in the database when it is built.
- `kmer-ord bin --import-screen` stores the versions that are not in an existing database yet, once, before the app starts.

Stored versions are indexed POINT columns of `coordinates`, listed in the `screen_embeddings` table. They cost about 115 bytes per read per version: importing 70 versions for 437k reads took 3 minutes and grew a 13.9 GB database by 3.6 GB.

#### Embedding hyperparameters

Every embedding kmer-ord makes gets a record of its hyperparameters, so the values behind a `default` embedding are never a guess:

- **Record file:** `<embedding>.params.json` beside each embedding TSV, for the default embedding in `dr/<normalisation>/<method>/` and for every screened one in `parameter_screen/`. It holds the scale preset asked for and the one used (`--scale auto` picks a preset from the number of sequences), the values kmer-ord set, the full settings the fitted model reports (library defaults included), the library version and the kmer-ord commit.
- **Database:** `build-db` copies the records of the embeddings it stores into the `embedding_params` table.
- **Logs:** the embedding step prints the preset and all settings, and the `input_args` column of `benchmarking/benchmark_log.tsv` carries them for each embedding row.
- **Binner:** the picker's first entry reads `default (n_neighbors=200 · FP_ratio=5)`, naming the method's two screened parameters. Panel titles, the bin list and `kmer-ord.log` use the same name, and hovering a picker entry shows every setting. An embedding made before records existed reads `default (not recorded)`.
- **Static plots:** `visualise` writes `plots/embeddings/embedding_hyperparameters.tsv`, one row per embedding.

### Static plots

```bash
kmer-ord visualise --db out/kmerord.sqlite                      # plots/ beside the database
kmer-ord visualise --db /data/kmerord.sqlite --output plots_run # database read in place
```

Each rDNA column also gets a readable version beside the standard plot, `<method>_by_rdna_<rank>_highlight.png`. Reads without rDNA are faint single pixels and rDNA reads are larger coloured points, with read counts in the legend. The eight largest groups have their own colour, the same in every method; smaller ones share a grey "other", and rDNA reads without a label at that rank are listed as "no family", "no genus" and so on. The standard plot still lists every group.

When the database also holds Tiara's `class_combined`, `visualise` adds views of the two annotations together. They need no extra option and replace nothing:

| File | Shows |
|---|---|
| `embeddings/<method>/<method>_by_rdna_<rank>_highlight_tiara_hist.png` | rDNA reads over every read coloured by Tiara class, with summed read length along both axes |
| `embeddings/<method>/<method>_by_rdna_<rank>_highlight_tiara_gc_hist.png` | the same, with the space around the reads shaded by the mean GC of the reads nearby |
| `embeddings/<method>/<method>_tiara_class_panels.png` | one map per Tiara class |
| `embeddings/<method>/<method>_gc_and_length.png` | the map coloured by GC and by read length |
| `embeddings/tiara_vs_rdna_order.png` | how many reads of each rDNA group fall in each Tiara class |
| `embeddings/gc_length_by_tiara_class.png` | GC against read length, per class |
| `param_screen/<normalisation>/<method>/<method>_by_rdna_<rank>_highlight_tiara_hist.png` | the parameter screen on Tiara's map, all histograms on one log scale |
| `param_screen/.../<method>_by_rdna_<rank>_highlight_tiara_gc_hist.png` | the same, with the GC shading |

In these plots an rDNA read is a circle when SILVA classified it and a triangle when PR2 did (`rdna_taxonomy_source`).

`--output` writes `plots/`, the log and the benchmarks to another folder, so a workflow does not have to copy a large database next to its outputs. `--screen-root` names the folder that holds `dr/<normalisation>/<method>/parameter_screen` when it is not the database folder.

Large-matrix recipe — PCA-pre with IncrementalPCA before DR:

```bash
kmer-ord project -i reads.fastq -o out --pca-pre --keep-pcs 50 --pca-pre-method ipca
```
