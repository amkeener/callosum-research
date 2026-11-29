# Freeze subset (2026-11-03)

The result summaries that `writeup/make_figures.py` reads to build every figure and table in
`writeup/04-main-paper.md`, copied unchanged from the project's 2026-11-03 results freeze (private git
`2939f7b95702`). The paper's "Source:" lines name these paths. Only the files the figure script opens are here
(48 files, about 2.4 MB); checkpoints, datasets and per-item prediction files are not.

Rebuild the tables (and the plots, with matplotlib installed):

    python3 writeup/make_figures.py --freeze freeze --out writeup/figures

Later results (2026-11-04 onward) are under `experiments/`, next to the README that reports them.
