# Gemma feature chat

Chat with Gemma 4 E2B on your Mac while amplifying or suppressing its layer 17 features.

You need a Mac with Apple silicon, 8 GB of free disk space and [uv](https://docs.astral.sh/uv/getting-started/installation/). It was built on an M4 with 16 GB of memory. From this folder:

    uv run download.py   # once, about 6.8 GB; safe to stop and rerun
    uv run server.py     # then open http://localhost:8017

To watch the download at http://localhost:8019, run `uv run progress.py` in another terminal.

## How it works

- **Model:** `mlx-community/gemma-4-e2b-it-8bit`. Features come from `rhizomatous/gemma-loupe`, with labels from `../layer17_labels.csv` (failed and unclear ones are left out).
- **Amplifying:** each feature uses its 20 strongest example passages. The push is the difference between Gemma's average state on those passages, weighted by how strongly the feature fired, and on ordinary text. It is added at layers 10 to 20. Strength 1 is 5.5% of the state's size, and a whole mix is capped at 11%.
- **Why examples, not the autoencoder's own direction:** replies broke down before most topics appeared. Layers 15 and up reuse attention memory from earlier layers, so a push at layer 17 only directly affects the current token.
- **What fired:** the autoencoder's readings at layer 17, as a share of each feature's strongest recorded activation. The autoencoder was trained on the base model, so readings on chat are approximate.

New features take about half a second to prepare, then are saved in `../data/steer`.
