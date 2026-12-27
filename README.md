# Gemma neurons

Labels for 7,000 features in layer 17 of Gemma 4 E2B. Explore 6,256 of them on a map, or turn them up or down in a chat.

- **Map:** [neurons.11123334.xyz](https://neurons.11123334.xyz)
- **Chat:** runs on a Mac with Apple silicon. [Set it up](https://neurons.11123334.xyz/chat/), or see [`chat/`](chat/README.md) for how it works.

## What's here

- `layer17_labels.csv`: every label, with its type, confidence and blind test result. The 744 marked `failed` or `unclear` aren't used in the map or chat.
- `chat/`: the chat server and page.
- `map/site/`: the map, as a static site. To run it locally: `python3 -m http.server -d map/site 8000`.
- `scripts/`: sampling, blind testing and map building. [CLAUDE.md](CLAUDE.md) explains the steps.

Some examples on the map contain explicit web text.

The raw data and labelling runs aren't included. `chat/download.py` fetches the example passages and autoencoder that the scripts need.

## Licence and credits

The code and labels are under [GPLv3](LICENSE).

The features and example passages come from [gemma-loupe](https://huggingface.co/rhizomatous/gemma-loupe) by viv shaw (MIT). The chat downloads [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it), as [converted by mlx-community](https://huggingface.co/mlx-community/gemma-4-e2b-it-8bit). Gemma has its own licence.
