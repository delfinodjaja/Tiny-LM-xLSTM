# Tiny-LM-xLSTM

Small xLSTM language models trained from scratch on an RTX 5050 laptop GPU, using ~1B tokens from [ecreeth/1b-smollm-corpus](https://huggingface.co/datasets/ecreeth/1b-smollm-corpus). This repo holds the model and inference code. The weights and tokenizer are on Hugging Face.


## Models

| Model | Parameters | Weights |
|---|---|---|
| Tiny-LM-xLSTM-21M-base | ~21M | [Hugging Face] (https://huggingface.co/delfinodjaja123/Tiny-LM-xLSTM-21M-base) |
| Tiny-LM-xLSTM-50M-base | 52.1M | [Hugging Face] (https://huggingface.co/delfinodjaja123/Tiny-LM-xLSTM-50M-base) |

## Quick start

```bash
git clone https://github.com/delfinodjaja/Tiny-LM-xLSTM
cd Tiny-LM-xLSTM
pip install -r requirements.txt
python inference.py yourname/Tiny-LM-xLSTM-50M-base "The water cycle begins when"
```

The weights download automatically on the first run.

| Option | Default | Meaning |
|---|---|---|
| `--max-new-tokens` | 120 | Length of the output |
| `--temperature` | 0.8 | Higher is more random, 0 is greedy |
| `--top-k` | 50 | Sample from the k most likely tokens, 0 turns it off |
| `--repetition-penalty` | 1.1 | 1.0 turns it off |

## Results

Zero-shot accuracy (%) with lm-eval.

| Task | 21M | 50M |
|---|---|---|
| BLiMP | 72.0 | 75.0 |
| HellaSwag | 27.5 | 27.7 |
| PIQA | 57.8 | 60.7 |
| ARC-Easy | 41.1 | 47.1 |
| WinoGrande | 50.2 | 50.8 |
| LAMBADA | 12.7 | 20.1 |
| BoolQ | 49.4 | 56.7 |
| SciQ | 67.0 | 73.4 |

## Files

| File | Purpose |
|---|---|
| `inference.py` | Generate text from a prompt |
| `modeling_mlstm.py` | Model architecture |
| `configuration_mlstm.py` | Model configuration |

## Limitations

- Often states false things. Do not rely on it for facts.
- Can fall into repetitive loops.
- Context is limited to 512 tokens.
- English only and not safety tested.

Training code is not included.

## Credits

Training data: [ecreeth/1b-smollm-corpus](https://huggingface.co/datasets/ecreeth/1b-smollm-corpus), a ~1B token subset of [SmolLM-Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) by Hugging Face. About 87% is FineWeb-Edu and 13% is Cosmopedia v2. The dataset is licensed ODC-By.

## License

Apache 2.0. See `LICENSE`.
