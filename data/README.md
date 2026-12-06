# Data

Tracked artefacts:

- `bpe.json` — a 512-token byte-level BPE vocabulary trained on the first
  120,000 characters of TinyShakespeare. Regenerate with:

  ```bash
  gpt2-bpe --input data/raw/tinyshakespeare.txt --vocab-size 512 \
           --max-chars 120000 --output data/bpe.json
  ```

Not tracked, because they are reproducible:

- `raw/` — the downloaded corpus (`gpt2-data`).
- `processed/` — `train.bin`, `val.bin` and `meta.json`
  (`gpt2-data`).

The binary splits are a deterministic 90/10 cut of the corpus, so a fresh
checkout regenerates byte-identical files.
