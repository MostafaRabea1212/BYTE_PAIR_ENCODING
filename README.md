# 🔤 Byte Pair Encoding (BPE) Tokenizer — From Scratch

A clean, from-scratch Python & Jupyter Notebook implementation of **Byte Pair Encoding (BPE)**, the subword tokenization algorithm at the core of modern Large Language Models (LLMs).

## ✨ What's Inside

- **`BYTE_PAIR_ENCODING_.ipynb`** — Step-by-step BPE algorithm implementation:
  - Character/byte vocabulary initialization
  - Iterative adjacent pair frequency counting & merging
  - Encoding text into token IDs and decoding back to text
  - Experiments on toy corpora and real text datasets
- **`Data/`** — Sample corpora and tokenizer artifacts:
  - `toy.txt` — Minimal test text for tracing merges step-by-step
  - `the-verdict.txt` — Literary text corpus for training & testing
  - `encoder.json` & `vocab.bpe` — Reference BPE vocabulary & merge rules

## 🚀 Running the Notebook

```bash
git clone https://github.com/MostafaRabea1212/BYTE_PAIR_ENCODING.git
cd BYTE_PAIR_ENCODING
jupyter notebook BYTE_PAIR_ENCODING_.ipynb
```

## 👤 Author

**Mostafa Rabea Shabaan** — [Portfolio](https://mostafarabea1212.github.io) · [GitHub](https://github.com/MostafaRabea1212)
