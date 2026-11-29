# Mini GPT from Scratch

I'm building a small decoder-only language model in PyTorch to learn how a model uses earlier characters to predict the next one. The project currently has a character tokenizer, a next-character prediction baseline, and a separately tested causal self-attention head.

## What works

| Component | What I implemented |
| --- | --- |
| [Character tokenizer](tokenizer.py) | Builds a vocabulary by sorting the distinct characters in a text. Encodes characters as integer IDs, decodes IDs back to text, and uses `<UNK>` for unseen characters. |
| [Training examples](data.py) | Turns a sequence of IDs into overlapping input and target windows. For example, the first three-character input from `banana!` is `ban`, and its target is `ana`. Each target is one character ahead. |
| [Prediction baseline](model.py) | `SimpleLanguageModel` adds a character embedding and a position embedding, then uses a linear layer to produce one score per possible next character at each position. |
| [Causal self-attention](attention.py) | `CausalSelfAttentionHead` projects token vectors into queries, keys, and values with trainable weights. It scales the query–key scores, masks future positions before softmax, and uses the resulting weights to combine values. It accepts a single sequence or a batch. |

The baseline and the head have separate entry points. The baseline scores each position using its character and position. The head can draw on earlier positions, but connecting it to the baseline's prediction path is a later milestone.

## Run the tests

Use a Python environment with PyTorch installed. From the repository root, run:

```shell
python -m unittest discover -s tests -v
```

On Windows, if the project's virtual environment already exists, you can use its Python directly:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The suite covers character IDs and unknown characters, the exact inputs and targets of a sliding window, embedding and prediction shapes, and attention outputs. Two checks illustrate what the attention head guarantees on the test examples:

- **Causality.** At the first position, only the first character is visible. The test compares the head's output there with that character's own projected value. A separate example checks the expected numbers at both positions when the mask is on. [Head test](tests/test_qkv.py) · [Mask test](tests/test_attention.py)
- **Batch independence.** The test stacks two three-token sequences, runs the head once, and checks the output shape `(2, 3, 2)`. It then runs each sequence alone through the same head and compares every output value with its corresponding batch result. [Batch test](tests/test_qkv.py)

Verified on November 29, 2026 at commit `80b6ef3`, using the local working tree: **17 tests passed**.

## Local experiments and remaining work

A local scratch script fits the embedding baseline to the three predictions in `ban` → `ana` with cross-entropy loss and gradient descent. This experiment uses the same example for fitting and inspection. The committed test suite runs independently of the scratch scripts.

Next steps are to combine several attention heads, add the feed-forward layers, residual connections and normalization that form a decoder block, and connect the blocks to the prediction layer. End-to-end decoder training, evaluation on held-out text, and character-by-character generation are still planned.
