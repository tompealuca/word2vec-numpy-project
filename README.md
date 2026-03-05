# word2vec-numpy
Implement the core training loop of word2vec in pure NumPy (no PyTorch / TensorFlow or other ML frameworks). The applicant is free to choose any suitable text dataset. The task is to implement the optimization procedure (forward pass, loss, gradients, and parameter updates) for a standard word2vec variant.



1. Add your corpus

Put your text file in data/text.txt.
Example: Tiny Shakespeare, WikiText-2, or any plain text.

2. Run the demo:

python demo.py



The script will:

Build vocabulary

Train the skip-gram model with negative sampling

Print loss per epoch

Show nearest neighbors for a sample word


3. Configuration

Adjust parameters in demo.py:

embedding_dim: Size of word embeddings (default: 100)

window_size: Context window around each center word (default: 2)

negative_k: Number of negative samples (default: 5)

epochs: Number of training passes (default: 10)

min_count: Minimum frequency for words to be included (default: 1–5)

subsample_t: Subsampling threshold for frequent words (default: 1e-5)