import numpy as np
from word2vec.dataset import Word2VecDataset
from word2vec.model import SkipGramNegSampling
from word2vec.trainer import Trainer
from word2vec.utils import cosine_similarity


def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def nearest(word, model, dataset, top_k=5):
    idx = dataset.vocab[word]
    emb = model.get_embeddings()

    similarities = [
        cosine_similarity(emb[idx], emb[i])
        for i in range(len(dataset.vocab))
    ]

    sorted_idx = np.argsort(similarities)[::-1]

    for i in sorted_idx[1:top_k+1]:
        print(dataset.index2word[i])


if __name__ == "__main__":

    text = load_text("data/text.txt")

    dataset = Word2VecDataset(
        text,
        window_size=2,
        min_count=5   # <-- IMPORTANT
    )

    model = SkipGramNegSampling(
        vocab_size=len(dataset.vocab),
        embedding_dim=200
    )

    # -------------------------------
    # SANITY CHECK START
    # -------------------------------
    center, context = next(dataset.generate_pairs())
    neg = dataset.sample_negatives(5)
    loss, grad_v, grad_u_o, grad_u_k = model.forward_backward(center, context, neg)

    print("SANITY CHECK:")
    print("Loss:", loss)
    print("grad_v norm:", np.linalg.norm(grad_v))
    print("grad_u_o norm:", np.linalg.norm(grad_u_o))
    print("grad_u_k norm:", np.linalg.norm(grad_u_k))
    # -------------------------------
    # SANITY CHECK END
    # -------------------------------

    trainer = Trainer(model, dataset, epochs = 10)
    trainer.train()

    nearest("king", model, dataset)