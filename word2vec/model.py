import numpy as np
from .utils import sigmoid


class SkipGramNegSampling:

    def __init__(self, vocab_size, embedding_dim):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Xavier initialization
        limit = 1 / embedding_dim
        self.W_in = np.random.uniform(
            -limit, limit, (vocab_size, embedding_dim)
        )
        self.W_out = np.random.uniform(
            -limit, limit, (vocab_size, embedding_dim)
        )

    def forward_backward(self, center_idx, context_idx, neg_indices):

        v_c = self.W_in[center_idx]
        u_o = self.W_out[context_idx]
        u_k = self.W_out[neg_indices]

        # ----- Positive -----
        pos_dot = np.dot(u_o, v_c)
        pos_sig = sigmoid(pos_dot)

        # ----- Negative -----
        neg_dot = np.dot(u_k, v_c)
        neg_sig = sigmoid(neg_dot)

        # ----- Loss -----
        loss = -np.log(pos_sig + 1e-9) \
            - np.sum(np.log(sigmoid(-neg_dot) + 1e-9))

        # ----- Gradients -----
        grad_v = (pos_sig - 1) * u_o \
                + np.dot(neg_sig, u_k)

        grad_u_o = (pos_sig - 1) * v_c

        grad_u_k = neg_sig[:, None] * v_c

        return loss, grad_v, grad_u_o, grad_u_k

    def update(self, center_idx, context_idx, neg_indices,
               grad_v, grad_u_o, grad_u_k, lr):

        self.W_in[center_idx] -= lr * grad_v
        self.W_out[context_idx] -= lr * grad_u_o
        self.W_out[neg_indices] -= lr * grad_u_k

    def get_embeddings(self):
        return self.W_in