from tqdm import tqdm
import numpy as np


class Trainer:

    def __init__(self, model, dataset,
                 negative_k=5,
                 lr=0.005,
                 epochs=3):

        self.model = model
        self.dataset = dataset
        self.negative_k = negative_k
        self.lr = lr
        self.initial_lr = lr
        self.epochs = epochs

    def train(self):

        total_steps = len(self.dataset.tokens)
        step = 0

        for epoch in range(self.epochs):

            total_loss = 0

            for center, context in tqdm(
                    self.dataset.generate_pairs()):

                neg_indices = self.dataset.sample_negatives(
                    self.negative_k
                )

                loss, grad_v, grad_u_o, grad_u_k = \
                    self.model.forward_backward(
                        center, context, neg_indices
                    )

                self.model.update(
                    center, context, neg_indices,
                    grad_v, grad_u_o, grad_u_k,
                    self.lr
                )

                total_loss += loss

                step += 1
                self.lr = self.initial_lr * (
                    1 - step / (total_steps * self.epochs)
                )

            print(f"Epoch {epoch+1} Loss: {total_loss:.4f}")