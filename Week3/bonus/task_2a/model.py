import torch
import torch.nn as nn
import math

# NOTE: Feel free to create more classes and functions if you like. 

class RNNCell(nn.Module):
    """h_t = tanh(W h_{t-1} + U x_t + b) - written by hand instead of nn.RNN"""
    def __init__(self, dim):
        super().__init__()
        self.W = nn.Linear(dim, dim, bias=False)
        self.U_b = nn.Linear(dim, dim, bias=True)

    def forward(self, x, h_prev):
        return torch.tanh(self.W(h_prev) + self.U_b(x))


def run_layer(cell, x, reverse=False):
    """unrolls one cell over time. x: (B, T, d) -> (B, T, d)"""
    B, T, d = x.shape
    h = torch.zeros(B, d, device=x.device)
    steps = range(T - 1, -1, -1) if reverse else range(T)
    outs = [None] * T
    for t in steps:
        h = cell(x[:, t, :], h)
        outs[t] = h
    return torch.stack(outs, dim=1)


class RNNModel(nn.Module):
    def __init__(self, K, d_model=64, num_layers=2):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers

        # TODO: Define the parameters and the vocabulary sizes as you like
        self.input_vocab = 10              # digits 0-9
        self.output_vocab = 2 * 9 + K + 1  # y = 2x + K, so the max is 18 + K

        self.embedding = nn.Embedding(self.input_vocab, d_model)
        self.cells = nn.ModuleList([RNNCell(d_model) for _ in range(num_layers)])
        self.fc = nn.Linear(d_model, self.output_vocab)

    def forward(self, x):
        """
        x: (B, T) -> Integer tokens
        returns: 
        logits of shape (B, T, output_vocab) [note: do not apply softmax, since that is handled by the loss function internally]
        """        
        h = self.embedding(x)             # (B, T, d)
        for cell in self.cells:
            h = run_layer(cell, h)        # left -> right
        return self.fc(h)
