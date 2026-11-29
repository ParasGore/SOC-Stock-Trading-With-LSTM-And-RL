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
        self.input_vocab = 10                  # digits 0-9
        self.output_vocab = 9 * (2 * K + 1) + 1  # window of 2K+1 digits, each at most 9

        self.embedding = nn.Embedding(self.input_vocab, d_model)
        # bidirectional by hand: one forward and one backward cell per layer.
        # layer 0 takes d_model inputs, deeper layers take the concatenated 2*d_model
        self.fwd_cells = nn.ModuleList()
        self.bwd_cells = nn.ModuleList()
        self.in_proj = nn.ModuleList()
        for i in range(num_layers):
            # project the input to d_model so the same square cell works for every layer
            self.in_proj.append(nn.Identity() if i == 0 else nn.Linear(2 * d_model, d_model))
            self.fwd_cells.append(RNNCell(d_model))
            self.bwd_cells.append(RNNCell(d_model))
        self.fc = nn.Linear(2 * d_model, self.output_vocab)

    def forward(self, x):
        """
        x: (B, T) -> Integer tokens
        returns: 
        logits of shape (B, T, output_vocab) [note: do not apply softmax, since that is handled by the loss function internally]
        """        
        h = self.embedding(x)                              # (B, T, d)
        for proj, fwd, bwd in zip(self.in_proj, self.fwd_cells, self.bwd_cells):
            h_in = proj(h)
            h_f = run_layer(fwd, h_in)                     # sees x_0..x_t
            h_b = run_layer(bwd, h_in, reverse=True)       # sees x_t..x_T  (the "future" part of the window)
            h = torch.cat([h_f, h_b], dim=-1)              # (B, T, 2d)
        return self.fc(h)
