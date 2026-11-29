import torch
import torch.nn as nn
import math

class RNNCell(nn.Module):
    def __init__(self, dim):
        super().__init__()
        
        self.W = nn.Linear(dim, dim, bias=False)   # hidden -> hidden
        self.U_b = nn.Linear(dim, dim, bias=True)  # input  -> hidden (+ bias b)
        self.activation = nn.Tanh()
        self.V_c = nn.Linear(dim, dim, bias=True)  # hidden -> output (+ bias c)

    def forward(self, x, hidden_prev):
        """
        Processes a single time step.
        x: (B, input_dim)
        hidden_prev: (B, hidden_dim)
        out: (B, hidden_dim)
        """
        # FIX: the old version just added x to h (no weights, no non-linearity),
        # so nothing in the recurrence could actually be learned.
        # h_t = tanh(W h_{t-1} + U x_t + b),  o_t = V h_t + c
        hidden = self.activation(self.W(hidden_prev) + self.U_b(x))
        out = self.V_c(hidden)
        return hidden, out


class RNNModel(nn.Module):
    def __init__(self, d_model=64, num_layers=2):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.input_vocab = 10   # FIX: digits are 0-9 -> 10 tokens, not 9
        self.output_vocab = 226 # FIX: sums go from 0 to 25*9 = 225 -> 226 classes

        self.embedding = nn.Embedding(self.input_vocab, d_model)

        self.layers = nn.ModuleList([
            RNNCell(d_model)
            for _ in range(num_layers)
        ])

        # FIX: in/out features were swapped - we map d_model -> output_vocab
        self.fc = nn.Linear(d_model, self.output_vocab)

    def forward(self, x):
        """
        x: (B, T) -> Integer tokens
        returns: 
        logits of shape (B, T, output_vocab) [note: do not apply softmax, since that is handled by the loss function internally]
        """ 
        B, T = x.shape
        
        # 1. Embed tokens: (B, T) -> (B, T, d_model)
        x = self.embedding(x)

        # 3. Manual Recurrence Loop (Sequential processing)
        for layer in self.layers:
            out = []

            # 2. Initialize hidden state with zeros
            h_t = torch.zeros(B, self.d_model, device=x.device)
            
            for t in range(T):
                x_t = x[:, t, :] # FIX: time is dim 1, the old x[:, :, t] sliced a feature instead
                h_t, o_t = layer(x_t, h_t)
                out.append(o_t)

            out = torch.stack(out, dim=1)   # (B, T, d_model)
            x = out                         # FIX: output of this layer is the input of the next one

        # 5. Project to output vocab: (B, T, 226)
        # FIX: use the RNN output (not the embeddings) and don't .detach() -
        # detach cut the graph so no gradient ever reached the RNN
        out = self.fc(out)
        
        return out
