"""Model architectures, copied verbatim from notebooks/04_bangla_train_evaluate.ipynb.

Do not rename layers or change shapes: the exported weights are loaded with strict=True.
"""
import math

import torch
import torch.nn as nn

PAD, START, END, UNK = 0, 1, 2, 3


class LSTMCaptioner(nn.Module):
    def __init__(self, vocab_size, feat_dim=2048, embed_dim=512, hidden_dim=512, dropout=0.5):
        super().__init__()
        self.img_proj = nn.Sequential(nn.Linear(feat_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.init_h = nn.Linear(hidden_dim, hidden_dim)
        self.init_c = nn.Linear(hidden_dim, hidden_dim)
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def init_state(self, f):                      # image vector -> first LSTM memory
        v = self.img_proj(f)
        return torch.tanh(self.init_h(v)).unsqueeze(0), torch.tanh(self.init_c(v)).unsqueeze(0)

    def forward(self, f, words_in):               # used in training (teacher forcing)
        h, _ = self.lstm(self.drop(self.embed(words_in)), self.init_state(f))
        return self.out(self.drop(h))             # (B, T, vocab) scores

    def step(self, word, state):                  # used when generating: one word at a time
        h, state = self.lstm(self.embed(word).unsqueeze(1), state)
        return self.out(h.squeeze(1)), state


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=64):
        super().__init__()
        pos_ = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos_ * div), torch.cos(pos_ * div)
        self.register_buffer("pe", pe)
    def forward(self, x):                           # x: (B, T, d)
        return x + self.pe[: x.size(1)]


class DecoderLayer(nn.Module):
    def __init__(self, d, heads, ff, p):
        super().__init__()
        self.self_attn  = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(p), nn.Linear(ff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(p)

    def forward(self, x, regions, causal_mask, pad_mask=None, want_attn=False):
        h = self.n1(x)
        x = x + self.drop(self.self_attn(h, h, h, attn_mask=causal_mask, key_padding_mask=pad_mask, need_weights=False)[0])
        h = self.n2(x)
        a, w = self.cross_attn(h, regions, regions, need_weights=want_attn)    # w: (B, T, 49) averaged over heads
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.n3(x)))
        return x, w


class TransformerCaptioner(nn.Module):
    def __init__(self, vocab_size, feat_dim=2048, d=512, heads=8, layers=3, ff=2048, p=0.3):
        super().__init__()
        self.img_proj = nn.Sequential(nn.Linear(feat_dim, d), nn.ReLU(), nn.Dropout(p))
        self.region_pos = nn.Parameter(torch.zeros(1, 49, d))               # learned position of each region
        self.img_norm = nn.LayerNorm(d)
        self.embed = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.pos_enc = PositionalEncoding(d)
        self.drop = nn.Dropout(p)
        self.layers = nn.ModuleList([DecoderLayer(d, heads, ff, p) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab_size)
        self.d = d

    def encode_image(self, g):                     # (B, 49, 2048) -> (B, 49, d)
        return self.img_norm(self.img_proj(g.float()) + self.region_pos)

    def decode(self, words, regions, want_attn=False):
        T = words.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=words.device), 1)   # True = hidden (future word)
        x = self.drop(self.pos_enc(self.embed(words) * math.sqrt(self.d)))
        pad = words == PAD
        attn = None
        for i, layer in enumerate(self.layers):
            x, w = layer(x, regions, causal, pad, want_attn and i == len(self.layers) - 1)
            if w is not None:
                attn = w
        return self.out(self.norm(x)), attn

    def forward(self, g, words_in):
        return self.decode(words_in, self.encode_image(g))[0]


def build(kind, vocab_size, cfg):
    if kind == "lstm":
        return LSTMCaptioner(vocab_size, embed_dim=cfg["embed_dim"], hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"])
    return TransformerCaptioner(vocab_size, d=cfg["d_model"], heads=cfg["n_heads"], layers=cfg["n_layers"],
                                ff=cfg["ff_dim"], p=cfg["dropout"])
