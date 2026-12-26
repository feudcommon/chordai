"""
transcription_model.py

Stage 2 -- the actual transformer encoder-decoder for chords / notes / time
signature, built from scratch: manual multi-head self-attention, manual
RoPE, manual cross-attention, manual feed-forward blocks. No nn.Transformer,
no nn.MultiheadAttention -- only basic building blocks (nn.Linear,
nn.LayerNorm, nn.Embedding) are used, everything else is written out by hand
so every piece of math is visible.

Pipeline this file assumes:
    instrumental CQT (from preprocessing.py, Stage 1 output) 
        -> CQTEmbedding (projects 84 bins -> embed_dim)
        -> Encoder (self-attn w/ RoPE x N layers)
        -> Decoder (masked self-attn w/ RoPE + cross-attn (no RoPE) x N layers)
        -> output projection -> token logits (chords / notes / time-sig / beats)
"""

import math
import torch
import torch.nn as nn


# ======================================================================
# ROTARY POSITION EMBEDDING (RoPE) -- used only in SELF-attention
# ======================================================================

class RotaryEmbedding(nn.Module):
    """
    Precomputes rotation angles per position, per dimension pair.
    Low dimensions rotate slowly, high dimensions rotate fast.
    """
    def __init__(self, head_dim):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)  # (seq_len, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)             # (seq_len, head_dim)
        return emb.cos(), emb.sin()


def rotate_half(x):
    """Splits the last dim in half and swaps+negates -- the core RoPE rotation trick."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    """
    q, k: (batch, heads, seq_len, head_dim)
    cos, sin: (seq_len, head_dim)
    Rotates q and k so their dot product depends only on RELATIVE position.
    """
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1,1,seq_len,head_dim)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


# ======================================================================
# ATTENTION -- manual scaled dot-product attention, multi-head, from scratch
# ======================================================================

class MultiHeadAttention(nn.Module):
    """
    One class handles all three attention types used in this model:
      - encoder self-attention   (use_rope=True,  mask=None)
      - decoder self-attention   (use_rope=True,  mask=causal)
      - decoder cross-attention  (use_rope=False, mask=None, kv from encoder)
    """
    def __init__(self, embed_dim, num_heads, use_rope=True):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.use_rope = use_rope

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        if use_rope:
            self.rope = RotaryEmbedding(self.head_dim)

    def _split_heads(self, x, B, T):
        return x.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, query_input, kv_input, mask=None):
        """
        query_input: (B, T_q, embed_dim)
        kv_input:    (B, T_kv, embed_dim)
        mask: (T_q, T_kv) additive mask (0 or -inf), or None
        """
        B, T_q, _ = query_input.shape
        T_kv = kv_input.shape[1]

        q = self._split_heads(self.q_proj(query_input), B, T_q)
        k = self._split_heads(self.k_proj(kv_input), B, T_kv)
        v = self._split_heads(self.v_proj(kv_input), B, T_kv)

        if self.use_rope:
            cos, sin = self.rope(T_q, query_input.device)
            q, k = apply_rope(q, k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores + mask

        attn_weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, v)

        out = out.transpose(1, 2).contiguous().view(B, T_q, self.num_heads * self.head_dim)
        return self.out_proj(out)


# ======================================================================
# FEED-FORWARD BLOCK
# ======================================================================

class FeedForward(nn.Module):
    def __init__(self, embed_dim, ffn_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ======================================================================
# ENCODER
# ======================================================================

class EncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ffn_dim, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, use_rope=True)
        self.ffn = FeedForward(embed_dim, ffn_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.self_attn(self.norm1(x), self.norm1(x), mask=None))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class Encoder(nn.Module):
    def __init__(self, embed_dim, num_heads, ffn_dim, num_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(embed_dim, num_heads, ffn_dim, dropout) for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.final_norm(x)


# ======================================================================
# DECODER
# ======================================================================

def make_causal_mask(seq_len, device):
    mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=device), diagonal=1)
    return mask


class DecoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ffn_dim, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, use_rope=True)
        self.cross_attn = MultiHeadAttention(embed_dim, num_heads, use_rope=False)
        self.ffn = FeedForward(embed_dim, ffn_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, causal_mask):
        x = x + self.dropout(self.self_attn(self.norm1(x), self.norm1(x), mask=causal_mask))
        x = x + self.dropout(self.cross_attn(self.norm2(x), encoder_output, mask=None))
        x = x + self.dropout(self.ffn(self.norm3(x)))
        return x


class Decoder(nn.Module):
    def __init__(self, embed_dim, num_heads, ffn_dim, num_layers, vocab_size, dropout=0.1):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.layers = nn.ModuleList([
            DecoderLayer(embed_dim, num_heads, ffn_dim, dropout) for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)
        self.output_proj = nn.Linear(embed_dim, vocab_size)

    def forward(self, target_tokens, encoder_output):
        B, T_dec = target_tokens.shape
        x = self.token_embed(target_tokens)

        causal_mask = make_causal_mask(T_dec, target_tokens.device)

        for layer in self.layers:
            x = layer(x, encoder_output, causal_mask)

        x = self.final_norm(x)
        logits = self.output_proj(x)
        return logits


# ======================================================================
# CQT INPUT EMBEDDING
# ======================================================================

class CQTEmbedding(nn.Module):
    def __init__(self, n_bins=84, embed_dim=512):
        super().__init__()
        self.proj = nn.Linear(n_bins, embed_dim)

    def forward(self, cqt):
        x = self.proj(cqt.transpose(1, 2))
        # RoPE only encodes relative position and cross-attention has none, so the
        # decoder also needs to know WHERE each encoder frame is (sinusoidal, no params).
        T, D = x.shape[1], x.shape[2]
        position = torch.arange(T, device=x.device, dtype=x.dtype)[:, None]
        rate = torch.exp(torch.arange(0, D, 2, device=x.device, dtype=x.dtype) * (-math.log(10000.0) / D))
        encoding = torch.zeros(T, D, device=x.device, dtype=x.dtype)
        encoding[:, 0::2] = torch.sin(position * rate)
        encoding[:, 1::2] = torch.cos(position * rate)
        return x + encoding


# ======================================================================
# FULL ENCODER-DECODER MODEL
# ======================================================================

class TranscriptionModel(nn.Module):
    def __init__(
        self,
        n_bins=84,
        embed_dim=512,
        num_heads=8,
        ffn_dim=2048,
        enc_layers=6,
        dec_layers=6,
        vocab_size=256,
        dropout=0.1,
    ):
        super().__init__()
        self.cqt_embed = CQTEmbedding(n_bins, embed_dim)
        self.encoder = Encoder(embed_dim, num_heads, ffn_dim, enc_layers, dropout)
        self.decoder = Decoder(embed_dim, num_heads, ffn_dim, dec_layers, vocab_size, dropout)

    def forward(self, cqt, target_tokens):
        enc_input = self.cqt_embed(cqt)
        encoder_output = self.encoder(enc_input)
        logits = self.decoder(target_tokens, encoder_output)
        return logits

    @torch.no_grad()
    def generate(self, cqt, start_token, end_token, max_len=256):
        self.eval()
        enc_input = self.cqt_embed(cqt)
        encoder_output = self.encoder(enc_input)

        B = cqt.shape[0]
        device = cqt.device
        generated = torch.full((B, 1), start_token, dtype=torch.long, device=device)

        for _ in range(max_len - 1):
            logits = self.decoder(generated, encoder_output)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            if (next_token == end_token).all():
                break

        return generated


if __name__ == "__main__":
    model = TranscriptionModel()
    print(f"Total params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    dummy_cqt = torch.randn(2, 84, 512)
    dummy_tokens = torch.randint(0, 256, (2, 20))

    logits = model(dummy_cqt, dummy_tokens)
    print("Output logits shape:", logits.shape)