import torch
import torch.nn as nn
import torch.nn.functional as F
import math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def build_causal_mask(seq_length):
    """
    Precompute the causal (look-ahead) mask once.

    NOTE: the previous `create_masks` also built encoder/decoder *padding*
    masks via a Python for-loop over every sample in every batch (batch_size
    iterations, every single batch, every epoch). In this project every
    input/output sequence has a fixed length (IN_STEPS / OUT_STEPS from the
    windowing step) - there is no padding, ever - so those padding masks
    were always all-False (a no-op), and that per-batch, per-sample Python
    loop was pure wasted CPU work. On a laptop with ~15k batches/epoch this
    was large enough to make an epoch feel like it would never finish, even
    though the GPU/CPU/RAM usage looked "busy." The causal mask below is the
    only mask this project actually needs, and it depends only on sequence
    length, so it's computed once instead of every forward pass.
    """
    NEG_INFTY = torch.finfo(torch.float32).min
    look_ahead_mask = torch.triu(torch.ones(seq_length, seq_length, dtype=torch.bool), diagonal=1)
    return torch.where(look_ahead_mask, NEG_INFTY, 0.0)


class MultiHeadAttention(nn.Module):
    def __init__(self, input_dim, d_model, num_heads = 8):
        super().__init__()
        self.d_model = d_model
        self.input_dim = input_dim
        self.qkv_layer = nn.Linear(input_dim, 3 * d_model)
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.linear_layer = nn.Linear(d_model, d_model)

    def forward(self, x, mask = None):
        self.batch_size, self.max_sequence_length, self.input_dim = x.shape # 256 x 30 x 64

        qkv = self.qkv_layer(x) # 32 x 100 x 1536
        qkv = qkv.reshape(self.batch_size, self.max_sequence_length, self.num_heads, 3 * self.head_dim) # 32 x 100 x 8 x 192
        qkv = qkv.permute(0, 2, 1, 3) # 32 x 8 x 100 x 192

        q, k, v = qkv.chunk(3, dim=-1) # 32 x 8 x 100 x 64

        scaled = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) # 32 x 8 x 100 x 100
        if mask is not None:
            scaled = scaled.permute(1, 0, 2, 3).to(device) + mask.to(device)
            scaled = scaled.permute(1, 0, 2, 3)

        attention = F.softmax(scaled, dim=-1) # 32 x 8 x 100 x 100
        out = torch.matmul(attention, v)
        out = out.permute(0, 2, 1, 3).reshape(self.batch_size, self.max_sequence_length, self.num_heads * self.head_dim) # 32 x 100 x 512

        out = self.linear_layer(out) # 32 x 100 x 512
        return out

class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads = 8):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = self.d_model // self.num_heads
        self.kv_layer = nn.Linear(d_model, 2 * d_model)
        self.q_layer = nn.Linear(d_model, d_model)

    def forward(self, x, y, mask = None):
        self.input_sequence_length = x.shape[1] # 32 x 30 x 64
        self.batch_size, self.output_sequence_length = y.shape[0], y.shape[1] # 32 x 6 x 64

        kv = self.kv_layer(x) # 32 x 30 x 128
        q = self.q_layer(y) # 32 x 6 x 64
        
        kv = kv.reshape(self.batch_size, self.input_sequence_length, self.num_heads, 2 * self.head_dim) # 32 x 30 x 8 x 16
        kv = kv.permute(0, 2, 1, 3) # 32 x 8 x 30 x 128

        k, v = kv.chunk(2, dim=-1) # 32 x 8 x 30 x 64

        q = q.reshape(self.batch_size, self.output_sequence_length, self.num_heads, self.head_dim) # 32 x 8 x 6 x 64
        q = q.permute(0, 2, 1, 3) # 32 x 8 x 6 x 64

        scaled = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) # 32 x 8 x 6 x 30
        if mask is not None:
            scaled = scaled.permute(1, 0, 2, 3).to(device) + mask.to(device)
            scaled = scaled.permute(1, 0, 2, 3)

        attention = F.softmax(scaled, dim=-1) # 32 x 8 x 6 x 30
        out = torch.matmul(attention, v) # 32 x 8 x 6 x 64

        out = out.permute(0, 2, 1, 3).reshape(self.batch_size, self.output_sequence_length, self.head_dim * self.num_heads) # 32 x 6 x 64

        return out

class LayerNormalization(nn.Module):
    def __init__(self, parameters_shape):
        super().__init__()
        self.parameters_shape = parameters_shape # [512]
        self.gamma = nn.Parameter(torch.ones(parameters_shape)) # [512]
        self.beta = nn.Parameter(torch.zeros(parameters_shape)) # [512]

    def forward(self, x, epsilon = 1e-5):
        dims = [-(i+1) for i in range(len(self.parameters_shape))] # [-1]
        mean = x.mean(dims, keepdims = True) # 32 x 100 x 1
        var = (x - mean) ** 2 # 32 x 100 x 1
        var = var.mean(dims, keepdims = True) # 32 x 100 x 1
        x = (x - mean) / torch.sqrt(var + epsilon) # 32 x 100 x 1
        y = self.gamma * x + self.beta # 32 x 100 x 512
        return y

class PositionalEncoder(nn.Module):
    def __init__(self, d_model, max_sequence_length):
        super().__init__()
        self.d_model = d_model
        self.max_sequence_length = max_sequence_length

    def forward(self):
        even_indices = torch.arange(0, self.d_model, 2)
        positions = torch.arange(0, self.max_sequence_length).reshape(self.max_sequence_length, 1)

        denominator = torch.pow(10000, even_indices.float() / self.d_model)
        # odd_pe = positions / denominator
        even_pe = positions / denominator

        stacked = torch.stack([torch.sin(even_pe), torch.cos(even_pe)], dim = -1)
        pe = torch.flatten(stacked, start_dim = 1, end_dim = 2)
        return pe
        
class FeedForwardNN(nn.Module):
    def __init__(self, d_model, ff_dim, dropout = 0.1):
        super().__init__()
        self.ff_dim = ff_dim
        self.d_model = d_model
        self.dropout = dropout
        self.linear_layer1 = nn.Linear(d_model, ff_dim)
        self.relu_layer = nn.ReLU()
        self.dropout_layer = nn.Dropout(dropout)
        self.linear_layer2 = nn.Linear(ff_dim, d_model)

    def forward(self, x):
        x = self.linear_layer1(x)
        x = self.relu_layer(x)
        x = self.dropout_layer(x)
        x = self.linear_layer2(x)
        return x
    
class EncoderLayer(nn.Module):
    def __init__(self, input_dim, d_model, max_sequence_length, ff_dim, num_heads = 8, dropout_rate = 0.1):
        super().__init__()
        self.max_sequence_length = max_sequence_length
        self.d_model = d_model
        self.num_heads = num_heads
        self.input_dim = input_dim
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        self.multihead_attention = MultiHeadAttention(self.input_dim, self.d_model, self.num_heads)
        self.layer_norm1 = LayerNormalization([self.d_model])
        self.layer_norm2 = LayerNormalization([self.d_model])
        self.ffnn_layer = FeedForwardNN(self.d_model, self.ff_dim, self.dropout_rate)
        self.dropout_layer1 = nn.Dropout(self.dropout_rate)
        self.dropout_layer2 = nn.Dropout(self.dropout_rate)

    def forward(self, x, encoder_mask):
        residual_x = x.clone()
        x = self.multihead_attention.forward(x, encoder_mask)
        x = self.dropout_layer1(x)
        x = self.layer_norm1.forward(x + residual_x)

        residual_x = x.clone()
        x = self.ffnn_layer.forward(x)
        x = self.dropout_layer2(x)
        x = self.layer_norm2.forward(x + residual_x)

        return x
    
# Custom sequential for Encoder
class EncoderSequential(nn.Sequential):
    def forward(self, *inputs):
        x, encoder_mask = inputs
        for module in self._modules.values():
            x = module(x, encoder_mask)
        return x

# Encoder
class Encoder(nn.Module):
    def __init__(self, 
                 input_dim,
                 d_model,
                 num_classes, 
                 input_sequence_length, 
                 ff_dim,
                 num_heads = 8, 
                 num_layers = 6, 
                 dropout_rate = 0.1):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, input_dim, device=device))
        
        self.encoder_embedding_layer = nn.Linear(input_dim, d_model).to(device)
        self.encoder_positional_encoding = PositionalEncoder(d_model, input_sequence_length + 1).to(device) # there is cls token also
        self.output_embedding_layer = nn.Linear(d_model, num_classes).to(device)

        self.layers = EncoderSequential(*[EncoderLayer(d_model, d_model, input_sequence_length, ff_dim, num_heads, dropout_rate) for _ in range(num_layers)])

    def forward(self, x, encoder_mask = None):
        self.batch_size = x.shape[0]

        # Expand CLS token to match batch size
        cls_tokens = self.cls_token.expand(self.batch_size, -1, -1)  # Shape: (batch_size, 1, embedding_dim)

        # Concatenate CLS token with encoder input
        x = torch.cat([cls_tokens, x], dim=1)  # Shape: (batch_size, 31, embedding_dim)

        # Forward pass
        x = self.encoder_embedding_layer(x)
        x = x + self.encoder_positional_encoding().to(device)

        # No padding mask needed: every encoder input in this project has the
        # same fixed length (IN_STEPS + CLS token), so there's nothing to mask.
        output = self.layers(x, encoder_mask)

        output_for_decoder = output[:, 1:, :] # 32 x 30 x 64

        # Extract CLS token representation
        cls_output = output[:, 0, :]  # Shape: (batch_size, embedding_dim) 32 x 1 x 64

        # Classification layer
        logits = self.output_embedding_layer(cls_output)  # Shape: (batch_size, num_classes) 32 x 1 x 4

        return logits, output_for_decoder

class DecoderLayer(nn.Module):
    def __init__(self, d_model, ff_dim, num_heads = 8, dropout_rate = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        self.attention = MultiHeadAttention(self.d_model, self.d_model, self.num_heads)
        self.crossattention = MultiHeadCrossAttention(self.d_model, self.num_heads)
        self.norm_layer1 = LayerNormalization([self.d_model])
        self.norm_layer2 = LayerNormalization([self.d_model])
        self.norm_layer3 = LayerNormalization([self.d_model])
        self.ffnn = FeedForwardNN(self.d_model, self.ff_dim, self.dropout_rate)
        self.dropout_layer1 = nn.Dropout(self.dropout_rate)
        self.dropout_layer2 = nn.Dropout(self.dropout_rate)
        self.dropout_layer3 = nn.Dropout(self.dropout_rate)

    def forward(self, x, y, decoder_self_attention_mask = None, decoder_cross_attention_mask = None):
        residual_y1 = y.clone() # 32 x 100 x 512
        y = self.attention(residual_y1, decoder_self_attention_mask)
        y = self.dropout_layer1(y)
        y = self.norm_layer1(y + residual_y1)

        residual_y2 = y.clone()
        y = self.crossattention(x, residual_y2, decoder_cross_attention_mask)
        y = self.dropout_layer2(y)
        y = self.norm_layer2(y + residual_y2)

        residual_y3 = y.clone()
        y = self.ffnn(y)
        y = self.dropout_layer3(y)
        y = self.norm_layer3(y + residual_y3)

        return y
    
# Custom Sequential Layer for Decoder
class DecoderSequential(nn.Sequential):
    def forward(self, *inputs):
        x, y, self_mask, cross_mask = inputs
        for module in self._modules.values():
            y = module(x, y, self_mask, cross_mask)
        return y

# Decoder
class Decoder(nn.Module):
    def __init__(self, d_model, ff_dim, 
                 output_sequence_length,
                 output_dim,
                 num_layers = 6, 
                 num_heads = 8, 
                 dropout_rate = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        self.output_sequence_length = output_sequence_length
        self.output_dim = output_dim

        self.decoder_embedding_layer = nn.Linear(output_dim, d_model).to(device)
        self.decoder_positional_encoding = PositionalEncoder(d_model, output_sequence_length).to(device)
        # self.layers = nn.ModuleList([DecoderLayer(d_model, ff_dim, num_heads = num_heads, dropout_rate = dropout_rate) for _ in range(num_layers)])
        self.layers = DecoderSequential(*[DecoderLayer(d_model, ff_dim, num_heads = num_heads, dropout_rate = dropout_rate) for _ in range(num_layers)])

        # Precomputed once (see build_causal_mask docstring) instead of being
        # rebuilt with a Python loop on every forward call. Sized for the
        # max output length; sliced down to the current sequence length in
        # forward() so this also supports the shorter, growing sequences
        # used during autoregressive generation at inference time.
        self.register_buffer("causal_mask", build_causal_mask(output_sequence_length).to(device))

    def forward(self, x, y, decoder_self_attention_mask = None, decoder_cross_attention_mask = None):
        seq_len = y.shape[1]

        y = self.decoder_embedding_layer(y)
        pe = self.decoder_positional_encoding().to(device)
        y = y + pe[:seq_len]

        if decoder_self_attention_mask is None:
            decoder_self_attention_mask = self.causal_mask[:seq_len, :seq_len]

        # No cross-attention padding mask needed: encoder output is always
        # the same fixed length, nothing to mask there either.
        return self.layers(x, y, decoder_self_attention_mask, decoder_cross_attention_mask)

# Main class for Model
class Model(nn.Module):
    def __init__(self, input_dim,
                output_dim,
                d_model, 
                num_classes,
                feed_forward_dimension, 
                input_sequence_length, 
                output_sequence_length,
                batch_size,
                num_encoder_layers = 6,
                num_decoder_layers = 6,
                num_heads = 8,
                dropout_rate = 0.1):
        super().__init__()
        self.batch_size = batch_size
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_model = d_model
        self.num_classes = num_classes
        self.ff_dim = feed_forward_dimension
        self.input_sequence_length = input_sequence_length
        self.output_sequence_length = output_sequence_length
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers

        self.encoder = Encoder(self.input_dim,
                                self.d_model,
                                self.num_classes,
                                self.input_sequence_length,
                                ff_dim=self.ff_dim,
                                num_heads = self.num_heads,
                                num_layers = self.num_encoder_layers, 
                                dropout_rate = self.dropout_rate)
        
        self.decoder = Decoder(self.d_model,
                               self.ff_dim,
                               output_sequence_length=self.output_sequence_length,
                               output_dim = self.output_dim,
                               num_layers = self.num_decoder_layers,
                               num_heads = self.num_heads,
                               dropout_rate = self.dropout_rate)
        
        self.output_embedding_layer = nn.Linear(d_model, output_dim).to(device)

    def forward(self, x, y, 
                encoder_mask = None, 
                decoder_self_attention_mask = None,
                decoder_cross_attention_mask = None):
        
        logits, x = self.encoder(x, encoder_mask) # 32x1x4, 32x30x64
        
        out = self.decoder(x, y, 
                           decoder_self_attention_mask,
                           decoder_cross_attention_mask) # 32x20x64

        out = self.output_embedding_layer(out) # 32x20x2

        return logits, out # 32x1x4, 32x20x2

    @torch.no_grad()
    def generate(self, encoder_input, out_steps=None):
        """
        Autoregressive inference: the only decoder input available is the
        model's own previous predictions (plus the last known position as
        the start token). This must be used for anything that reports an
        accuracy number, since real deployment never has the true future
        lat/lon to feed in - only training (via teacher forcing, see
        MiscFunctions.shift_decoder_input) is allowed to see the ground
        truth target as input.
        """
        self.eval()
        out_steps = out_steps or self.output_sequence_length

        logits, encoder_output = self.encoder(encoder_input, None)

        decoder_input = encoder_input[:, -1:, :2]  # start token: last known lat/lon
        predictions = []
        for _ in range(out_steps):
            decoded = self.decoder(encoder_output, decoder_input)
            next_step = self.output_embedding_layer(decoded[:, -1:, :])
            predictions.append(next_step)
            decoder_input = torch.cat([decoder_input, next_step], dim=1)

        return logits, torch.cat(predictions, dim=1)