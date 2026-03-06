import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, d_input, d_output, d_ff=256):
        super(MLP, self).__init__()

        self.sequential = nn.Sequential(
            nn.Linear(d_input, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_output)
        )

    def forward(self, x):
        return self.sequential(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super(EncoderLayer, self).__init__()

        self.attn = torch.nn.MultiheadAttention(d_model, num_heads, batch_first=True)

        self.ff = MLP(d_model, d_model)
        self.layer_norm_1 = nn.LayerNorm(d_model)
        self.layer_norm_2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        x2 = self.attn(x, x, x, key_padding_mask=mask)[0]
        x = x + self.layer_norm_1(x2)

        x2 = self.ff(x)
        x = x + self.layer_norm_2(x2)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super(DecoderLayer, self).__init__()

        self.self_attn = torch.nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.cross_attn = torch.nn.MultiheadAttention(d_model, num_heads, batch_first=True)

        self.ff = MLP(d_model, d_model)
        self.layer_norm_1 = nn.LayerNorm(d_model)
        self.layer_norm_2 = nn.LayerNorm(d_model)
        self.layer_norm_3 = nn.LayerNorm(d_model)

    def forward(self, x, encoder_out, mask=None):
        x2 = self.self_attn(x, x, x, key_padding_mask=mask)[0]
        x = x + self.layer_norm_1(x2)

        x2 = self.cross_attn(x, encoder_out, encoder_out, key_padding_mask=mask)[0]
        x = x + self.layer_norm_2(x2)

        x2 = self.ff(x)
        x = x + self.layer_norm_3(x2)
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, d_model, num_layers, num_heads):
        super(TransformerEncoder, self).__init__()
        self.num_layers = num_layers

        # Stack multiple encoder layers
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads) for _ in range(num_layers)]
        )

    def forward(self, x, mask=None):
        for i in range(self.num_layers):
            # Pass through each encoder layer
            x = self.layers[i](x, mask)
        return x


class TransformerDecoder(nn.Module):
    def __init__(self, d_model, num_layers, num_heads):
        super(TransformerDecoder, self).__init__()
        self.num_layers = num_layers

        # Stack multiple decoder layers
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads) for _ in range(num_layers)]
        )

    def forward(self, x, encoder_out, mask=None):
        for i in range(self.num_layers):
            # Pass through the decoder layer
            x = self.layers[i](x, encoder_out, mask)
        return x
