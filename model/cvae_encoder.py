import torch
from torch import nn

from model.position_encoding import PositionalEncoding1D
from model.transformer import TransformerEncoder


class CVAEEncoder(nn.Module):
    def __init__(
            self,
            dof: int,
            d_model: int,
            d_latent: int,
            num_layers: int,
            num_heads: int,
            num_chunks: int
    ):
        super(CVAEEncoder, self).__init__()

        self.cls = nn.Parameter(torch.zeros([1, d_model]), requires_grad=True)
        self.encoder = TransformerEncoder(d_model, num_layers, num_heads)
        self.pe = PositionalEncoding1D(d_model, num_chunks * 2)

        self.linear_traj = nn.Linear(dof, d_model)
        self.linear_z = nn.Linear(d_model, d_latent * 2)

        self.d_latent = d_latent

    def forward(self, joints, actions):
        """
        :param joints: [batch, chunk, dof]
        :param actions: [batch, chunk, dof]
        :return: [batch, chunk, d_model]
        """

        # Prepare trajectory input
        traj = torch.cat([joints, actions], dim=1)
        traj = self.linear_traj(traj)

        # Add positional encoding
        pe = self.pe(traj)
        traj = traj + pe

        # Reshape joints and actions for transformer input
        cls = self.cls.unsqueeze(0).expand(joints.size(0), 1, -1)
        x = torch.cat([cls, traj], dim=1)

        # Transformer encoder
        z = self.encoder(x)
        z = z[:, 0, :]

        # Final linear layer to produce mean and log-variance
        z = self.linear_z(z)
        mu = z[:, :self.d_latent]
        logvar = z[:, self.d_latent:]
        return mu, logvar
