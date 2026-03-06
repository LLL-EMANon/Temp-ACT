from torch import nn
import torch

from model.cvae_decoder import CVAEDecoder
from model.cvae_encoder import CVAEEncoder
from model.stft import STFT, ISTFT


class ACT(nn.Module):
    def __init__(
            self,
            dof: int,
            d_model: int,
            d_latent: int,
            num_layers: int,
            num_heads: int,
            num_chunks: int,
            num_cam: int,
            input_channel: list,
            backbone_pretrained: bool = True,
            learnable_lowpass: bool = False,
            lowpass_init: float = 0.25,
            lowpass_sharpness: float = 10.0
    ):
        """
        Action Chunking with Transformer (ACT) model.

        :param dof: degrees of freedom (number of joints)
        :param d_model: dimension of the model (hidden size)
        :param d_latent: dimension of the latent space (z)
        :param num_layers: number of transformer layers
        :param num_heads: number of attention heads
        :param num_chunks: number of action chunks
        :param num_cam: number of cameras
        :param input_channel: number of input channels (e.g., RGB=3)
        :param backbone_pretrained: bool, whether to use a pretrained backbone for image features
        """
        super(ACT, self).__init__()

        self.d_model = d_model
        self.d_latent = d_latent

        # 编解码器
        self.cvae_encoder = CVAEEncoder(dof * 2, d_model, d_latent, num_layers, num_heads, num_chunks)
        self.cvae_decoder = CVAEDecoder(dof * 2, d_model, d_latent, num_layers, num_heads, num_chunks,
                                        num_cam, input_channel, backbone_pretrained)

        self.stft = STFT(1 / 30, learnable_lowpass=learnable_lowpass, lowpass_init=lowpass_init, lowpass_sharpness=lowpass_sharpness)
        self.istft = ISTFT(1 / 30)

    @staticmethod
    def _reparameterize(mu, logvar, training: bool):
        if training:
            std = torch.exp(0.5 * logvar).to(mu.device)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return torch.zeros_like(mu)

    def forward(self, joints, actions, cams):
        """
        :param joints: [batch, chunks, dof]
        :param actions: [batch, chunks, dof]
        :param cams: [batch, cam_num, C, H, W]
        :return: action_pred [batch, chunks, dof], mu [batch, d_latent], logvar [batch, d_latent]
        """

        device = joints.device
        joints = self.stft(joints)

        if self.training:
            # For training, we use the encoder to get mu and logvar
            actions = torch.flip(actions, dims=[1])
            actions = self.stft(actions)
            mu, logvar = self.cvae_encoder(joints, actions)

        else:
            # For inference, we sample from a standard normal distribution
            batch_size = joints.shape[0]
            mu = torch.zeros([batch_size, self.d_latent], device=device)
            logvar = torch.zeros([batch_size, self.d_latent], device=device)

        # Reparameterization trick to sample z
        z_ = self._reparameterize(mu, logvar, self.training)

        # Decode the latent variable z_ and joints
        actions_recon = self.cvae_decoder(z_, joints, cams)
        actions_recon = self.istft(actions_recon)
        actions_recon = torch.flip(actions_recon, dims=[1])
        return actions_recon, mu, logvar
