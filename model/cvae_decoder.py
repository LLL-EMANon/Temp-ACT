import torch
from torch import nn

from model.backbone import ResNet50Conv
from model.position_encoding import PositionalEncoding1D
from model.stft import STFT, ISTFT
from model.transformer import TransformerEncoder, TransformerDecoder


class CVAEDecoder(nn.Module):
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
            backbone_pretrained: bool = True
    ):
        super(CVAEDecoder, self).__init__()

        self.d_model = d_model
        self.cam_num = num_cam
        self.out_bins = num_chunks // 2 + 1

        self.encoder = TransformerEncoder(d_model, num_layers, num_heads)
        self.decoder = TransformerDecoder(d_model, num_layers, num_heads)

        self.pe_encoder = PositionalEncoding1D(d_model, num_chunks * 2)
        self.pe_decoder = PositionalEncoding1D(d_model, self.out_bins)
        self.backbone = nn.ModuleList()
        self.linears = nn.ModuleList()
        for i in range(num_cam):
            self.backbone.append(ResNet50Conv(input_channel[i], backbone_pretrained))
            self.linears.append(nn.Linear(2048, d_model))

        self.linear_z = nn.Linear(d_latent, d_model)
        self.linear_joints = nn.Linear(dof, d_model)
        self.linear_actions = nn.Linear(d_model, dof)

    def forward(self, z, joints, cams):
        """
        :param z: [batch, d_latent]
        :param joints: [batch, chunks, dof]
        :param cams: [batch, cam_num, C, H, W]
        :return:
        """

        # Extract features from each camera
        cam_features = []
        for i in range(self.cam_num):
            # cams: [batch, cam_num, C, H, W] -> [batch, C, H, W]
            cam = cams[:, i, :, :, :]
            cam_feature = self.backbone[i](cam)

            # cam_feature: [batch, 2048, H, W] -> [batch, H*W, 2048]
            cam_feature = cam_feature.permute(0, 2, 3, 1)
            cam_feature = cam_feature.reshape(cam_feature.size(0), -1, cam_feature.size(-1))

            # Apply linear transformation to match d_model
            cam_feature = self.linears[i](cam_feature)
            cam_features.append(cam_feature)
        cam_features = torch.cat(cam_features, dim=1)

        # Encoder part
        z = self.linear_z(z).unsqueeze(1)
        joints = self.linear_joints(joints)
        joints = self.pe_encoder(joints)
        encoder_in = torch.cat([z, cam_features, joints], dim=1)
        encoder_out = self.encoder(encoder_in)

        # Decoder part
        batch, _, _ = z.shape
        pe = torch.zeros([batch, self.out_bins, self.d_model]).to(z.device)
        pe = self.pe_decoder(pe)
        action = self.decoder(pe, encoder_out)

        # Final linear layer to produce actions in frequency domain
        action = self.linear_actions(action)
        return action
