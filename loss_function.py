from torch import nn


class CVAELoss(nn.Module):
    def __init__(self, beta=1.0, recon_reduction="mean"):
        super().__init__()
        assert recon_reduction in ("mean", "sum")
        self.beta = beta
        self.recon_reduction = recon_reduction

    def forward(self, recon, target, mu, logvar):
        """
        recon:  [B, chunks, dof]
        target: [B, chunks, dof]
        mu:     [B, d_latent]
        logvar: [B, d_latent]
        """
        # -------- Reconstruction (MSE) --------
        diff2 = (recon - target) ** 2  # [B, C, D]
        if self.recon_reduction == "mean":
            recon_loss = diff2.mean()
        else:  # "sum"
            recon_loss = diff2.sum()

        # -------- KL --------
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())  # [B, d_latent]
        kl = kl.mean()  # 按 batch 与维度取平均

        loss = recon_loss + self.beta * kl
        return loss, recon_loss, kl
