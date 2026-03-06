import torch
import torch.nn as nn


class SinWindow(nn.Module):
    def __init__(self, r: float = 0.5):
        """
        Asymmetric Sinusoidal Window module.

        Args:
            r (float): ratio ∈ (0, 1], controlling how early the window reaches maximum.
        """
        super().__init__()
        assert 0 < r <= 1, "r must be in (0, 1]"
        self.r = r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: input trajectory, shape [batch_size, seq_len, feature_dim]
        Returns:
            v: output trajectory after applying SinWindow, same shape
        """
        batch_size, L, d = x.shape
        device = x.device

        # Effective endpoint
        L_end = int((L - 1) * self.r)
        if L_end < 2:
            L_end = 2

        # compute weights [L]
        n = torch.arange(L, device=device, dtype=x.dtype)
        w = torch.ones(L, device=device, dtype=x.dtype)
        mask = n < L_end
        w[mask] = 0.5 * torch.sin(-0.5 * torch.pi + torch.pi * n[mask] / (L_end - 1)) + 0.5
        w = w.view(1, L, 1)

        # apply window
        u_last = x[:, -1:, :].expand(-1, L, -1)
        v = w * x + (1 - w) * u_last
        return v


class InverseSinWindow(nn.Module):
    def __init__(self, r: float = 0.5):
        """
        Inverse Sinusoidal Window module (stable reconstruction).

        Args:
            r (float): ratio ∈ (0, 1], controlling how early the window reaches maximum.
        """
        super().__init__()
        assert 0 < r <= 1, "r must be in (0, 1]"
        self.r = r

    def forward(self, v_recon: torch.Tensor) -> torch.Tensor:
        """
        Args:
            v_recon: reconstructed signal from decoder (e.g., after IFFT),
                     shape [batch_size, seq_len, feature_dim]
        Returns:
            u_recon: trajectory after applying inverse SinWindow, same shape
        """
        batch_size, L, d = v_recon.shape
        device = v_recon.device

        # Effective endpoint
        L_end = int((L - 1) * self.r)
        if L_end < 2:
            L_end = 2

        # compute weights [L]
        n = torch.arange(L, device=device, dtype=v_recon.dtype)
        w = torch.ones(L, device=device, dtype=v_recon.dtype)
        mask = n < L_end
        w[mask] = 0.5 * torch.sin(-0.5 * torch.pi + torch.pi * n[mask] / (L_end - 1)) + 0.5
        w = w.view(1, L, 1)

        # apply inverse window
        u_recon = w * v_recon
        return u_recon


class LearnableLowPassFilter(nn.Module):
    def __init__(self, init_cutoff: float = 0.25, sharpness: float = 10.0):
        super().__init__()
        init_cutoff = float(init_cutoff)
        init_cutoff = min(max(init_cutoff, 1e-4), 1.0 - 1e-4)
        self.cutoff_param = nn.Parameter(torch.logit(torch.tensor(init_cutoff)))
        self.sharpness = float(sharpness)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        freq_bins = x.size(1)
        if freq_bins <= 1:
            return x
        freq = torch.arange(freq_bins, device=x.device, dtype=x.real.dtype)
        freq = freq / (freq_bins - 1)
        cutoff = torch.sigmoid(self.cutoff_param)
        mask = torch.sigmoid((cutoff - freq) * self.sharpness).view(1, freq_bins, 1)
        return x * mask


class STFT(nn.Module):
    def __init__(self, d, learnable_lowpass: bool = False, lowpass_init: float = 0.25, lowpass_sharpness: float = 10.0):
        super(STFT, self).__init__()
        self.d = d
        self.window = SinWindow()
        self.lowpass = LearnableLowPassFilter(lowpass_init, lowpass_sharpness) if learnable_lowpass else None

    def forward(self, x):
        """
        :param x:  [batch_size, seq_len, feature_dim]
        :return: [batch_size, freq_bins, feature_dim * 3]
        """

        x = self.window(x)
        x = torch.fft.rfft(x, dim=1, norm='ortho')
        if self.lowpass is not None:
            x = self.lowpass(x)

        amp = torch.abs(x)
        phase = torch.angle(x)
        x = torch.cat([amp, phase], dim=-1)
        return x


class ISTFT(nn.Module):
    def __init__(self, d):
        super(ISTFT, self).__init__()
        self.d = d
        self.inv_window = InverseSinWindow()

    def forward(self, x):
        """
        :param x: [batch_size, freq_bins, feature_dim * 2]
        :return: x_hat: [batch_size, seq_len, feature_dim]
        """

        amp = x[:, :, :x.size(2) // 2]
        phase = x[:, :, x.size(2) // 2:]

        x = amp * torch.cos(phase) + 1j * amp * torch.sin(phase)
        x_hat = torch.fft.irfft(x, n=None, dim=1, norm='ortho')
        x_hat = self.inv_window(x_hat)
        return x_hat
