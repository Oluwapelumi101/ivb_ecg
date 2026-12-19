"""
model.py - Conditional VAE for 12-lead median heartbeats.

AI-ASSISTANCE DISCLOSURE: Written with AI assistance (Claude, Anthropic).
Design decisions made by the student: conditional VAE (over GAN),
beat-level synthesis, conditioning on class AND QRS width.

Condition vector c (size 5):
  c[0:4] = one-hot class (NORM, IVB, RBBB, LBBB)
  c[4]   = QRS width, standardised ((qrs_ms - 90) / 20)
Training on all four classes lets the model learn what is shared by all
heartbeats and what is specific to IVB; QRS width lets us ask for a
wide-QRS IVB beat at generation time.

Lead mode (student decision): by default the model learns only the 8
independent leads (I, II, V1-V6); III, aVR, aVL, aVF are derived afterwards
from the dipole relations (see textbook.derive_limb). n_leads=12 is the
older variant that learns all 12.

Encoder q(z | x, c): 1-D convolutions over time, the condition is appended
as extra constant input channels.  Decoder p(x | z, c): mirror image with
transposed convolutions.  Latent size 32.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_LEADS = 12
L_IN = 175          # samples per beat (0.7 s at 250 Hz)
L_PAD = 176         # padded to be divisible by 8
COND_DIM = 5
CLASSES = ["NORM", "IVB", "RBBB", "LBBB"]
QRS_MEAN, QRS_STD = 90.0, 20.0


def make_cond(cls_idx, qrs_ms):
    """cls_idx: LongTensor (B,), qrs_ms: FloatTensor (B,) -> (B, 5)."""
    oh = F.one_hot(cls_idx, len(CLASSES)).float()
    q = ((qrs_ms - QRS_MEAN) / QRS_STD).unsqueeze(1)
    return torch.cat([oh, q], dim=1)


def _block(cin, cout, up=False):
    conv = (nn.ConvTranspose1d(cin, cout, 4, stride=2, padding=1) if up
            else nn.Conv1d(cin, cout, 4, stride=2, padding=1))
    return nn.Sequential(conv, nn.BatchNorm1d(cout), nn.LeakyReLU(0.2))


class CVAE(nn.Module):
    def __init__(self, z_dim=32, ch=(64, 128, 256), n_leads=N_LEADS):
        super().__init__()
        self.z_dim = z_dim
        self.n_leads = n_leads
        self.enc = nn.Sequential(
            nn.Conv1d(n_leads + COND_DIM, ch[0], 7, padding=3), nn.LeakyReLU(0.2),
            _block(ch[0], ch[0]), _block(ch[0], ch[1]), _block(ch[1], ch[2]),
        )  # -> (B, 256, 22)
        flat = ch[2] * (L_PAD // 8)
        self.mu = nn.Linear(flat, z_dim)
        self.logvar = nn.Linear(flat, z_dim)
        self.fc = nn.Linear(z_dim + COND_DIM, flat)
        self.ch_top = ch[2]
        self.dec = nn.Sequential(
            _block(ch[2], ch[1], up=True), _block(ch[1], ch[0], up=True), _block(ch[0], ch[0], up=True),
            nn.Conv1d(ch[0] + COND_DIM, ch[0], 7, padding=3), nn.LeakyReLU(0.2),
            nn.Conv1d(ch[0], n_leads, 7, padding=3),
        )

    def encode(self, x, c):
        x = F.pad(x, (0, L_PAD - x.shape[-1]))
        cc = c.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        h = self.enc(torch.cat([x, cc], 1)).flatten(1)
        return self.mu(h), self.logvar(h)

    def decode(self, z, c):
        h = self.fc(torch.cat([z, c], 1)).view(-1, self.ch_top, L_PAD // 8)
        h = self.dec[:3](h)
        cc = c.unsqueeze(-1).expand(-1, -1, h.shape[-1])
        h = self.dec[3:](torch.cat([h, cc], 1))
        return h[..., :L_IN]

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, c), mu, logvar

    @torch.no_grad()
    def sample(self, c, temperature=1.0):
        z = torch.randn(c.shape[0], self.z_dim, device=c.device) * temperature
        return self.decode(z, c)


def vae_loss(xhat, x, mu, logvar, beta=1.0, w_deriv=1.0):
    """Reconstruction (MSE on signal + on its time derivative) + beta * KL.
    The derivative term rewards sharp QRS edges, which plain MSE tends to blur."""
    rec = F.mse_loss(xhat, x, reduction="none").sum((1, 2)).mean()
    d = lambda s: s[..., 1:] - s[..., :-1]
    rec_d = F.mse_loss(d(xhat), d(x), reduction="none").sum((1, 2)).mean()
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)).mean()
    return rec + w_deriv * rec_d + beta * kl, rec, kl
