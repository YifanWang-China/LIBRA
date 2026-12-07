"""Standalone feature standardization and empirical Gaussianized CDF preprocessing."""

from __future__ import annotations

import torch


class Standardizer:
    """Standardizes torch tensors to zero mean and unit variance (respecting binary masks)."""

    def __init__(self) -> None:
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None

    @torch.no_grad()
    def fit(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        if mask is None:
            self.mean = torch.mean(x, dim=0)
            self.std = torch.std(x, dim=0)
        else:
            cnt = torch.sum(mask, dim=0)
            self.mean = torch.sum(x * mask, dim=0) / cnt
            var = torch.sum(((x - self.mean) ** 2) * mask, dim=0) / (cnt - 1.0)
            self.std = var ** 0.5

    @torch.no_grad()
    def transform(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        assert self.mean is not None and self.std is not None
        out = (x - self.mean) / self.std
        if mask is not None:
            out = out * mask
        return out


class VectorEmpiricalCDF:
    """Vectorized empirical CDF + inverse-normal Gaussianization transform."""

    def __init__(self, num_bins: int = 200, size_normal: float = 1e-5, ratio_uniform: float = 0.1) -> None:
        self.num_bins = num_bins
        self.size_normal = size_normal
        self.ratio_uniform = ratio_uniform

    @staticmethod
    def linspace_batched(start: torch.Tensor, stop: torch.Tensor, steps: int) -> torch.Tensor:
        ints = torch.arange(steps, device=start.device, dtype=start.dtype).unsqueeze(0)
        dx = ((stop - start) / (steps - 1.0)).unsqueeze(-1)
        return start.unsqueeze(-1) + dx * ints

    @torch.no_grad()
    def fit(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        x = x.clone()
        if mask is not None:
            for f in range(x.shape[-1]):
                m_tmp = mask[:, f]
                real_x = x[:, f][torch.where(m_tmp)[0]]
                sampled_real_ids = torch.multinomial(torch.ones(real_x.shape[0]), x.shape[0], replacement=True)
                sampled_real_x = real_x[sampled_real_ids]
                x[:, f] = m_tmp * x[:, f] + (1.0 - m_tmp) * sampled_real_x

        x = x + self.size_normal * torch.randn_like(x)
        xmin = torch.min(x, dim=0)[0]
        xmax = torch.max(x, dim=0)[0]
        uniform_data = (xmax - xmin) * torch.rand(size=(int(self.ratio_uniform * x.shape[0]), x.shape[-1])) + xmin
        x = torch.cat([x, uniform_data], dim=0)
        x = torch.sort(x, dim=0)[0]

        batchsize = x.shape[0]
        num_features = x.shape[1]
        step = int(batchsize / self.num_bins)

        self.s = torch.empty((num_features, self.num_bins))
        self.s[:, 0] = x[0, :]
        self.s[:, -1] = x[-1, :]

        self.cdf = torch.empty((num_features, self.num_bins))
        self.cdf[:, 0] = 1.0 / (batchsize + 1)
        self.cdf[:, -1] = batchsize / (batchsize + 1)

        for b in range(1, self.num_bins - 1):
            self.s[:, b] = x[step * b, :]
            self.cdf[:, b] = step * b / batchsize

        equally_spaced = self.linspace_batched(x[0, :], x[-1, :], self.num_bins)
        ids = torch.searchsorted(x.T.contiguous(), equally_spaced.contiguous(), right=True)
        cdf_x = ids / batchsize
        s_x = torch.gather(input=x.T, index=torch.clamp(ids, min=0, max=batchsize - 1), dim=-1)
        s_x[:, 0] = x[0, :]
        s_x[:, -1] = x[-1, :]
        cdf_x[:, 0] = 1.0 / (batchsize + 1)
        cdf_x[:, -1] = batchsize / (batchsize + 1)

        self.s = torch.cat([self.s, s_x], dim=-1)
        self.cdf = torch.cat([self.cdf, cdf_x], dim=-1)
        self.s = torch.sort(self.s, dim=-1)[0][:, 1:-1]
        self.cdf = torch.sort(self.cdf, dim=-1)[0][:, 1:-1]

        self.m = (self.cdf[:, 1:] - self.cdf[:, :-1]) / (self.s[:, 1:] - self.s[:, :-1])
        self.m = torch.cat([torch.zeros(self.m.shape[0], 1), self.m, torch.zeros(self.m.shape[0], 1)], dim=-1)

    @torch.no_grad()
    def empirical_cdf(self, x: torch.Tensor) -> torch.Tensor:
        ids = torch.searchsorted(self.s.contiguous(), x.T.contiguous(), right=True)
        m_ = torch.gather(input=self.m, index=ids, dim=-1).T
        clamped_ids = torch.clamp(ids - 1, max=self.cdf.shape[-1] - 1, min=0)
        c_ = torch.gather(input=self.cdf, index=clamped_ids, dim=-1).T
        x_ = torch.gather(input=self.s, index=clamped_ids, dim=-1).T
        return m_ * (x - x_) + c_

    @torch.no_grad()
    def transform(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        out = torch.clamp(self.empirical_cdf(x), min=1e-7, max=1.0 - 1e-7)
        out = (2.0 ** 0.5) * torch.erfinv(2.0 * out - 1.0)
        if mask is not None:
            out = out * mask
        return out
