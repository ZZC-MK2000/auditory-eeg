"""Post-hoc personal readout for frozen, paired-route attention decoders."""
from dataclasses import dataclass
import torch


@torch.no_grad()
def duet_features(model, name, inputs):
    """Expose the complete decoder's final embedding and paper readout features."""
    if model.training or not model.complete_spatial or name not in ('NH', 'CI'):
        raise ValueError('Expected an eval-mode complete duet attention model')
    band, lateral, timing, audio, route, full = inputs
    _, embedding = model(name, band, lateral, timing, audio, route, full)
    token = model.encoder.encode_tokens(band).flatten(1)
    spectral = band.flatten(1)
    side = lateral * route[:, None]
    time = torch.cat((timing[:, 1]-timing[:, 0], timing[:, 1]+timing[:, 0]), 1)
    cov = full * route[:, None]
    return dict(full=torch.cat((spectral, token, side, time, embedding, cov), 1),
                embedding=embedding, cov=cov,
                direct=torch.cat((spectral, side, time, cov), 1))


@torch.no_grad()
def fit_metric(source_trials):
    """Input [source trials, windows, features]. Each row is one listener-trial."""
    if source_trials.ndim != 3 or source_trials.shape[1] < 2:
        raise ValueError('Group source windows by listener and trial')
    x = source_trials.double()
    residual = (x-x.mean(1, keepdim=True)).flatten(0, 1)
    cov = residual.T @ residual / len(residual)
    cov.diagonal().add_(cov.diagonal().mean().clamp_min(1e-12))
    return torch.linalg.cholesky(cov)


def transform(features, factor):
    return torch.linalg.solve_triangular(factor, features.double().T, upper=False).T


@dataclass
class PersonalHead:
    """Batched linear readouts in input coordinates, with route order (-1, +1)."""
    weight: torch.Tensor
    bias: torch.Tensor

    def predict(self, x, route):
        scores = x.double() @ self.weight.mT + self.bias[:, None, :]
        if scores.size(-1) == 1:
            return scores[..., 0]
        if not torch.all(route.abs() == 1):
            raise ValueError('Routes must be signed')
        return torch.where(route > 0, scores[..., 1], scores[..., 0])


@torch.no_grad()
def calibrate(x, labels, route, mode='rcma', factor=None):
    """Use [batch, support windows, D], binary labels, signed routes.

    For RCMA supply a training-only factor or transform the features once
    upstream and use mode='route' for repeated calibration on those features.
    'ridge' is the standardized single-head reference.
    """
    if x.ndim != 3 or labels.shape != x.shape[:2] or route.shape != labels.shape:
        raise ValueError('Inconsistent support dimensions')
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError('Binary labels required')
    if mode == 'rcma':
        if factor is None:
            raise ValueError('RCMA requires the source metric')
        x = transform(x.flatten(0, 1), factor).reshape(x.shape)
    elif mode not in ('ridge', 'route') or factor is not None:
        raise ValueError('Inconsistent readout specification')
    separate = mode != 'ridge'
    if separate:
        if not torch.all(route.abs() == 1) or not torch.all(route.sum(1) == 0):
            raise ValueError('This paired protocol requires equally many windows per route')
        order = torch.argsort(route, dim=1, stable=True)
        x = x.gather(1, order[..., None].expand_as(x))
        labels = labels.gather(1, order)
    batch, _, dim = x.shape
    heads = 2 if separate else 1
    x = x.double().reshape(batch, heads, -1, dim)
    y = labels.double().reshape(batch, heads, -1) - .5
    if not torch.all(y.abs().sum(-1) > y.sum(-1).abs()):
        raise ValueError('Each head needs both classes')
    mean = x.mean(2, keepdim=True)
    a = x - mean
    if not separate:
        var = x.var(2, correction=0, keepdim=True)
        sd = (var+.1*var.mean(-1, keepdim=True)+1e-8).sqrt()
        a = a/sd
    gram = a @ a.mT
    diag = gram.diagonal(dim1=-2, dim2=-1)
    diag.add_(.1*diag.mean(-1, keepdim=True).clamp_min(1e-8))
    b = y.mean(2)
    dual = torch.linalg.solve(gram, (y-b[..., None])[..., None])
    w = (a.mT @ dual).squeeze(-1)
    if not separate:
        w = w/sd.squeeze(2)
    b = b - (mean.squeeze(2)*w).sum(-1)
    if factor is not None:
        w = torch.linalg.solve_triangular(factor.T, w.flatten(0, 1).T, upper=True).T.reshape(w.shape)
    return PersonalHead(w, b)
