"""The full-batch, two-hop GAP comparisons (Figs. 8 and 9). See NOTICE.md."""
from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import Linear
from torch_sparse import SparseTensor, matmul

from diagnostics.comparisons import METHODS, SCALES
from exact_auc import exact_auc
from .graphs import digest, seed_all


class Encoder(nn.Module):
    """Pretrain on labels, then retain the unit-normalized encoder outputs."""
    def __init__(self, classes, width=16):
        super().__init__()
        self.body = nn.Sequential(Linear(-1, width), nn.BatchNorm1d(width), nn.SELU(inplace=True),
                                  Linear(-1, width))
        self.head = nn.Sequential(nn.BatchNorm1d(width), nn.SELU(inplace=True), Linear(-1, classes))

    def encode(self, x):
        return F.normalize(self.body(x), dim=-1)

    def forward(self, x):
        return self.head(self.encode(x))


class Classifier(nn.Module):
    def __init__(self, classes, width=16, dropout=0., activation=nn.SELU, two_layers=False):
        super().__init__()
        self.channels = nn.ModuleList([Linear(-1, width) for _ in range(3)])
        self.transform = nn.Sequential(nn.BatchNorm1d(3 * width), nn.Dropout(dropout, inplace=True),
                                       activation(inplace=True))
        if two_layers:
            self.head = nn.Sequential(Linear(-1, width), nn.BatchNorm1d(width),
                                      nn.Dropout(dropout, inplace=True), activation(inplace=True),
                                      Linear(-1, classes))
        else:
            self.head = Linear(-1, classes)

    def encode(self, inputs):
        projected = [layer(inputs[:, :, hop]) for hop, layer in enumerate(self.channels)]
        return self.transform(F.normalize(torch.cat(projected, dim=1), dim=-1))

    def forward(self, inputs, noise=None):
        h = self.encode(inputs)
        return self.head(h if noise is None else h + noise)


def fit(model, x, y, split, epochs, lr, perturb=None):
    """Use train and validation labels only. Keep the earliest best checkpoint."""
    train, valid = (split[k].sort().values.to(x.device) for k in ('train', 'valid'))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best = -1

    def predict(ids, step):
        if perturb is None:
            return model(x[ids])
        return model(x[ids], perturb(step)[ids])

    for step in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        output = predict(train, step)
        loss = F.nll_loss(output.log_softmax(dim=1), y[train])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            score = int((predict(valid, 0).argmax(1) == y[valid]).sum())
            if score > best:
                best = score
                state = deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model.eval()


def release_noise(group, width, method, sigma, seed):
    """Draw for all nodes before indexing a split so that group IDs stay aligned."""
    if method not in METHODS:
        raise ValueError(f'Unknown GAP comparison: {method}')
    device = group.device
    rng = torch.Generator(device=device).manual_seed(seed)
    if method == 'GAP+CHROMP':
        z = torch.randn((int(group.max()) + 1, width), device=device, generator=rng) * sigma
        return z[group]
    z = torch.randn((len(group), width), device=device, generator=rng) * sigma
    if method == 'GAP+GRASP':
        shared = torch.randn((1, width), device=device, generator=rng) * sigma
        mask = torch.rand(len(group), generator=torch.Generator().manual_seed(seed + 31)) < .707
        z[mask.to(device)] = shared
    return z


def perturb_sum(x, group, sigma, method):
    """Reproduce the independent and shared draws in the aggregation experiment."""
    if method == 'GAP':
        return torch.normal(mean=x, std=sigma)
    if method == 'GAP+CHROMP':
        return x + torch.normal(0., sigma, size=(int(group.max()) + 1, x.shape[1]),
                                device=x.device)[group]
    if method != 'GAP+GRASP':
        raise ValueError(f'Unknown comparison: {method}')
    noise = torch.normal(0., sigma, size=x.shape, device=x.device)
    shared = torch.normal(0., sigma, size=(1, x.shape[1]), device=x.device)
    noise[torch.rand(len(x)) < .707] = shared
    return x + noise


@torch.no_grad()
def aggregate(features, edges, group, seed, sigma=0., method='GAP', *, readout=False):
    device = features.device
    n = len(features)
    edges = edges.to(device)
    adj = SparseTensor(row=edges[1], col=edges[0], sparse_sizes=(n, n))
    x = F.normalize(features, dim=-1)
    channels = x.new_empty((*x.shape, 3))
    channels[:, :, 0] = x
    # Reset the classifier stream after both hops, independently of noise type.
    devices = [device.index] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(10000 + seed)
        for hop in (1, 2):
            signal = matmul(adj, x)
            if sigma and readout:
                key = 3_000_000 + seed * 100003 + hop * 1009
                if method != 'GAP+CHROMP':
                    raise ValueError('The readout study only uses GAP+CHROMP')
                # Physics has 34,493 rows and 8,415 features. Expand groups in small blocks.
                rng = torch.Generator(device=device).manual_seed(key)
                draws = torch.randn((int(group.max()) + 1, x.shape[1]), device=device, generator=rng)
                draws.mul_(sigma)
                for start in range(0, n, 512):
                    signal[start:start + 512].add_(draws[group[start:start + 512]])
            elif sigma:
                signal = perturb_sum(signal, group, sigma, method)
            x = F.normalize(signal, dim=-1)
            del signal
            channels[:, :, hop] = x
    return channels


def assess(h, prediction, graph, split, validation=False, *, counts=False):
    """Use the same release for accuracy and attack. Validation sees only induced edges."""
    mask = split['valid' if validation else 'test']
    correct = prediction[mask].argmax(1).cpu() == graph.y[mask]
    accuracy = int(correct.sum()) / len(mask) if counts else float(correct.float().mean())
    edges = graph.edges
    if validation:
        idx = mask.sort().values
        remap = torch.full((graph.n,), -1, dtype=torch.long)
        remap[idx] = torch.arange(len(idx))
        edges = remap[edges]
        edges = edges[:, (edges >= 0).all(dim=0)]
        h = h[idx]
    auc = exact_auc(h, edges, block=256, backend='search')['raw_auc']
    return auc, accuracy


def gap(graph, device, smoke, cohort, seed):
    """Run one matched block. The placement comparison uses only Photo validation."""
    validation = cohort == 'validation'
    if validation and graph.name != 'amazon-photo':
        raise ValueError('Placement selection uses Photo only')
    placements = {'validation': ('release', 'aggregate', 'aggregate_no0'),
                  'release': ('release',), 'aggregation': ('aggregation',)}[cohort]
    seed_all(seed)
    split = graph.split(seed)
    y, x = graph.y.to(device), graph.x.to(device)
    group = graph.group.to(device)
    epochs = 2 if smoke else 100
    encoder = fit(Encoder(graph.classes).to(device), x, y, split, epochs, .01)
    with torch.no_grad():
        encoded = encoder.encode(x)
    encoder_hash = digest(encoded)
    results = []
    scales = (0., 1.) if smoke else ((0., 1., 2.) if validation else SCALES)
    # All arms see the same clean encoder, split and classifier initialization.
    for placement in placements:
        for sigma in scales:
            for method in (('GAP',) if validation and sigma == 0 else METHODS):
                with torch.random.fork_rng(devices=[encoded.device.index] if encoded.is_cuda else []):
                    channels = aggregate(encoded, graph.edges, group, seed,
                                         0. if placement == 'release' else sigma, method)
                    if placement == 'aggregate_no0':
                        channels[:, :, 0] = 0.

                    def noise(step):
                        phase = 1_000_000 + step if step > 0 else (2_000_000 if step == 0 else 3_000_000)
                        return release_noise(group, 48, method, sigma, phase + seed * 100003)

                    hook = noise if placement == 'release' and sigma else None
                    model = fit(Classifier(graph.classes).to(device), channels, y, split, epochs, .01, hook)
                    with torch.no_grad():
                        h = model.encode(channels)
                        if hook:
                            h = h + hook(0 if validation else -1)
                        prediction = model.head(h)
                    auc, acc = assess(h, prediction, graph, split, validation)
                    row = dict(placement=placement, dataset=graph.name, method=method, sigma=sigma,
                               seed=seed, raw_auc=auc)
                    if validation:
                        row.update(validation_acc=acc)
                    else:
                        row.update(test_acc=acc, encoder_sha256=encoder_hash)
                    results.append(row)
    return {'gap_validation.csv' if validation else 'gap.csv': results}
