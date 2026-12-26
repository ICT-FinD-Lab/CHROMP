"""Alternative readouts for Fig. S1, on a separate block of five seeds."""
from copy import deepcopy

import torch
import torch.nn.functional as F

from diagnostics.comparisons import SCALES
from .gap import Classifier, aggregate, assess, fit, release_noise
from .graphs import seed_all


@torch.no_grad()
def ridge(features, train, labels, classes):
    """Centered linear ridge regression, with an unpenalized intercept (Photo)."""
    x = features[train].double()
    mean = x.mean(0)
    x = x - mean
    y = F.one_hot(labels[train], num_classes=classes).double()
    prior = y.mean(0)
    gram = x.T @ x
    gram.diagonal().add_(.01)
    coef = torch.cholesky_solve(x.T @ (y - prior), torch.linalg.cholesky(gram))
    return ((features.double() - mean) @ coef + prior).softmax(dim=1).float()


def refit(initial, h, y, train, valid, epochs):
    """Refit only the last linear map. Epoch zero is also eligible."""
    head = deepcopy(initial)
    optimizer = torch.optim.Adam(head.parameters(), lr=.003)
    best = None
    for step in range(epochs + 1):
        if step:
            head.train()
            optimizer.zero_grad()
            F.cross_entropy(head(h[train]), y[train]).backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            logits = head(h[valid])
            key = int((logits.argmax(1) == y[valid]).sum()), -float(F.cross_entropy(logits, y[valid]))
            if best is None or key > best:
                best, checkpoint = key, deepcopy(head.state_dict())
    head.load_state_dict(checkpoint)
    return head


@torch.no_grad()
def propagate(features, base, train, labels):
    """WikiCS. Build a symmetric 10-NN graph from the noisy features alone."""
    z = F.normalize(features, dim=1)
    n = len(z)
    indices, weights = [], []
    for i in range(0, n, 256):
        dots = z[i:i+256] @ z.T
        dots[:, i:i+len(dots)].fill_diagonal_(-torch.inf)
        scores, ids = dots.topk(min(n - 1, 60), dim=1)
        indices.append(ids[:, :10])
        weights.append((scores[:, :10] / .2).softmax(dim=1))
    target = torch.cat(indices).flatten()
    source = torch.arange(n, device=z.device).repeat_interleave(10)
    mat = torch.sparse_coo_tensor(torch.stack((source, target)), torch.cat(weights).flatten(), (n, n))
    mat = (mat + mat.T).coalesce()
    row = mat.indices()[0]
    degree = z.new_zeros(n).scatter_add_(0, row, mat.values())
    transition = torch.sparse_coo_tensor(mat.indices(), mat.values() / degree[row], (n, n)).coalesce()
    anchor = F.one_hot(labels[train], num_classes=base.shape[1]).to(base.dtype)
    result = base.clone()
    result[train] = anchor
    for _ in range(50):
        result = .7 * torch.sparse.mm(transition, result) + .3 * base
        result[train] = anchor
    return result


def readouts(graph, device, smoke, seed):
    """Fit one unperturbed model per seed. At zero noise keep its original predictions."""
    seed_all(seed)
    split = graph.split(seed)
    x, y = graph.x.to(device), graph.y.to(device)
    group = graph.group.to(device)
    train, valid = (split[k].sort().values.to(device) for k in ('train', 'valid'))
    photo = graph.name == 'amazon-photo'
    model = Classifier(graph.classes, width=128, dropout=.5, two_layers=photo,
                       activation=torch.nn.SELU if photo else torch.nn.ReLU).to(device)
    channels = aggregate(x, graph.edges, group, seed)
    fit(model, channels, y, split, 2 if smoke else 400, .003)
    rows = []
    for sigma in ((0., 1.) if smoke else SCALES):
        if sigma:
            del channels
            channels = aggregate(x, graph.edges, group, seed, sigma, 'GAP+CHROMP', readout=True)
        with torch.no_grad():
            h = model.encode(channels)
            if sigma and graph.name != 'wikics':
                h += release_noise(group, h.shape[1], 'GAP+CHROMP', sigma, 4_000_000 + seed * 100003)
        if sigma and photo:
            prediction = ridge(h, train, y, graph.classes)
        else:
            head = model.head
            if sigma:
                seed_all(5_000_000 + seed * 1009 + int(sigma * 1000))
                head = refit(head, h, y, train, valid, 2 if smoke else 160)
            with torch.no_grad():
                prediction = head(h).softmax(dim=1)
            if sigma and graph.name == 'wikics':
                prediction = propagate(h, prediction, train, y)
        auc, acc = assess(h, prediction, graph, split, counts=True)
        rows.append(dict(dataset=graph.name, sigma=sigma, seed=seed, raw_auc=auc, test_acc=acc))
    return {'gap_readouts.csv': rows}
