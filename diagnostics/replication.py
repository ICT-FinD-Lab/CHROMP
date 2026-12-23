"""Table S-V and the accompanying whitening and group-recovery checks.

Each call evaluates one release on CPU. The three group-centering attacks
differ in what they know at inference time. Only the last uses memberships.
"""
import hashlib

import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch.nn.functional as F

from model import center_by_group
from .adaptive import SEED, correlation, oriented_auc, pair_mlp
from .selection import sample_balanced_validation_pairs


def tensor_digest(*tensors):
    result = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        result.update(str((array.dtype, array.shape)).encode())
        result.update(array.tobytes())
    return result.hexdigest()


def estimate_groups(centered, eigenvectors, eigenvalues, known_k=None):
    """Find clusters using the released matrix alone, optionally given their count."""
    if known_k is None:
        floor = eigenvalues.max().clamp_min(torch.finfo(centered.dtype).eps) * 1e-5
        descending = eigenvalues.flip(0).clamp_min(floor)
        end = min(127, centered.size(1) // 2, len(centered) - 1)
        if not end:
            raise ValueError('Need at least two nodes and two features')
        rank = int(torch.argmax(descending[:end] / descending[1:end + 1])) + 1
        k = rank + 1
    else:
        k = int(known_k)
        rank = min(centered.size(1), k - 1)
    if k == 1:
        return torch.zeros(len(centered), dtype=torch.long)
    coordinates = centered.mm(eigenvectors[:, -rank:].flip(1)).contiguous().numpy()
    clusters = KMeans(n_clusters=k, init='k-means++', n_init=10,
                      random_state=17, algorithm='lloyd').fit_predict(coordinates)
    labels = torch.from_numpy(clusters).long()
    if len(labels.unique()) != k:
        raise ValueError('Degenerate partition')
    return labels


def cosine(x, pairs):
    h = F.normalize(x, dim=1)
    return torch.cat([(h[i] * h[j]).sum(dim=1) for i, j in pairs.split(65_536, dim=1)])


def evaluate(embeddings, edge_index, split, group=None):
    """Score disjoint, balanced validation and test pairs from a single release."""
    x = embeddings.detach().cpu().float()
    if x.ndim != 2 or not torch.isfinite(x).all():
        raise ValueError('Expected a finite node-by-feature matrix')
    train, valid, test = (split[key].detach().cpu().long().flatten() for key in ('train', 'valid', 'test'))
    if not torch.equal(torch.cat([train, valid, test]).sort().values, torch.arange(len(x))):
        raise ValueError('Expected disjoint node splits covering this graph')
    edges = edge_index.detach().cpu().long()
    vp, vy = sample_balanced_validation_pairs(edges, valid, len(x), 50_000, SEED)
    tp, ty = sample_balanced_validation_pairs(edges, test, len(x), 100_000, SEED + 1)

    def score(h, metric=correlation):
        return oriented_auc(vy, metric(h, vp), ty, metric(h, tp))

    centered = x - x.mean(0, keepdim=True)
    lam, basis = torch.linalg.eigh(centered.t().mm(centered) / (len(x) - 1))
    floor = lam.max().clamp_min(torch.finfo(x.dtype).eps) * 1e-5
    pca = centered.mm(basis) * lam.clamp_min(floor).rsqrt().unsqueeze(0)
    attacks = dict(correlation=score(x), whitened_correlation=score(pca),
                   zca_correlation=score(pca.mm(basis.t())), whitened_cosine=score(pca, cosine))
    result = dict(validation_pair_count=len(vy), test_pair_count=len(ty), attacks=attacks,
                  split_tensor_sha256=tensor_digest(train, valid, test),
                  pairs_sha256=tensor_digest(vp, vy, tp, ty))
    if group is not None:
        with threadpool_limits(limits=2):
            blind = estimate_groups(centered, basis, lam)
            attacks['estimated_groups'] = score(center_by_group(x, blind))
            supplied = group.detach().cpu().long().flatten()
            k = len(supplied.unique())
            fixed = estimate_groups(centered, basis, lam, known_k=k)
            attacks['known_k'] = score(center_by_group(x, fixed))
            attacks['known_groups'] = score(center_by_group(x, supplied))
            result.update(k=k, estimated_k=len(blind.unique()))

    valid_logits, test_logits = pair_mlp(x, valid, vp, vy, tp)
    attacks['pair_mlp'] = oriented_auc(vy, valid_logits, ty, test_logits)
    gen = torch.Generator().manual_seed(20261217)
    # Apply the same 20 coordinate sign draws across methods of equal width.
    result['sign_trials'] = [score(pca * (torch.randint(0, 2, (x.size(1),), generator=gen) * 2. - 1.))
                             for _ in range(20)]
    return result
