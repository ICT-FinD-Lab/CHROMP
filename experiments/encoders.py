"""Train the clean selection encoders and the separate unnormalized GCN sweep."""
from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops

from exact_auc import exact_auc
from model import MPNNs
from .graphs import config, seed_all

CLEAN_EPOCHS = {
    'cora': 500, 'citeseer': 500, 'pubmed': 1500, 'amazon-computer': 3000,
    'amazon-photo': 1500, 'coauthor-cs': 3000, 'coauthor-physics': 1000, 'wikics': 500,
}


@dataclass
class Representation:
    x: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor
    valid: torch.Tensor
    y: torch.Tensor


def accuracy(logits, labels, indices):
    return (logits[indices].argmax(dim=1) == labels[indices]).float().mean()


def train(graph, backbone, profile, *, seed, device, smoke, sigma=0., sweep=False):
    """Mirror train.py's pre-update validation and first-maximum checkpoint rule.

    For the sweep all five restarts consume one RNG stream for a given scale.
    Selection studies never score test labels.
    """
    seed_all(seed)
    split = graph.split()
    x, y = graph.x.to(device), graph.y.to(device)
    edge = add_self_loops(graph.edges, num_nodes=graph.n)[0].to(device)
    train_idx, valid = split['train'].to(device), split['valid'].to(device)
    model = MPNNs(
        x.shape[1], 16 if smoke else profile['hidden_channels'], graph.classes,
        gnn=backbone, local_layers=profile['local_layers'], dropout=profile['dropout'],
        heads=profile['num_heads'], pre_ln=profile['pre_ln'], pre_linear=profile['pre_linear'],
        res=profile['res'], ln=profile['ln'], bn=profile['bn'], jk=profile['jk'],
        defence_limit=True, defence_sigma=sigma, group=graph.group.to(device) if sweep else None,
    ).to(device)
    for run in range(5 if sweep and not smoke else 1):
        model.reset_parameters()
        optimizer = torch.optim.Adam(model.parameters(), lr=profile['lr'],
                                     weight_decay=profile['weight_decay'])
        best = -1
        for _ in range(2 if smoke else profile['epochs']):
            model.eval()
            with torch.no_grad():
                logits = model(x, edge)
                score = int((logits[valid].argmax(1) == y[valid]).sum())
                if score > best:
                    best = score
                    checkpoint = deepcopy(model.state_dict())
                    if sweep:
                        test = split['test'].to(device)
                        test_acc = int((logits[test].argmax(1) == y[test]).sum()) / len(test)
            model.train()
            logp = F.log_softmax(model(x, edge), dim=1)
            loss = F.nll_loss(logp[train_idx], y[train_idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.load_state_dict(checkpoint)
        model.eval()
        with torch.no_grad():
            features, _ = model(x, edge, get_embedding=True)
        if sweep:
            auc = exact_auc(features, graph.edges, backend='search')['raw_auc']
            yield dict(dataset=graph.name, sigma=sigma, run=run, raw_auc=auc, test_acc=test_acc)
        else:
            yield Representation(features, model.pred_local.weight.detach(),
                                 model.pred_local.bias.detach(), valid, y)


def clean(graph, backbone, device, smoke):
    profile = config('original_main_table')[graph.name][backbone]
    profile['epochs'] = CLEAN_EPOCHS[graph.name]
    return next(train(graph, backbone, profile, seed=123, device=device, smoke=smoke))


def tradeoff(graph, device, smoke, sigma):
    """Figure 7 has its own training budget and uses neither LN nor BN."""
    settings = config('gcn_sweep')[graph.name]
    if sigma not in settings['sigmas']:
        raise ValueError(f'Not a Figure 7 scale for {graph.name}: {sigma}')
    profile = dict(hidden_channels=settings['hidden'], local_layers=settings['layers'],
                   dropout=settings['dropout'], res=settings['res'], num_heads=1, pre_ln=False,
                   pre_linear=False, jk=False, ln=False, bn=False, weight_decay=settings['weight_decay'],
                   epochs=settings['epochs'], lr=settings['lr'])
    rows = train(graph, 'gcn', profile, seed=settings['seed'], device=device, smoke=smoke,
                 sigma=sigma, sweep=True)
    return {'gcn_sweep.csv': list(rows)}
