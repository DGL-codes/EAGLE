#!/usr/bin/env python3
"""
Train GraphSAGE with entity contrastive learning (InfoNCE).

Full-batch forward + anchor sampling from multi-member entities.
Multiple gradient steps per forward pass to maximize training efficiency.
Early stopping based on validation MRR.

Input: outputs/transaction_graph_<bizdate>.pt (from build_transaction_graph.py)
Output: outputs/graphsage_model_<bizdate>.pth and outputs/graphsage_embeddings_<bizdate>.pt
"""

import os
import argparse
import numpy as np
from graphsage_determinism import (
    configure_graphsage_determinism,
    parse_bool,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
OUTPUTS_DIR = os.path.join(REPO_ROOT, 'outputs')


def apply_cuda_memory_limit(device, limit_gb):
    if float(limit_gb) <= 0:
        return
    if not (device.type == "cuda" and torch.cuda.is_available()):
        print(
            f"CUDA memory limit requested ({float(limit_gb):.2f} GiB) "
            f"but device is {device}; skipping.",
            flush=True,
        )
        return

    cuda_device = torch.device("cuda", torch.cuda.current_device()) if device.index is None else device
    torch.cuda.set_device(cuda_device)
    total_bytes = int(torch.cuda.get_device_properties(cuda_device).total_memory)
    limit_bytes = int(float(limit_gb) * (1024 ** 3))
    if limit_bytes <= 0:
        return

    fraction = min(1.0, float(limit_bytes) / float(total_bytes))
    torch.cuda.set_per_process_memory_fraction(fraction, cuda_device)
    print(
        f"CUDA allocator memory cap: {min(float(limit_gb), total_bytes / (1024 ** 3)):.2f} GiB "
        f"({fraction:.3f} of {total_bytes / (1024 ** 3):.2f} GiB) on {cuda_device}.",
        flush=True,
    )


class SafeLayerNorm(nn.Module):
    def __init__(self, features, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        diff = x - mean
        variance = (diff * diff).mean(dim=-1, keepdim=True)
        return diff * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class EntityGraphSAGE(nn.Module):
    def __init__(self, in_dim=16, hidden_dim=64, out_dim=64, dropout=0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = SafeLayerNorm(hidden_dim)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.norm(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = F.normalize(x, p=2, dim=-1)
        return x


def build_entity_index(entity_labels):
    """
    Build entity-to-node index from entity labels.
    Only includes entities with 2+ members (multi-member).
    """
    entity_to_nodes = defaultdict(list)
    for idx, eid in enumerate(entity_labels.tolist()):
        if eid > 0:
            entity_to_nodes[eid].append(idx)

    multi_member = {eid: nodes for eid, nodes in entity_to_nodes.items() if len(nodes) >= 2}
    entity_ids = sorted(multi_member.keys())
    entity_weights = torch.tensor([min(len(multi_member[eid]), 10) for eid in entity_ids],
                                  dtype=torch.float)

    singleton_count = sum(1 for nodes in entity_to_nodes.values() if len(nodes) == 1)
    print(f"Total entities with labels: {len(entity_to_nodes):,}")
    print(f"  Singletons (excluded): {singleton_count:,}")
    print(f"  Multi-member (2+): {len(multi_member):,}")
    print(f"  Total nodes in multi-member: {sum(len(n) for n in multi_member.values()):,}")

    return multi_member, entity_ids, entity_weights


def split_train_val(entity_ids, val_ratio=0.1, seed=42):
    """Split entity_ids into train/val sets."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(entity_ids))
    val_size = int(len(entity_ids) * val_ratio)
    val_indices = set(perm[:val_size].tolist())
    train_eids = [entity_ids[i] for i in range(len(entity_ids)) if i not in val_indices]
    val_eids = [entity_ids[i] for i in range(len(entity_ids)) if i in val_indices]
    return train_eids, val_eids


def sample_anchors(entity_ids, entity_to_nodes, weights, batch_size=8192, device='cuda'):
    """
    Sample anchor pairs for contrastive learning.
    For each sampled entity, pick 2 random addresses (anchor, positive).
    """
    num_entities = min(batch_size // 2, len(entity_ids))
    sampled_indices = torch.multinomial(weights, num_entities, replacement=False)

    anchors = []
    positives = []
    for idx in sampled_indices.tolist():
        eid = entity_ids[idx]
        nodes = entity_to_nodes[eid]
        chosen = np.random.choice(len(nodes), size=2, replace=False)
        anchors.append(nodes[chosen[0]])
        positives.append(nodes[chosen[1]])

    return (torch.tensor(anchors, dtype=torch.long, device=device),
            torch.tensor(positives, dtype=torch.long, device=device))


def infonce_loss(anchor_emb, positive_emb, temperature=0.07):
    """
    InfoNCE contrastive loss using cross-entropy formulation.
    Each anchor should be most similar to its corresponding positive.
    """
    sim_matrix = torch.mm(anchor_emb, positive_emb.t()) / temperature
    labels = torch.arange(sim_matrix.shape[0], device=anchor_emb.device)
    # Symmetrized loss
    loss = (F.cross_entropy(sim_matrix, labels) + F.cross_entropy(sim_matrix.t(), labels)) / 2
    return loss


def compute_mrr(model, x, edge_index, val_eids, entity_to_nodes, device, max_eval=2000):
    """
    Compute MRR on validation entities.
    For each val entity, pick a query node, find rank of same-entity nodes.
    """
    model.eval()
    with torch.no_grad():
        all_emb = model(x, edge_index)

    # Build val node list and lookup dict
    val_nodes = []
    val_node_to_pos = {}
    for eid in val_eids:
        for node in entity_to_nodes[eid]:
            val_node_to_pos[node] = len(val_nodes)
            val_nodes.append(node)

    if len(val_nodes) < 10:
        return 0.0

    val_node_tensor = torch.tensor(val_nodes, device=device)
    val_emb = all_emb[val_node_tensor]

    ranks = []
    eval_count = 0
    for eid in val_eids:
        nodes = entity_to_nodes[eid]
        if len(nodes) < 2:
            continue

        query_pos = val_node_to_pos[nodes[0]]
        target_pos_set = {val_node_to_pos[n] for n in nodes[1:]}

        query_emb = val_emb[query_pos].unsqueeze(0)
        sims = torch.mm(query_emb, val_emb.t()).squeeze(0)
        # Exclude self
        sims[query_pos] = -float('inf')

        sorted_indices = torch.argsort(sims, descending=True)
        for rank, idx in enumerate(sorted_indices.tolist()):
            if idx in target_pos_set:
                ranks.append(1.0 / (rank + 1))
                break

        eval_count += 1
        if eval_count >= max_eval:
            break

    return np.mean(ranks) if ranks else 0.0


def train(args):
    configure_graphsage_determinism(
        int(args.seed),
        enabled=bool(args.deterministic_training),
        warn_only=bool(args.deterministic_warn_only),
        stage_name="graphsage_core",
    )
    device = torch.device(args.device)
    apply_cuda_memory_limit(device, float(args.cuda_memory_limit_gb))

    # Load graph
    graph_path = os.path.abspath(args.graph_path) if args.graph_path else os.path.join(OUTPUTS_DIR, f'transaction_graph_{args.bizdate}.pt')
    print(f"Loading graph from {graph_path}...", flush=True)
    graph_data = torch.load(graph_path, map_location='cpu', weights_only=False)

    x = graph_data['x'].to(device)
    edge_index = graph_data['edge_index'].to(device)
    entity_labels = graph_data['entity_labels']
    addr_to_idx = graph_data['addr_to_idx']

    print(f"Nodes: {x.shape[0]:,}, Features: {x.shape[1]}", flush=True)
    print(f"Edges: {edge_index.shape[1]:,}", flush=True)

    # Build entity index
    print("\n=== Building entity index ===", flush=True)
    entity_to_nodes, entity_ids, entity_weights = build_entity_index(entity_labels)

    # Train/val split
    train_eids, val_eids = split_train_val(entity_ids, val_ratio=0.1, seed=int(args.seed))
    train_weights = torch.tensor([min(len(entity_to_nodes[eid]), 10) for eid in train_eids],
                                 dtype=torch.float)
    print(f"Train entities: {len(train_eids):,}, Val entities: {len(val_eids):,}", flush=True)

    # Model
    in_dim = x.shape[1]
    model = EntityGraphSAGE(in_dim=in_dim, hidden_dim=args.hidden_dim,
                            out_dim=args.out_dim, dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\nModel: {model}", flush=True)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}", flush=True)

    # Training loop
    best_mrr = 0.0
    patience_counter = 0
    best_epoch = 0

    print(f"\n=== Training for up to {args.epochs} epochs "
          f"({args.steps_per_epoch} steps/epoch) ===", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0

        for step in range(args.steps_per_epoch):
            # Full-batch forward
            all_emb = model(x, edge_index)

            # Sample anchors from train entities
            anchor_idx, positive_idx = sample_anchors(
                train_eids, entity_to_nodes, train_weights,
                batch_size=args.anchor_batch_size, device=device)

            anchor_emb = all_emb[anchor_idx]
            positive_emb = all_emb[positive_idx]

            loss = infonce_loss(anchor_emb, positive_emb, temperature=args.temperature)

            optimizer.zero_grad()
            loss.backward()
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / args.steps_per_epoch

        # Validation
        if epoch % args.eval_every == 0 or epoch == 1:
            mrr = compute_mrr(model, x, edge_index, val_eids, entity_to_nodes, device)
            lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | Val MRR: {mrr:.4f} | LR: {lr:.6f}",
                  flush=True)

            if mrr > best_mrr:
                best_mrr = mrr
                best_epoch = epoch
                patience_counter = 0
                model_path = os.path.abspath(args.output_model_path) if args.output_model_path else os.path.join(OUTPUTS_DIR, f'graphsage_model_{args.bizdate}.pth')
                os.makedirs(os.path.dirname(model_path), exist_ok=True)
                torch.save(model.state_dict(), model_path)
            else:
                patience_counter += 1

            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch}. "
                      f"Best MRR: {best_mrr:.4f} at epoch {best_epoch}", flush=True)
                break
        elif epoch % 5 == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | LR: {lr:.6f}", flush=True)

    # Load best model and generate embeddings
    print(f"\n=== Generating embeddings with best model (epoch {best_epoch}) ===", flush=True)
    model_path = os.path.abspath(args.output_model_path) if args.output_model_path else os.path.join(OUTPUTS_DIR, f'graphsage_model_{args.bizdate}.pth')
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        all_emb = model(x, edge_index)

    emb_path = os.path.abspath(args.output_embeddings_path) if args.output_embeddings_path else os.path.join(OUTPUTS_DIR, f'graphsage_embeddings_{args.bizdate}.pt')
    os.makedirs(os.path.dirname(emb_path), exist_ok=True)
    torch.save({
        'embeddings': all_emb.cpu(),
        'addr_to_idx': addr_to_idx,
    }, emb_path)
    print(f"Saved embeddings to {emb_path}", flush=True)
    print(f"  Shape: {all_emb.shape}", flush=True)

    # Summary
    print(f"\n{'=' * 60}", flush=True)
    print(f"SUMMARY", flush=True)
    print(f"  Best epoch: {best_epoch}", flush=True)
    print(f"  Best val MRR: {best_mrr:.4f}", flush=True)
    print(f"  Embedding shape: {all_emb.shape}", flush=True)
    print(f"  Model saved: {model_path}", flush=True)
    print(f"  Embeddings saved: {emb_path}", flush=True)
    print(f"{'=' * 60}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train GraphSAGE for entity contrastive learning')
    parser.add_argument('--bizdate', type=str, required=True, help='experiment signature (e.g. eagle_core)')
    parser.add_argument('--graph_path', type=str, default='', help='input transaction graph; defaults to outputs/transaction_graph_<bizdate>.pt')
    parser.add_argument('--output_model_path', type=str, default='', help='output GraphSAGE checkpoint path')
    parser.add_argument('--output_embeddings_path', type=str, default='', help='output GraphSAGE embedding artifact path')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--out_dim', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--temperature', type=float, default=0.07)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--steps_per_epoch', type=int, default=10,
                        help='number of gradient steps per epoch (each includes full-batch forward)')
    parser.add_argument('--anchor_batch_size', type=int, default=8192)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--eval_every', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--deterministic_training',
        type=parse_bool,
        default=parse_bool(os.environ.get('GRAPH_SAGE_DETERMINISTIC_TRAINING', '1')),
        help='Enable strict deterministic GraphSAGE training controls.')
    parser.add_argument(
        '--deterministic_warn_only',
        type=parse_bool,
        default=parse_bool(os.environ.get('GRAPH_SAGE_DETERMINISTIC_WARN_ONLY', '0')),
        help='Warn instead of raising if PyTorch detects a nondeterministic op.')
    parser.add_argument(
        '--cuda_memory_limit_gb',
        type=float,
        default=0.0,
        help='Optional per-process CUDA allocator cap in GiB. 0 disables the cap.')
    args = parser.parse_args()
    train(args)
