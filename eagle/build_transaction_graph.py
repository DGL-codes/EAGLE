#!/usr/bin/env python3
"""
Build a directed transaction graph from Ethereum transaction CSV files for GraphSAGE training.

Node features: 16-dim hand-crafted features (transaction volume, diversity, time, structure).
Edge: directed (from -> to), deduplicated.
Labels: entity_id and exchange_bitmask from entity_mapping.pkl / exchange_mapping.pkl.

Output: outputs/transaction_graph_<bizdate>.pt
"""

import os
import sys
import pickle as pkl
import numpy as np
import torch
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, 'data')
DEFAULT_RESOURCE_DIR = DEFAULT_DATA_DIR
OUTPUTS_DIR = os.path.join(REPO_ROOT, 'outputs')

CSV_FILE_BASES = [
    'normal_eoa_transaction_out_slice_1000K',
    'normal_eoa_transaction_in_slice_1000K',
    'phisher_transaction_out',
    'phisher_transaction_in',
    'dean_trans_out_new',
    'dean_trans_in_new',
    'tornado_trans_out_removed',
    'tornado_trans_in_removed',
]


def build_csv_files(erc20=False):
    suffix = "_erc20" if erc20 else ""
    return [base + suffix + ".csv" for base in CSV_FILE_BASES]


def load_exchange_accounts(resource_dir):
    """Load exchange account addresses. Returns set of addr_lower."""
    account_csv_dir = os.path.join(resource_dir, 'accounts')
    if not os.path.isdir(account_csv_dir):
        print(f"WARNING: exchange account directory not found: {account_csv_dir}", flush=True)
        return set()
    accounts = set()
    for fname in sorted(os.listdir(account_csv_dir)):
        if not fname.endswith('.csv'):
            continue
        filepath = os.path.join(account_csv_dir, fname)
        with open(filepath, 'r') as f:
            f.readline()  # skip header
            for line in f:
                addr = line.split(',')[0].strip().lower()
                if addr:
                    accounts.add(addr)
    print(f"Exchange accounts loaded: {len(accounts):,}", flush=True)
    return accounts


class AddrStats:
    """Memory-efficient per-address running statistics."""
    __slots__ = ['out_val_sum', 'in_val_sum', 'out_count', 'in_count',
                 'out_uniq', 'in_uniq', 'ts_min', 'ts_max', 'ts_count',
                 'ts_sum', 'ts_sq_sum', 'last_ts', 'gap_sum', 'gap_sq_sum', 'gap_count']

    def __init__(self):
        self.out_val_sum = 0.0
        self.in_val_sum = 0.0
        self.out_count = 0
        self.in_count = 0
        self.out_uniq = set()
        self.in_uniq = set()
        self.ts_min = float('inf')
        self.ts_max = float('-inf')
        self.ts_count = 0
        self.ts_sum = 0.0
        self.ts_sq_sum = 0.0
        # For gap statistics: track sorted timestamps is expensive,
        # so we'll use a simpler approach later
        self.last_ts = None
        self.gap_sum = 0.0
        self.gap_sq_sum = 0.0
        self.gap_count = 0


def scan_csvs(data_dir, csv_files):
    """
    Single-pass scan of CSV files collecting per-address running statistics and edges.
    Memory-efficient: stores only aggregate stats, not raw value lists.
    """
    print("\n=== Scanning CSVs (single pass) ===", flush=True)

    stats = defaultdict(AddrStats)
    edges = set()
    total_lines = 0

    for fname in csv_files:
        filepath = os.path.join(data_dir, fname)
        if not os.path.exists(filepath):
            print(f"  WARNING: {fname} not found, skipping", flush=True)
            continue

        print(f"  Scanning {fname}...", flush=True)
        count = 0
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.split(',')
                if len(parts) < 12:
                    continue
                count += 1

                from_addr = parts[5].strip().lower()
                to_addr = parts[6].strip().lower()
                try:
                    value = float(parts[7].strip())
                except (ValueError, IndexError):
                    value = 0.0
                try:
                    timestamp = int(parts[11].strip())
                except (ValueError, IndexError):
                    timestamp = 0

                # Edge (directed, no self-loops)
                if from_addr != to_addr:
                    edges.add((from_addr, to_addr))

                # From address: outgoing transaction
                s = stats[from_addr]
                s.out_val_sum += value
                s.out_count += 1
                s.out_uniq.add(to_addr)

                # To address: incoming transaction
                s2 = stats[to_addr]
                s2.in_val_sum += value
                s2.in_count += 1
                s2.in_uniq.add(from_addr)

                # Timestamp stats for both
                for addr in (from_addr, to_addr):
                    st = stats[addr]
                    if timestamp > 0:
                        if timestamp < st.ts_min:
                            st.ts_min = timestamp
                        if timestamp > st.ts_max:
                            st.ts_max = timestamp
                        st.ts_count += 1

        total_lines += count
        print(f"    Lines: {count:,}", flush=True)

    print(f"\nTotal transaction lines: {total_lines:,}", flush=True)
    print(f"Unique addresses: {len(stats):,}", flush=True)
    print(f"Unique directed edges: {len(edges):,}", flush=True)

    return stats, edges


def compute_gap_stats(stats, data_dir, csv_files):
    """
    Second pass through CSVs to compute timestamp gap statistics.
    We need sorted timestamps per address for gap computation.
    To save memory, process in chunks by collecting timestamps per address
    only for addresses that have >1 transaction.
    """
    print("\n=== Pass 2: Computing timestamp gap statistics ===", flush=True)

    # Collect all timestamps per address (only those with >1 tx)
    multi_tx_addrs = {addr for addr, s in stats.items() if s.ts_count > 1}
    print(f"  Addresses with >1 timestamp: {len(multi_tx_addrs):,}", flush=True)

    # Use a dict of lists, but only for multi-tx addresses
    addr_timestamps = defaultdict(list)

    for fname in csv_files:
        filepath = os.path.join(data_dir, fname)
        if not os.path.exists(filepath):
            continue
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.split(',')
                if len(parts) < 12:
                    continue
                from_addr = parts[5].strip().lower()
                to_addr = parts[6].strip().lower()
                try:
                    timestamp = int(parts[11].strip())
                except (ValueError, IndexError):
                    continue
                if timestamp <= 0:
                    continue
                if from_addr in multi_tx_addrs:
                    addr_timestamps[from_addr].append(timestamp)
                if to_addr in multi_tx_addrs:
                    addr_timestamps[to_addr].append(timestamp)

    # Compute gap stats
    for addr, timestamps in addr_timestamps.items():
        ts = sorted(set(timestamps))  # deduplicate and sort
        if len(ts) < 2:
            continue
        gaps = [ts[j+1] - ts[j] for j in range(len(ts)-1)]
        s = stats[addr]
        s.gap_sum = sum(gaps)
        s.gap_count = len(gaps)
        s.gap_sq_sum = sum(g*g for g in gaps)

    del addr_timestamps
    print("  Gap stats computed.", flush=True)


def build_features(stats, idx_to_addr, exchange_accounts):
    """
    Compute 16-dim hand-crafted features for each node from running statistics.
    """
    N = len(idx_to_addr)
    features = np.zeros((N, 16), dtype=np.float32)

    for i, addr in enumerate(idx_to_addr):
        s = stats.get(addr)
        if s is None:
            continue

        # Dim 0-3: Transaction volume
        features[i, 0] = np.log1p(s.out_val_sum)
        features[i, 1] = np.log1p(s.in_val_sum)
        features[i, 2] = np.log1p(s.out_count)
        features[i, 3] = np.log1p(s.in_count)

        # Dim 4-5: Diversity (unique counterparties)
        features[i, 4] = np.log1p(len(s.out_uniq))
        features[i, 5] = np.log1p(len(s.in_uniq))

        # Dim 6-7: HHI approximation
        # Without per-target values, approximate as 1/num_unique (uniform distribution)
        n_out = len(s.out_uniq)
        features[i, 6] = 1.0 / n_out if n_out > 0 else 1.0
        n_in = len(s.in_uniq)
        features[i, 7] = 1.0 / n_in if n_in > 0 else 1.0

        # Dim 8-11: Time patterns
        if s.ts_count > 0 and s.ts_min < float('inf'):
            timespan = s.ts_max - s.ts_min
            features[i, 8] = np.log1p(timespan)

            if s.gap_count > 0:
                avg_gap = s.gap_sum / s.gap_count
                var_gap = s.gap_sq_sum / s.gap_count - avg_gap * avg_gap
                std_gap = np.sqrt(max(var_gap, 0.0))
                features[i, 9] = np.log1p(avg_gap)
                features[i, 10] = np.log1p(std_gap)
                # Burstiness
                denom = std_gap + avg_gap
                if denom > 0:
                    features[i, 11] = (std_gap - avg_gap) / denom

        # Dim 12-15: Structural
        degree = len(s.out_uniq) + len(s.in_uniq)
        features[i, 12] = np.log1p(degree)

        total_tx = s.out_count + s.in_count
        if total_tx > 0:
            features[i, 13] = s.in_count / total_tx  # in_out_ratio

        features[i, 14] = 1.0 if addr in exchange_accounts else 0.0

        # contract-like: many unique senders, few unique targets
        if len(s.in_uniq) > 100 and len(s.out_uniq) <= 5:
            features[i, 15] = 1.0

    # Normalize features (per-column z-score, skip binary columns 14, 15)
    for col in range(14):
        col_data = features[:, col]
        mean = col_data.mean()
        std = col_data.std()
        if std > 1e-8:
            features[:, col] = (col_data - mean) / std

    return features


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Build transaction graph for GraphSAGE')
    parser.add_argument('--bizdate', type=str, required=True, help='experiment signature (e.g. bert4eth_exp_v8)')
    parser.add_argument('--data_dir', type=str, default=DEFAULT_DATA_DIR, help='directory containing raw transaction CSVs')
    parser.add_argument(
        '--resource_dir',
        type=str,
        default=DEFAULT_RESOURCE_DIR,
        help='directory containing accounts/ for exchange-account indicators; defaults to EAGLE/data',
    )
    parser.add_argument('--erc20', action='store_true', help='use *_erc20.csv files instead of base transaction CSVs')
    parser.add_argument(
        '--entity_mapping_path',
        type=str,
        default=os.path.join(OUTPUTS_DIR, 'entity_mapping.pkl'),
        help='path to entity_mapping.pkl',
    )
    parser.add_argument(
        '--exchange_mapping_path',
        type=str,
        default=os.path.join(OUTPUTS_DIR, 'exchange_mapping.pkl'),
        help='path to exchange_mapping.pkl',
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default='',
        help='override output path; defaults to outputs/transaction_graph_<bizdate>.pt',
    )
    args = parser.parse_args()
    csv_files = build_csv_files(erc20=args.erc20)
    data_dir = os.path.abspath(args.data_dir)
    resource_dir = os.path.abspath(args.resource_dir)
    entity_mapping_path = os.path.abspath(args.entity_mapping_path)
    exchange_mapping_path = os.path.abspath(args.exchange_mapping_path)
    output_path = os.path.abspath(args.output_path) if args.output_path else os.path.join(OUTPUTS_DIR, f'transaction_graph_{args.bizdate}.pt')

    print("=" * 60, flush=True)
    print(f"Building Transaction Graph for GraphSAGE (bizdate={args.bizdate})", flush=True)
    print(f"Data directory: {data_dir}", flush=True)
    print(f"Resource directory: {resource_dir}", flush=True)
    print(f"Entity mapping path: {entity_mapping_path}", flush=True)
    print(f"Exchange mapping path: {exchange_mapping_path}", flush=True)
    print(f"Output path: {output_path}", flush=True)
    print(f"ERC20 mode: {args.erc20}", flush=True)
    print("=" * 60, flush=True)

    # Load exchange accounts
    exchange_accounts = load_exchange_accounts(resource_dir)

    # Scan CSVs (single pass for stats + edges)
    stats, edges_str = scan_csvs(data_dir, csv_files)

    # Compute gap statistics (second pass for timestamps)
    compute_gap_stats(stats, data_dir, csv_files)

    # Build node index
    idx_to_addr = sorted(stats.keys())
    addr_to_idx = {addr: i for i, addr in enumerate(idx_to_addr)}
    N = len(idx_to_addr)
    print(f"\nTotal nodes: {N:,}", flush=True)

    # Compute node features (16-dim)
    print("\n=== Computing node features (16-dim) ===", flush=True)
    features = build_features(stats, idx_to_addr, exchange_accounts)
    print(f"Feature matrix shape: {features.shape}", flush=True)

    # Free stats memory (release the sets inside)
    for s in stats.values():
        s.out_uniq = None
        s.in_uniq = None
    del stats

    # Build edge_index (convert string edges to index edges)
    print("\n=== Building edge_index ===", flush=True)
    src_list = []
    dst_list = []
    for from_addr, to_addr in edges_str:
        src_list.append(addr_to_idx[from_addr])
        dst_list.append(addr_to_idx[to_addr])
    del edges_str

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    del src_list, dst_list
    print(f"edge_index shape: {edge_index.shape}", flush=True)

    # Load entity mapping
    print("\n=== Loading entity/exchange mappings ===", flush=True)
    entity_labels = torch.zeros(N, dtype=torch.long)
    exchange_labels = torch.zeros(N, dtype=torch.long)

    if os.path.exists(entity_mapping_path):
        with open(entity_mapping_path, 'rb') as f:
            entity_mapping = pkl.load(f)
        mapped = 0
        for addr, eid in entity_mapping.items():
            idx = addr_to_idx.get(addr)
            if idx is not None:
                entity_labels[idx] = eid
                mapped += 1
        print(f"Entity mapping: {mapped:,}/{len(entity_mapping):,} addresses found in graph", flush=True)
        del entity_mapping
    else:
        print(f"WARNING: {entity_mapping_path} not found", flush=True)

    if os.path.exists(exchange_mapping_path):
        with open(exchange_mapping_path, 'rb') as f:
            exchange_mapping = pkl.load(f)
        mapped = 0
        for addr, bitmask in exchange_mapping.items():
            idx = addr_to_idx.get(addr)
            if idx is not None:
                exchange_labels[idx] = bitmask
                mapped += 1
        print(f"Exchange mapping: {mapped:,}/{len(exchange_mapping):,} addresses found in graph", flush=True)
        del exchange_mapping
    else:
        print(f"WARNING: {exchange_mapping_path} not found", flush=True)

    # Entity stats
    num_with_entity = (entity_labels > 0).sum().item()
    unique_entities = len(set(entity_labels[entity_labels > 0].tolist()))
    print(f"\nNodes with entity label: {num_with_entity:,}", flush=True)
    print(f"Unique entities in graph: {unique_entities:,}", flush=True)

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"\n=== Saving to {output_path} ===", flush=True)
    graph_data = {
        'x': torch.tensor(features, dtype=torch.float32),
        'edge_index': edge_index,
        'addr_to_idx': addr_to_idx,
        'idx_to_addr': idx_to_addr,
        'entity_labels': entity_labels,
        'exchange_labels': exchange_labels,
    }
    torch.save(graph_data, output_path)

    file_size = os.path.getsize(output_path) / (1024 * 1024)

    # Summary
    print(f"\n{'=' * 60}", flush=True)
    print(f"SUMMARY", flush=True)
    print(f"  Nodes: {N:,}", flush=True)
    print(f"  Edges: {edge_index.shape[1]:,}", flush=True)
    print(f"  Feature dims: {features.shape[1]}", flush=True)
    print(f"  Nodes with entity: {num_with_entity:,}", flush=True)
    print(f"  Unique entities: {unique_entities:,}", flush=True)
    print(f"  Output: {output_path} ({file_size:.1f} MB)", flush=True)
    print(f"{'=' * 60}", flush=True)


if __name__ == '__main__':
    main()
