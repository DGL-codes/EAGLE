#!/usr/bin/env python3
"""
Build EAGLE entity and exchange mappings from exchange-mediated transactions.

Pipeline:
1. Load exchange account addresses from data/accounts/*.csv
2. Load hot wallets from data/hot_wallet.csv
3. Scan OUT/IN training files to find exchange-mediated address-account links
4. Omnibus detection: accounts with >50 senders and isolated ratio >70% -> blacklist
5. Manual blacklist: 5 Etherscan-verified abnormal addresses
6. High-fanout sender filter: web3 sending to >50 different accounts -> exclude
7. Rule 5: web3 per exchange sends to exactly 1 clean account
8. Union-find merge: web3 sharing same clean account -> same entity
9. Assign entity_ids and exchange_bitmasks
10. Output entity_mapping.pkl and exchange_mapping.pkl
"""

import os
import argparse
import pickle as pkl
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, 'data')
DEFAULT_RESOURCE_DIR = DEFAULT_DATA_DIR
DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, 'outputs')
DATA_DIR = DEFAULT_DATA_DIR
RESOURCE_DIR = DEFAULT_RESOURCE_DIR

# 4 OUT training file base names (without extension)
OUT_FILE_BASES = [
    'normal_eoa_transaction_out_slice_1000K',
    'phisher_transaction_out',
    'dean_trans_out_new',
    'tornado_trans_out_removed',
]

# 4 IN training file base names
IN_FILE_BASES = [
    'normal_eoa_transaction_in_slice_1000K',
    'phisher_transaction_in',
    'dean_trans_in_new',
    'tornado_trans_in_removed',
]

# 5 addresses confirmed abnormal on Etherscan
MANUAL_BLACKLIST = {
    '0x97122ddca38c29b7653d52b07998d06a7128fa0b',  # Huobi_HTX, 314 senders
    '0xefb2e870b14d7e555a31b392541acf002dae6ae9',  # Bithumb, 301 senders
    '0x0016c0d0343e8f2c3a7b6a51606b84b1545ec606',  # Bithumb, 63 senders
    '0x912fd21d7a69678227fe6d08c64222db41477ba0',  # Coinone, 274 senders
    '0x000f422887ea7d370ff31173fd3b46c8f66a5b1c',  # Coinbase, 159 senders
}


class UnionFind:
    def __init__(self):
        self.parent = {}
        self.rank = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_accounts():
    """Load all exchange account addresses. Returns {addr_lower: exchange_name}."""
    account_csv_dir = os.path.join(RESOURCE_DIR, 'accounts')
    if not os.path.isdir(account_csv_dir):
        raise FileNotFoundError("Exchange account directory not found: {}".format(account_csv_dir))
    account_to_exchange = {}
    csv_files = sorted([f for f in os.listdir(account_csv_dir) if f.endswith('.csv')])
    for fname in csv_files:
        exchange_name = fname.replace('_accounts.csv', '')
        filepath = os.path.join(account_csv_dir, fname)
        count = 0
        with open(filepath, 'r') as f:
            f.readline()  # skip header
            for line in f:
                addr = line.split(',')[0].strip().lower()
                if addr:
                    account_to_exchange[addr] = exchange_name
                    count += 1
        print("  {}: {:,} accounts".format(exchange_name, count))
    print("Total accounts: {:,}".format(len(account_to_exchange)))
    return account_to_exchange


def load_hot_wallets():
    """Load hot wallet addresses. Returns set of addr_lower."""
    hot_wallets = set()
    filepath = os.path.join(RESOURCE_DIR, 'hot_wallet.csv')
    if not os.path.exists(filepath):
        raise FileNotFoundError("Hot wallet file not found: {}".format(filepath))
    with open(filepath, 'r') as f:
        f.readline()  # skip header
        for line in f:
            parts = line.strip().split(',')
            if parts[0]:
                hot_wallets.add(parts[0].strip().lower())
    print("Hot wallets: {}".format(len(hot_wallets)))
    return hot_wallets


def scan_out_files(account_to_exchange, hot_wallets, out_files=None):
    """
    Scan OUT training files. For each transaction where:
    - to_address is an account
    - from_address is NOT a hot wallet and NOT an account
    Record (from_address, to_address, exchange).

    Returns:
    - web3_targets: {web3_addr: set of (account_addr, exchange_name)}
    - account_senders: {account_addr: set of web3_addr}
    """
    web3_targets = defaultdict(set)
    account_senders = defaultdict(set)

    for fname in out_files:
        filepath = os.path.join(DATA_DIR, fname)
        if not os.path.exists(filepath):
            print("  WARNING: {} not found, skipping".format(fname))
            continue
        print("  Scanning {}...".format(fname))
        count = 0
        matched = 0
        with open(filepath, 'r') as f:
            for line in f:
                count += 1
                parts = line.split(',')
                if len(parts) < 7:
                    continue
                from_addr = parts[5].strip().lower()
                to_addr = parts[6].strip().lower()

                # to_addr must be an account
                exchange = account_to_exchange.get(to_addr)
                if exchange is None:
                    continue

                # from_addr must NOT be a hot wallet or account
                if from_addr in hot_wallets:
                    continue
                if from_addr in account_to_exchange:
                    continue

                web3_targets[from_addr].add((to_addr, exchange))
                account_senders[to_addr].add(from_addr)
                matched += 1

        print("    Lines: {:,}, Matched: {:,}".format(count, matched))

    print("Unique web3 senders: {:,}".format(len(web3_targets)))
    print("Unique account counterparties: {:,}".format(len(account_senders)))
    return web3_targets, account_senders


def detect_omnibus(account_senders, web3_targets, threshold=50):
    """
    Detect omnibus/shared deposit addresses.

    For each account with >threshold senders, compute isolated ratio:
    a sender is "isolated" if it has no other account targets, or its other
    targets don't share any senders with this account (no cross-verification).

    If isolated ratio > 0.7, it's an omnibus address -> blacklist.

    Returns: set of blacklisted account addresses (auto + manual).
    """
    blacklist = set(MANUAL_BLACKLIST)
    auto_count = 0

    candidates = [(acct, senders) for acct, senders in account_senders.items()
                  if len(senders) > threshold]
    print("  Accounts with >{} senders: {}".format(threshold, len(candidates)))

    for acct, senders in candidates:
        isolated = 0
        for s in senders:
            other_accts = {a for (a, e) in web3_targets[s] if a != acct}
            if not other_accts:
                isolated += 1
                continue
            # Check if any other account shares senders with this account
            has_cross = False
            for oa in other_accts:
                shared = account_senders[oa] & senders
                if len(shared) > 1:
                    has_cross = True
                    break
            if not has_cross:
                isolated += 1

        ratio = isolated / len(senders)
        if ratio > 0.7:
            blacklist.add(acct)
            auto_count += 1

    print("  Auto omnibus detected: {}".format(auto_count))
    print("  Manual blacklist: {}".format(len(MANUAL_BLACKLIST)))
    print("  Total blacklist: {}".format(len(blacklist)))
    return blacklist


def filter_high_fanout_senders(web3_targets, threshold=50):
    """
    Find web3 addresses that send to more than threshold different account addresses.
    These are likely bots/mixers, not real users.

    Returns: set of high-fanout web3 addresses.
    """
    high_fanout = set()
    for web3, targets in web3_targets.items():
        acct_set = {a for (a, e) in targets}
        if len(acct_set) > threshold:
            high_fanout.add(web3)
    print("  High-fanout senders (>{} accounts): {}".format(threshold, len(high_fanout)))
    return high_fanout


def apply_rules_and_merge(web3_targets, blacklist, high_fanout, account_to_exchange):
    """
    Apply rule 5 with clean accounts, then union-find merge.

    Returns:
    - uf: UnionFind instance
    - qualified: {web3: set of (account, exchange)}
    - clean_counterparty_accounts: set of clean accounts appearing as counterparties
    """
    qualified = {}
    clean_counterparty_accounts = set()

    for web3, targets in web3_targets.items():
        # Skip high-fanout senders
        if web3 in high_fanout:
            continue

        # Filter out blacklisted accounts
        clean_targets = {(acct, exch) for (acct, exch) in targets if acct not in blacklist}
        if not clean_targets:
            continue

        for acct, exch in clean_targets:
            clean_counterparty_accounts.add(acct)

        # Rule 5: per exchange, web3 sends to exactly 1 clean account
        exchange_accounts = defaultdict(set)
        for acct, exch in clean_targets:
            exchange_accounts[exch].add(acct)

        q_set = set()
        for exch, accounts in exchange_accounts.items():
            if len(accounts) == 1:
                acct = next(iter(accounts))
                q_set.add((acct, exch))

        if q_set:
            qualified[web3] = q_set

    print("Qualified web3 addresses: {:,}".format(len(qualified)))
    print("Clean counterparty accounts: {:,}".format(len(clean_counterparty_accounts)))

    # Union-find: merge each qualified web3 with its accounts
    uf = UnionFind()
    for web3, q_set in qualified.items():
        for acct, exch in q_set:
            uf.union(web3, acct)

    return uf, qualified, clean_counterparty_accounts


def assign_ids(uf, qualified, clean_counterparty_accounts, account_to_exchange):
    """
    Assign entity_ids and exchange_bitmasks.

    Returns:
    - entity_mapping: {address: entity_id_int}
    - exchange_mapping: {address: exchange_bitmask_int}
    - entity_vocab_size: total entity IDs + 1
    """
    # Exchange numbering (sorted for determinism)
    exchange_names = sorted(set(account_to_exchange.values()))
    exchange_to_bit = {name: (1 << i) for i, name in enumerate(exchange_names)}
    print("\nExchange numbering ({} exchanges):".format(len(exchange_names)))
    for name in exchange_names:
        bit = exchange_to_bit[name]
        print("  {}: bit {} (bitmask={})".format(name, bit.bit_length() - 1, bit))

    # Collect union-find groups
    groups = defaultdict(list)
    for addr in uf.parent:
        root = uf.find(addr)
        groups[root].append(addr)

    # Stats
    multi_web3_groups = 0
    total_web3_in_groups = 0
    max_group_size = 0
    for root, members in groups.items():
        web3_members = [m for m in members if m in qualified]
        if len(web3_members) >= 2:
            multi_web3_groups += 1
            total_web3_in_groups += len(web3_members)
        if len(members) > max_group_size:
            max_group_size = len(members)

    print("\nUnion-find groups: {}".format(len(groups)))
    print("Groups with 2+ web3: {}".format(multi_web3_groups))
    print("Web3 in multi-member groups: {}".format(total_web3_in_groups))
    print("Largest group: {} members ({:.1f}%)".format(
        max_group_size, 100.0 * max_group_size / len(uf.parent) if uf.parent else 0))

    # Top 10 groups
    sizes = sorted([len(m) for m in groups.values()], reverse=True)
    print("Top 10 groups: {}".format(sizes[:10]))

    # Assign entity_ids
    entity_id_counter = 0
    entity_mapping = {}

    # Phase 1: union-find groups
    for root in sorted(groups.keys()):
        entity_id_counter += 1
        eid = entity_id_counter
        for addr in groups[root]:
            entity_mapping[addr] = eid

    # Phase 2: standalone clean accounts (counterparties not in any union-find group)
    standalone_count = 0
    for acct in sorted(clean_counterparty_accounts):
        if acct not in entity_mapping:
            entity_id_counter += 1
            entity_mapping[acct] = entity_id_counter
            standalone_count += 1

    entity_vocab_size = entity_id_counter + 1
    print("\nStandalone clean account entity_ids: {:,}".format(standalone_count))
    print("Total entity_ids assigned: {:,}".format(len(entity_mapping)))
    print("Entity vocab size: {:,}".format(entity_vocab_size))

    # Assign exchange_bitmasks
    # Phase 1: compute group bitmask (OR of all account members' exchanges)
    group_bitmask = {}
    for root, members in groups.items():
        bitmask = 0
        for addr in members:
            exch = account_to_exchange.get(addr)
            if exch and exch in exchange_to_bit:
                bitmask |= exchange_to_bit[exch]
        group_bitmask[root] = bitmask

    exchange_mapping = {}

    # Phase 1: group members get group bitmask
    for root, members in groups.items():
        bitmask = group_bitmask[root]
        for addr in members:
            exchange_mapping[addr] = bitmask

    # Phase 2: standalone accounts get their own exchange bit
    for acct in clean_counterparty_accounts:
        if acct not in exchange_mapping:
            exch = account_to_exchange.get(acct, '')
            if exch in exchange_to_bit:
                exchange_mapping[acct] = exchange_to_bit[exch]
            else:
                exchange_mapping[acct] = 0

    # Multi-exchange stats
    multi_exchange_count = sum(1 for v in exchange_mapping.values() if bin(v).count('1') > 1)
    print("Addresses with multi-exchange bitmask: {:,}".format(multi_exchange_count))

    return entity_mapping, exchange_mapping, entity_vocab_size, exchange_names


def main():
    global DATA_DIR, RESOURCE_DIR
    parser = argparse.ArgumentParser(description="Build exchange-mediated entity mapping for EAGLE")
    parser.add_argument('--erc20', action='store_true', help='use ERC20-enriched OUT files')
    parser.add_argument('--custom_tag', type=str, default='', help='custom tag for file names')
    parser.add_argument('--data_dir', type=str, default=DEFAULT_DATA_DIR, help='directory containing raw transaction CSVs')
    parser.add_argument(
        '--resource_dir',
        type=str,
        default=DEFAULT_RESOURCE_DIR,
        help='directory containing accounts/ and hot_wallet.csv; defaults to EAGLE/data',
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help='directory to save entity_mapping.pkl and exchange_mapping.pkl',
    )
    args = parser.parse_args()
    DATA_DIR = os.path.abspath(args.data_dir)
    RESOURCE_DIR = os.path.abspath(args.resource_dir)
    output_dir = os.path.abspath(args.output_dir)
    ensure_dir(output_dir)

    custom_tag = ('_' + args.custom_tag) if args.custom_tag else ''
    erc20_suffix = '_erc20' if args.erc20 else ''

    out_files = [b + custom_tag + erc20_suffix + '.csv' for b in OUT_FILE_BASES]
    in_files = [b + custom_tag + erc20_suffix + '.csv' for b in IN_FILE_BASES]
    all_files = out_files + in_files

    print("=" * 60)
    print("Building EAGLE entity mapping")
    print("  Data directory: {}".format(DATA_DIR))
    print("  Resource directory: {}".format(RESOURCE_DIR))
    print("  Output directory: {}".format(output_dir))
    if args.erc20:
        print("  Using ERC20-enriched files (OUT + IN)")
    print("=" * 60)

    # Step 1
    print("\n--- Step 1: Loading accounts and hot wallets ---")
    account_to_exchange = load_accounts()
    hot_wallets = load_hot_wallets()

    # Step 2
    print("\n--- Step 2: Scanning training files (OUT + IN) ---")
    web3_targets, account_senders = scan_out_files(account_to_exchange, hot_wallets, out_files=all_files)

    # Step 3: Omnibus detection
    print("\n--- Step 3: Omnibus detection ---")
    blacklist = detect_omnibus(account_senders, web3_targets)

    # Step 4: High-fanout sender filter
    print("\n--- Step 4: High-fanout sender filter ---")
    high_fanout = filter_high_fanout_senders(web3_targets)

    # Steps 5-6: Rule 5 + Union-find merge
    print("\n--- Steps 5-6: Rule 5 + Union-find merge ---")
    uf, qualified, clean_counterparty_accounts = apply_rules_and_merge(
        web3_targets, blacklist, high_fanout, account_to_exchange)

    # Steps 7-8: Assign IDs
    print("\n--- Steps 7-8: Assign entity_ids and exchange_bitmasks ---")
    entity_mapping, exchange_mapping, entity_vocab_size, exchange_names = assign_ids(
        uf, qualified, clean_counterparty_accounts, account_to_exchange)

    # Step 9: Save
    print("\n--- Step 9: Saving ---")
    entity_path = os.path.join(output_dir, 'entity_mapping.pkl')
    exchange_path = os.path.join(output_dir, 'exchange_mapping.pkl')

    with open(entity_path, 'wb') as f:
        pkl.dump(entity_mapping, f)
    print("Saved entity_mapping to {} ({:,} entries)".format(entity_path, len(entity_mapping)))

    with open(exchange_path, 'wb') as f:
        pkl.dump(exchange_mapping, f)
    print("Saved exchange_mapping to {} ({:,} entries)".format(exchange_path, len(exchange_mapping)))

    # Final summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("  Entity vocab size: {:,}".format(entity_vocab_size))
    print("  Num exchanges: {}".format(len(exchange_names)))
    print("  Total mapped addresses: {:,}".format(len(entity_mapping)))
    print("  Qualified web3: {:,}".format(len(qualified)))
    print("  Clean counterparty accounts: {:,}".format(len(clean_counterparty_accounts)))
    print("=" * 60)
    print("\nUse --entity_vocab_size={} --num_exchanges={} in training command.".format(
        entity_vocab_size, len(exchange_names)))


if __name__ == '__main__':
    main()
