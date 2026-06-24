# Data

Place prepared data under `data/` or set `DATA_DIR` when running scripts. EAGLE
expects the same transaction CSV layout used by the BERT4ETH-style preprocessing
code:

- `normal_eoa_transaction_out_slice_1000K.csv`
- `normal_eoa_transaction_in_slice_1000K.csv`
- `phisher_transaction_out.csv`
- `phisher_transaction_in.csv`
- `dean_trans_out_new.csv`
- `dean_trans_in_new.csv`
- `tornado_trans_out_removed.csv`
- `tornado_trans_in_removed.csv`

For ERC20-enriched inputs, use the same base names with `_erc20.csv` and run
`scripts/run_eagle_graph.sh` with `ERC20=1`.

The entity clustering stage also expects:

- `data/accounts/*.csv`: exchange account address lists, one exchange per file.
- `data/hot_wallet.csv`: exchange hot-wallet addresses.

The graph builder reads `from_address` from zero-based CSV column 5,
`to_address` from zero-based column 6, transaction value from zero-based column
7, and timestamp from zero-based column 11. Keep the original raw schema or
adapt the loader in `eagle/build_transaction_graph.py`.
