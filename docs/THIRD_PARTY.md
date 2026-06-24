# Third-party Backbones

EAGLE is released as a plug-in module for existing Ethereum account
representation backbones.

Reference backbones used by the paper:

| Backbone | Upstream repository | Reference commit |
| --- | --- | --- |
| BERT4ETH | `https://github.com/git-disl/BERT4ETH.git` | `9513ea4` |
| ZipZap | `https://github.com/git-disl/ZipZap.git` | `9943615` |
| IGT4ETH | `https://github.com/Camus-Code/IGT4ETH.git` | `f671061` |

Use `scripts/clone_backbones.sh` to clone these repositories into
`third_party/`.

The adapter code under `adapters/` provides the EAGLE integration points for
these backbones. Follow each upstream project's license, citation, and
redistribution requirements.
