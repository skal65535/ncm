# Fork provenance

[HazyResearch/NCM](https://github.com/HazyResearch/ncm) is the upstream project. The fork develops sparse next-concept modeling on `sncm`. The two pinned revisions below identify the comparison used for the reorganization. They are historical references, independent of later remote updates.

| Reference | Revision |
| --- | --- |
| Local upstream/main and merge base at review | `af2cf6f63d4b4a1f8b0906a16388d6753f240992` |
| SNCM before reorganization | `662f2ea51964a22e8ef45b14310c34420b3e25a1` |

```sh
git merge-base af2cf6f 662f2ea
git rev-list --left-right --count af2cf6f...662f2ea
git diff --shortstat af2cf6f 662f2ea
git diff --name-status af2cf6f 662f2ea
```

The pinned fork added 144 commits beyond the merge base. The diff covered 70 files with 37,647 added and 82 removed lines, including documentation. The fork changed the quantizer, VQ-VAE, transformer, fast generation and registry, and added experiment scripts, sparse decomposition, tests, demo and paper materials.

The stale-shard and Sudoku cell-score problems were present in the inherited evaluation path. The Fr→En experiment computes translation metrics separately. Recheck the relevant scoring path before attributing a historical result to either problem.

For baseline comparisons, distinguish original NCM at the pinned upstream revision from the legacy checkpoint interfaces in this tree. The latter include subsequent fixes. See [architecture](architecture.md) for the current paths.
