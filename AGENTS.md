# Working on SNCM

Start with [docs/STATUS.md](docs/STATUS.md) and check the branch and worktree before editing. The [architecture map](docs/architecture.md) identifies the implementation behind each compatibility import. The [experiment inventory](docs/experiments.md) distinguishes reference runs from current experiments.

Update the handoff in the same change as the implementation. Record what changed, the command and result, missing verification and the next concrete step. Update the inventory for new experiments and the reproduction guide when paths or flags change. Keep historical measurements separate from new results.

For behavioral fixes, reproduce the failure with the regression test before applying the fix. For code moves, compare against the pre-move implementation and keep existing checkpoint keys and script entrypoints usable. The synthetic quantizer fixtures are reference data. Investigate differences before replacing them.
