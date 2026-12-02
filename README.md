# optimization-skills

Each top-level directory is one self-contained skill in the format agents load from `~/.claude/skills/`.

| skill | reach for it when |
|---|---|
| [vibecheck](vibecheck/SKILL.md) | measurable, prioritized cleanup of a Python ML research repo before open-sourcing it: leaked secrets and internal references in git history, a missing LICENSE or README, dependencies, dead code, complexity and duplication |
| [pytorch-compile](pytorch-compile/SKILL.md) | compile is slow, recompiles repeat, compiled is slower than eager, a mode or CUDA-graph error to settle |
| [pytorch-dataloader](pytorch-dataloader/SKILL.md) | the GPU waits on `next()`: utilization low or bursty, worker and storage tuning, a late DDP rank |
| [pytorch-ddp](pytorch-ddp/SKILL.md) | multi-GPU or multi-node scaling falls short: choosing DDP / FSDP / HSDP knobs, `no_sync` or comm hooks, NCCL bandwidth, a slow rank, outgrowing DDP |
| [pytorch-profiler](pytorch-profiler/SKILL.md) | you need the step's composition: idle gaps, host syncs, hotspots, exposed all-reduce |
| [pytorch-tweaks](pytorch-tweaks/SKILL.md) | one-line wins: TF32, bf16 autocast, `cudnn.benchmark`, allocator fragmentation, `inference_mode`, `zero_grad(set_to_none=True)`, deterministic mode without the memory fill |

To install a skill, copy its folder into your skills directory (for Claude Code, `~/.claude/skills/`).

To add or change a skill, see [CONTRIBUTING.md](CONTRIBUTING.md).

Licensed under the MIT License: see [LICENSE](LICENSE).
