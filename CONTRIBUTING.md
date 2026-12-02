# Contributing

## Layout

Each top-level directory is one skill, and its name is the skill's name:

```
<skill-name>/
├── SKILL.md          # required: frontmatter + the workflow
├── references/       # optional: depth loaded on demand, one topic per file
└── scripts/          # optional: helpers the skill runs
```

- Keep `SKILL.md` focused on the workflow and point to `references/` for depth.
- Write file paths relative to the skill folder, e.g. `references/fsdp.md`,
  from `SKILL.md` and from reference files alike.
- Scripts are standalone. PyTorch scripts run with `python3` in the user's own
  environment, against the torch they train with. A script that needs other
  packages declares them inline ([PEP 723](https://peps.python.org/pep-0723/))
  and runs with `uv run`, as `vibecheck` does.
- A new skill is also added to the `skills` list in
  [`.claude-plugin/plugin.json`](.claude-plugin/plugin.json) and to the table in the
  [README](README.md).

## Frontmatter

```yaml
---
name: pytorch-example
description: >-
  What the skill does, then when to use it: the symptoms, error messages,
  APIs and tool names a user would mention.
metadata:
  version: 1.0.0
---
```

- `name` matches the directory name.
- `description` decides when an agent loads the skill, so list the concrete
  triggers. Agents never see the body until the skill has been chosen.
- `metadata.version` is the skill's own version (see below).

## Versioning

Each skill has its own [semver](https://semver.org/) version in `metadata.version`.
Bump it in the same PR as any change to a file in that skill's folder:

| change | bump | example |
|---|---|---|
| fix: a wrong fact, a broken path or script, a typo that changes meaning | patch | 1.1.0 → 1.1.1 |
| new or changed guidance, a new script or reference, a rewrite | minor | 1.1.1 → 1.2.0 |
| incompatible change for users or for agents working from a skill's output: a removed or renamed script, a changed output format | major | 1.2.0 → 2.0.0 |

Changes outside skill folders (README, CI, this file) don't bump any version.

`.claude-plugin/plugin.json` deliberately has no `version`. Without one, installed
plugins update with every commit to `main`. Setting one would keep users on that
version until it changed again.
