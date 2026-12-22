# Branch cleanup

Checked on 2026-12-22 against `main` at `1e2bd03`.

## Safe to delete

Every commit on these branches is already in `main`.

| Branch | Tip when checked |
|---|---|
| `claude/exciting-cray-pbgula` | `f41d9ec` |
| `claude/gallant-brown-r3ydex` | `3856adb` |
| `docs/optimization-effectiveness-review` | `003e3e3` |
| `platform/linux-cpu-coverage` | `eda5be2` |

`claude/brave-dirac-lit2wn` was also fully merged at `1e2bd03`. This note was then committed
on it, so delete it once this note is in `main`.

## Not merged

`claude/laughing-ride-7ahg44` (tip `97b7778`) shares no history with `main`.
Its files all exist in `main`, and its unique lines appear to be older versions
of code since rewritten. Deleting it loses the early December 2026 commit
history, so keep it if you want that history.

## Check again before deleting

A branch may have gained commits since this check. List what is merged now:

```sh
git fetch --prune origin
git branch -r --merged origin/main
```

Then delete the ones listed there:

```sh
git push origin --delete <branch> [<branch> ...]
```

Remove this file when the cleanup is done.
