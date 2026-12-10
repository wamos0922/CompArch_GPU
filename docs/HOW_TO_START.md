# How to start your part (step by step)

Follow these steps in order. Commands are for **PowerShell / Git Bash on Windows** and **Terminal on Mac/Linux** (the same unless shown).
No NVIDIA GPU? You still do the git steps on your computer and run the code on Colab ([`colab/COLAB_GUIDE.md`](../colab/COLAB_GUIDE.md)).

## Your branch and file

| Role | Who | Branch name | Your version file |
|---|---|---|---|
| P1 | Wam | `p1/combine` | `versions/v5_combined.cu` |
| P2 | Haikal | `p2/warptile` | `versions/v3_warptile.cu` |
| P3 | Aino | `p3/doublebuf` | `versions/v4_doublebuf.cu` |
| P4 | So Deung Yon | `p4/tuning` | `versions/v2_bk16.cu` (+ more tuning files) |
| P5 | Luna | `p5/profiling` | no `.cu` file: profiler results in `results/logs/`, charts |

## Step 1: Get the latest code

First time only (clone):
```bash
git clone https://github.com/wamos0922/CompArch_GPU.git
cd CompArch_GPU
```

Every time you start working:
```bash
git checkout main
git pull
```

## Step 2: Make your own branch

```bash
git checkout -b p2/warptile          # use YOUR branch name from the table
```

Check you are on it (must NOT say `main`):
```bash
git branch --show-current
```

## Step 3: Make your version file

Copy the base and edit only your copy:

| Windows (PowerShell / cmd) | Mac / Linux / Git Bash |
|---|---|
| `copy versions\v1_base.cu versions\v3_warptile.cu` | `cp versions/v1_base.cu versions/v3_warptile.cu` |

Your role's details, where to change the code, and the links to read are in [`ROLES.md`](ROLES.md).

## Step 4: Do your work, then build, check and time it

| Windows (any terminal, finds Visual Studio by itself) | Linux / WSL / Colab |
|---|---|
| `scripts\run.bat versions\v3_warptile.cu` | `./scripts/run.sh versions/v3_warptile.cu` |

- It must print **PASS** on every run. If it says FAIL or BUILD FAILED, fix it first.
- The full output is saved in `results/logs/` automatically.
- Keep slower or failed attempts too: save them as their own file (e.g. `versions/v3b_warptile_try2.cu`). The presentation needs "failed attempts and why".

## Step 5: Record it

1. Add a row to [`results/RESULTS.md`](../results/RESULTS.md): version, file, your name, GPU, baseline, time, speedup, PASS, what you changed, log file.
2. Add every source or AI tool you used to [`REFERENCES.md`](REFERENCES.md).

## Step 6: Add, commit and push your branch

```bash
git add versions/v3_warptile.cu results/RESULTS.md results/logs docs/REFERENCES.md
git status                                  # check: only your files are listed
git commit -m "[P2] warp tiling: v3 (8.34 -> 7.10 ms, PASS)"
git push -u origin p2/warptile
```

- Commit message format: `[P#] what: version (before -> after ms, PASS)`.
- Do **not** add `build/`, `.exe` files or other people's files.
- Never push to `main`. Never edit `course/judge.cuh` or `src/main.cu` (only P1 updates `src/main.cu`).

## Step 7: Open a pull request

1. Go to https://github.com/wamos0922/CompArch_GPU. Click **Compare & pull request** (or **Pull requests → New pull request**).
2. Check it says **base: `main` ← compare: `p2/warptile`** (your branch).
3. **Title** format:
   ```
   [P2] Warp tiling: v3 (8.34 -> 7.10 ms, 10.6x, PASS)
   ```
4. **Description:** GitHub fills in the template below automatically; fill in every line.
5. Click **Create pull request**. P1 (Wam) reviews, times it officially and merges it.

### Pull request description template

```markdown
## What I changed
- File: versions/v3_warptile.cu (based on v1_base.cu)
- Technique: warp tiling (each warp computes a 32x64 sub-tile)
- Why it should be faster: (one or two sentences)

## Result
| GPU | Baseline (ms) | Before (ms) | After (ms) | Speedup | PASS |
|---|---|---|---|---|---|
| RTX 3050 Laptop / Colab T4 | | | | | 5/5 |

Log: results/logs/<your log file>

## What didn't work (if anything)
-

## Checklist
- [ ] Prints PASS on every run
- [ ] FP32 only, no libraries, no tensor cores
- [ ] Only my files changed (no judge.cuh, no src/main.cu)
- [ ] Row added to results/RESULTS.md
- [ ] Sources / AI tools added to docs/REFERENCES.md
```

## Updating your branch later

Made more changes? Just repeat steps 4–6 (`git add`, `git commit`, `git push`). The pull request updates automatically.

If `main` changed and you need the latest version (e.g. after v5 is merged):
```bash
git checkout main
git pull
git checkout p2/warptile
git merge main
```
