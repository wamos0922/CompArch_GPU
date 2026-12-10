# Running your code on Google Colab (no GPU needed)

For anyone without an NVIDIA GPU (MacBooks, laptops with Intel/AMD graphics, …). Google Colab gives you a free **NVIDIA Tesla T4** in the browser. It's also the **common environment** the whole team compares on, so everyone should use it at least once even if they have their own GPU.

You need: a Google account, a GitHub account with access to the team repo, and a browser.

---

## Overview

```
 write/edit your version file  ──►  push it to your branch (e.g. p2/warptile)  ──►  test it in Colab  ──►  add a row to results/RESULTS.md
   (your computer, the GitHub website, or Colab)                               (T4 GPU, free)
```

Your code always lives in **your version file (e.g. `versions/v3_warptile.cu`) on your branch (e.g. `p2/warptile`)**. The team code is `src/main.cu`. Colab is only where it runs. Colab deletes everything when the session ends, so the repo is your real storage.

---

## Part 1: One-time setup (10 minutes)

### 1.1 Make your branch and your version file

Follow steps 1–3 of [`docs/HOW_TO_START.md`](../docs/HOW_TO_START.md): `git pull`, make your branch (e.g. `p2/warptile`), copy `versions/v1_base.cu` to your version file (e.g. `versions/v3_warptile.cu`), then push your branch:
```bash
git add versions/v3_warptile.cu
git commit -m "[P2] start v3 from v1_base"
git push -u origin p2/warptile
```

**Only the GitHub website (no git installed)?** On GitHub: branch button → type your branch name → **Create branch from main**. Open `versions/v1_base.cu`, click **copy raw file**, then **Add file → Create new file** named `versions/<your file>.cu`, paste, and **Commit directly to your branch**.

### 1.2 Create a GitHub token (only if the repo is private)

Colab needs it to download the team repo.

1. GitHub → your profile picture → **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
2. Name: `colab`. Expiration: 30 days. **Repository access: Only select repositories → `CompArch_GPU`**.
3. **Permissions → Repository permissions → Contents: Read-only**.
4. **Generate token** and copy it somewhere safe (password manager or notes app). You can't see it again.

Never paste the token into a notebook cell's text, a file or the team chat. Only into the hidden password box Colab shows you.

### 1.3 Open the notebook in Colab

1. Go to **https://colab.research.google.com**.
2. In the window that opens (or **File → Open notebook**), choose the **GitHub** tab.
3. Tick **Include private repos** (if private) and allow Colab to access GitHub when asked.
4. Type `wamos0922/CompArch_GPU`, pick branch `main`, click **`colab/GPU_kernel_test.ipynb`**.
5. **File → Save a copy in Drive** so your changes to the notebook (your name, your branch) are kept. Use that copy from now on (it's in Google Drive → "Colab Notebooks").

---

## Part 2: Every time you test

### 2.1 Get a GPU

1. **Runtime → Change runtime type → Hardware accelerator: T4 GPU → Save**.
2. Click **Connect** (top right).

### 2.2 Run the setup cells

Click a cell and press **Shift + Enter** (or the ▶ button) to run it.

| Cell | What you should see |
|---|---|
| **1. Check the GPU** | `OK: Tesla T4 ...`. If it says *NO GPU*, redo 2.1. If it's not a T4, write the GPU name next to your results |
| **2. Course files** | a list with `judge.cuh` and `main.cu` |
| **3. Helpers** | `Helpers loaded. GPU: Tesla T4` |

### 2.3 Load your code (step 4 in the notebook, **Option C**)

1. In the Option C cell, set `BRANCH = "p2/warptile"` (your branch; `"main"` for the team code) and `PRIVATE = False` if the repo is public.
2. Run it and paste your token into the box (input is hidden). It should print `Cloned ..., branch p2/warptile`.
3. In the next cell set `MY_FILE = "versions/v3_warptile.cu"` (or `"src/main.cu"`) and run it: `Using versions/v3_warptile.cu`.

Options A (upload a file) and B (start from the naive code) also work if you'd rather not use the token.

### 2.4 Build, check and time it (step 5)

Set `MY_NAME` (a label such as `v3_warptile`) and run the cell. It takes a few minutes, because every run also re-times the slow baseline. You'll get something like:

```
  run 1: yours 48.21 ms, baseline 120.6 ms, PASS
  ...
haikal: 48.2 ms (median of 5), baseline 120.5 ms, speedup 2.50x, PASS  [Tesla T4]
Copy this line to the team chat:
  haikal | Tesla T4 | 48.2 ms | 2.5x | PASS | runs 5
```

### 2.5 Write it down

Add a row to [`results/RESULTS.md`](../results/RESULTS.md) with GPU "Colab T4", and push it (see Part 3).
Also add the baseline time to the table in `environments/colab-t4.md` the first time.

---

## Part 3: Editing your code

Pick whichever is easiest. After editing, **push to your branch**, then in Colab re-run the Option C cell, the `MY_FILE` cell and step 5.

| Where you edit | How | Then |
|---|---|---|
| **Your computer** (VS Code etc.) | edit your `versions/<your file>.cu` | `git add`, `git commit`, `git push` |
| **GitHub website** | open your file on your branch, click ✏️ (or press `.` to open the github.dev editor) | **Commit changes** to your branch |
| **Inside Colab** (fast for quick experiments) | Files panel (📁 left) → `/content/work/main.cu` → double-click to edit, then re-run step 5 (skip Option C, it would overwrite your edit) | right-click the file → **Download**, then put it in the repo with one of the two ways above. **Do this often: Colab deletes files when it disconnects** |

---

## Part 4: Comparing everyone (step 6)

After the Option C cell, run step 6. It collects `src/main.cu` (from `main`) and **every** `versions/*.cu` from `main` and from all pushed branches, builds and times each on this same T4, and shows a table sorted by time. You can download it as a CSV for the slides.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Cannot connect to GPU backend" / no GPU | Free Colab has daily limits. Wait and try later, or use **Runtime → Disconnect and delete runtime** when you're done to save quota |
| Option C: `Authentication failed` / `not found` | Token wrong or expired, `PRIVATE` setting wrong, or the token doesn't include `CompArch_GPU` |
| Option C: `pathspec 'p2/...' did not match` | Your branch isn't on GitHub yet: push it (Part 1.1), check the spelling |
| `BUILD FAILED` | The compiler error is printed: read the line number in `main.cu` it points to |
| `FAIL` | Your result is wrong. Common causes: `out` not set to zero inside `run()`, a missing `__syncthreads()`, an index mistake. Try the "memory errors" cell in step 7. Put back the naive code of one stage at a time to find the broken stage |
| Times jump around between sessions | Normal on shared cloud machines. Compare **speedup** (it's measured against the baseline in the same run) and use the median |
| The session disconnected | Everything in `/content` is gone. Reconnect and run cells 1-3 and Option C again |
| Can I use `ncu` (Nsight Compute)? | Usually not on Colab (no access to GPU counters). Ask a teammate with a GPU to profile your code |

## Rules reminder

Only your own version file is edited · no libraries (cuBLAS, CUB, …) · FP32 only (no TF32/FP16/tensor cores) · don't call `naive_*` or `baseline_run()` · never push to `main` · cite sources and AI tools in `docs/REFERENCES.md`.
