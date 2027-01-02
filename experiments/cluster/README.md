# Running simulations on Great Lakes

How to run this repository's simulations on the University of Michigan Great Lakes cluster
(ARC, Slurm), written while setting it up with the author on 2026-11-15 (Claude). The
September runs (Codex) used the older scripts in this folder; their results are in
`../../../outputs/` (outside this repo), with a `provenance*.txt` per task.

## Access

- **VPN.** Off campus, connect the UMich VPN first ("UMVPN – Only U-M Traffic" in macOS
  System Settings, or Cisco Secure Client). Without it ssh times out.
- **Agents check the connection first.** Before opening the login tab, run
  `nc -z -G 5 greatlakes.arc-ts.umich.edu 22`. If it fails, ask the author to connect the
  VPN and wait. Do not start or stop the VPN yourself: it sends a Duo push to the author's
  phone (2026-12-07: a login tab opened with the VPN off closed without a message, and a
  session then started the VPN on its own).
- **Login.** `ssh greatlakes` (the author's shell alias `ssh1`). Password plus Okta: every
  interactive session needs both (ARC policies page). File-transfer sessions need only the
  password.
- **SSH multiplexing does not work any more (2026-11-15).** The author's `~/.ssh/config` has
  `ControlMaster auto` for `greatlakes`, which is how agents ran commands in September. Now
  every extra session on a shared connection is closed right after the login banner (exit
  254), sftp included, so agents cannot run `ssh greatlakes '<command>'` on their own.
- **How an agent works instead.** The author logs in once inside a `screen` session in the
  Claude app's Terminal panel:

  ```bash
  screen -S gl ssh -o ControlMaster=no -o ControlPath=none -o ServerAliveInterval=60 greatlakes
  ```

  The agent pastes commands into that session (`screen -S gl -X readbuf <file>` then
  `screen -S gl -X paste .`) and reads the output with `screen -S gl -X hardcopy -h <file>`,
  between marker lines it prints before and after each command. The agent never sees the
  password, and the author sees every command in the tab. The helper is `gl_screen.sh`
  (`gl_screen.sh '<command>' [timeout_seconds]`); run it outside the command sandbox. Long
  waits (`while squeue ... | grep -q .; do sleep 30; done`) keep the tab busy, so tell the
  author not to type there meanwhile. Raise the scrollback first
  (`screen -S gl -X scrollback 20000`) before printing long output.
- **Copying results back through the logged-in session** (no second login; used 2026-11-16
  for the 67 MB archive of the 2026-11-15 runs). On the cluster, pack the run directories
  (`tar czf ~/xfer_runs.tgz -C experiments/runs <dirs>`; leave out shard copies that the
  merged files repeat), note `sha256sum`, then split the encoded archive and list the parts'
  md5:

  ```bash
  mkdir ~/xfer && cd ~/xfer && base64 -w 76 ~/xfer_runs.tgz | split -l 40000 -d -a 3 - part_ && md5sum part_*
  ```

  Save that md5 list locally (one `md5  part_NNN` per line), raise the scrollback
  (`screen -S gl -X scrollback 100000`; a 40,000-line part wraps to about 80,000 rows in
  the 48-column tab), and run, outside the sandbox,
  `experiments/cluster/gl_fetch_parts.sh <md5 list> '~/xfer' <local dir>`. Each part takes
  about 8 seconds (about 280 KB/s) and is checked against its md5; a rerun skips parts
  already copied. Then `cat part_0* | base64 -D > xfer_runs.tgz`, compare `shasum -a 256`
  with the cluster's, list it with `tar tzf`, and unpack into `experiments/runs/` with
  `tar xkzf` (`-k` never overwrites).
- **Copying results back with a second login.** The author can also copy with the transfer
  host, which needs the password and Duo but no Okta push:

  ```bash
  scp -r <uniqname>@greatlakes-xfer.arc-ts.umich.edu:src/perfRDD/experiments/runs/<run> experiments/runs/
  ```

  Globus (endpoint `umich#greatlakes`) is the alternative for very large transfers.
- **Sending a file up through the logged-in session** (no second login; used 2026-11-15 for
  the 10.9 MB taxi parquet, 5 seconds): encode locally with `base64 -b 76 -i <file> -o
  <file>.b64` and append Ctrl-D (`printf '\004' >> <file>.b64`); paste
  `stty -echo; base64 -d > <dest>.part; stty echo; echo XFER_RECV_END` into the session,
  then paste the encoded file; wait for `XFER_RECV_END`, compare `sha256sum` with
  `shasum -a 256` locally, and rename `.part`.
- **Always give `screen -X readbuf` and `hardcopy` absolute paths.** Relative paths are
  resolved from the directory screen started in. A failed `readbuf` leaves the old buffer,
  and `paste .` then re-sends the previous command (on 2026-11-15 this resubmitted a rerun
  and a merge job, which had to be cancelled).
- **Wait before reading a `hardcopy` file.** `screen -X hardcopy` returns before screen has
  written the file, so a script that reads it at once can see a half-written copy (on
  2026-11-16 this made half the parts wait out a 5-minute timeout). Pause a second first.

## Accounts, storage and rules

- Slurm accounts (2026-11-15): `stats_dept1`, `stats_dept2` (no per-user caps; the author's
  choice for this project), `lsa1` (24 CPUs, 120 GB), `lsa2` (2 CPUs), `lsa3` (36 CPUs,
  180 GB, for `largemem`). Jobs are billed to the account.
- Billing is by the share of a node a job takes: the larger of its CPU share and its memory
  share. A standard node has 36 cores and 180 GB, so asking for up to 5 GB per CPU costs no
  more than the CPUs. `my_account_billing -v stats_dept1` shows spending (needs a tty);
  in `sacct`, billing-minutes / 1e7 is dollars.
- Login nodes: 2 cores and 4 GB per user; for git, editing, `sbatch`, `squeue` and
  imports only. Anything heavier goes through Slurm, including small tests (`debug`
  partition: one job, 8 CPUs, 40 GB, 4 hours at most).
- Storage: `/home` is 80 GB and not backed up; `/scratch/stats_dept_root` deletes files
  untouched for 60 days. Copy results back to the Mac.

## Code and Python

- Code: a clone of `https://github.com/daniel-j-zou/perfRDD` at `~/src/perfRDD` (public, so
  `git fetch` needs no login). Update with
  `GIT_TERMINAL_PROMPT=0 git fetch -q origin && git merge --ff-only origin/main`.
- Python: `~/envs/perfrdd`, a venv on the cluster's conda Python 3.8.20 with numpy 1.24.4,
  scipy 1.10.1 and matplotlib 3.7.5, the versions of the local `srsd` environment. The
  cluster's own `~/.conda/envs/srsd` was a different environment (it had PyTorch and no
  matplotlib) and was deleted on 2026-12-06.
- The venv's `bin/python` is a link to a conda Python. It pointed into `~/.conda/envs/srsd`,
  so deleting that environment broke the venv without a message: on 2027-01-01 every job
  failed within seconds (`execve(): ~/envs/perfrdd/bin/python: No such file or directory`).
  Repaired the same day with the author's yes: `conda create -n perfrdd-py38 python=3.8.20`
  (387 MB), the link and the `home` line of `~/envs/perfrdd/pyvenv.cfg` pointed at it; the
  packages in the venv were untouched. Do not delete `~/.conda/envs/perfrdd-py38`. Before
  the first job of a session, check `~/envs/perfrdd/bin/python --version` on the login node.

## Job pattern

- One array task per shard of replications (`--rep-start a --reps b` in
  `ds_four_role_coverage.py`); seeds depend only on (seed, n, rep), so merged shards equal one
  run. Each task writes to its own directory, with a `provenance.txt`.
- Size tasks from a short test job: measure seconds per fit and peak memory (`sacct
  --format=Elapsed,MaxRSS,TotalCPU`), then ask for about 1.5 times the measured time and
  memory. Short tasks (under an hour) start sooner because the scheduler can backfill them.
- One BLAS thread per worker, `--workers` equal to `--cpus-per-task`, `srun --cpu-bind=cores`.
- A merge job with `--dependency=afterok:<array id>` joins the shards and writes the summary.

## Section 5 Table 2 (bootstrap coverage, nonlinear design)

`ds_section5_coverage_array.sbatch` and `ds_section5_coverage_merge.sbatch`; see the header of
the array script for the submit commands and the run log below for what was submitted.

## Model cascade, learning to defer (pilot 2026-12-16, pools 2026-12-17 to 22)

`online_settings.tex` §4.2: a small model answers, or the query goes to a large model. Scripts
`experiments/scripts/cascade_{units,generate,grade,screen}.py`, tests
`experiments/tests/test_cascade.py`. The design is in the header of `cascade_units.py`.

Downloaded 2026-12-16 with the author's yes (byte sizes checked against Hugging Face; none is gated):

| What | Revision | Size | Licence | Where |
|---|---|---|---|---|
| `Qwen/Qwen3-32B-AWQ` (Qwen's own 4-bit version) | 0499c3a | 19.3 GB | Apache 2.0 | scratch |
| `Qwen/Qwen3-4B` | 1cfa9a7 | 8.1 GB | Apache 2.0 | scratch |
| `Qwen/Qwen3-1.7B` | 70d244c | 4.1 GB | Apache 2.0 | scratch |
| `openai/gsm8k`, `main` train and test | 740312a | 2.7 MB | MIT | Mac |
| `TIGER-Lab/MMLU-Pro` test and validation | b189ec7 | 4.2 MB | MIT | Mac |

Steps:

1. Mac: `bash experiments/scripts/cascade_data.sh`, then `cascade_units.py` (usage in its header;
   the pool used `--stage pool --no-context`, GSM8K only). Send `units_<stage>.jsonl` and
   `inputs_<stage>.json` up through the tab to `~/src/perfRDD/experiments/runs/cascade_<stage>/`.
2. Cluster: `cascade_setup.sbatch`, then the 64-unit test, then one job per model
   (`cascade_generate.sbatch`; the submit lines are in its header). When spgpu is full, split a model
   with `SHARDS=8 sbatch --array=0-7`: short jobs start sooner, at 2 to 4 minutes of loading per piece.
3. Mac: copy `answers_*` and `provenance_*` back, then `cascade_grade.py` and `cascade_screen.py`
   for each small model against the same large-model answers.

Cost, measured: 3.1 GPU-hours and $0.34 for the pilot, tests included. Generation for 4,000 units took
10 minutes (1.7B), 24 (4B) and 119 (32B-AWQ). Results: research log, 2026-12-16.
Pool (20,000 GSM8K units, 5,000 problems x 4 draws, no unrelated text): 3.3 GPU-hours, about $0.36, in
32 pieces of 1,000 (32B), 2,500 (4B) and 5,000 (1.7B) units. Generation took 10 minutes (1.7B), 26
(4B) and 118 (32B-AWQ), loading 1-1.5 minutes per piece. With about 8,000 jobs waiting on spgpu the
pieces started between 2 and 32 hours after submission. Results: research log, 2026-12-18.
MMLU-Pro pool (`--sets mmlu_pro`, same size, `MAX_TOKENS=2048`, `OUT=.../cascade_pool_mmlu`): 9.4 GPU-hours,
about $1.02; answers average 385 (32B), 303 (4B) and 214 (1.7B) tokens. Results: research log, 2026-12-22.

## Spending

Author, 2026-11-19: "I dont want to stand out", "lets be a bit more careful". Before a run
expected to use more than about 500 CPU-hours (about $7.50 at the standard rate), give
the author the cost and wait for a yes; prefer 499 draws and fewer sample sizes. Run
simulations here rather than on the Mac (author, 2026-11-19: anything that could
reasonably run on the Mac is cheap enough on the cluster); check
the month so far with `my_usage y=<year> m=<month> zoudj` (dollars) and, for the
department, `sreport -n -P -T billing cluster AccountUtilizationByUser
Accounts=stats_dept1,stats_dept2 Start=<date> End=<date> format=Account,Login,Used`
(billing units: 10^7 units = $1; slow, several minutes). `my_account_usage` over several
months is slower still.

## Run log

| Date | Job | What | Result |
|---|---|---|---|
| 2026-11-15 | 66189298 | test, debug partition | failed: cluster `srsd` env has no matplotlib; `~/envs/perfrdd` made |
| 2026-11-15 | 66189320 | test, debug, 2 CPUs, 2 reps x 10 fits per n | 17 s; 0.095 / 0.245 / 0.82 s per fit; MaxRSS 190 MB; billing 5009 (2 CPUs) |
| 2026-11-15 | 66189342 | Table 2 array, 60 tasks x 4 CPUs, commit 499e8bb, out `experiments/runs/ds_four_role_coverage_nl_999` | submitted |
| 2026-11-15 | 66189353 | merge, afterok:66189342 | cancelled: tasks 44 and 57 (n = 64k) on slow nodes (gl3311, gl3369) would time out |
| 2026-11-15 | 66189654 | non-Gaussian t5/mixture, nonlinear effect, 8 CPUs | 5 min 42 s; out `experiments/runs/four_role_nongaussian_nl` |
| 2026-11-15 | 66191050 | rerun of array tasks 44, 57 (afterany:66189342), resumes from their saved rows | not needed: both tasks had finished (about 1014 s per rep); the rerun found every rep done |
| 2026-11-15 | 66191051 | merge, afterok:66191050 | done 22:13; 500 / 500 / 200 data sets, 999 draws; summary in `displayed_summary.json` |
| 2026-11-15 | 66191101, 66191102 | rerun and merge resubmitted by a failed relative-path `readbuf` | rerun found every rep done; merge cancelled; merged files checked equal to the shards |
| 2026-11-15 | 66191143 | taxi bootstrap test, debug, 2 CPUs, all-hours sample, out `experiments/runs/taxi_boot_test` | setup 2.7 min, 61 s per draw per CPU, peak 5.5 GB |
| 2026-11-15 | 66191339 | taxi robustness bootstrap array, 40 tasks x 8 CPUs, 3 GB/CPU, commit 6f46d92, out `experiments/runs/taxi_robust_boot` | every task 20 min or less; about 90 CPU-hours |
| 2026-11-15 | 66191340 | taxi merge, afterok:66191339 | 999 of 999 draws in all 9 rows; intervals in the 2026-11-15 research-log entry |
| 2026-11-16 | none | copy back through the tab (`gl_fetch_parts.sh`) | 67,010,654-byte archive, sha256 matched; unpacked into local `experiments/runs/` (git-ignored) |
| 2026-11-16 | 66197214 | Table 2 at 64k, replications 200-499: 75 tasks x 4 CPUs, one round each, commit 8a5b464, out `experiments/runs/ds_four_role_coverage_nl_999_n64k500` | 772-1140 s (median 827); about 70 CPU-hours; 40 tasks started within two minutes |
| 2026-11-16 | 66197215 | merge, afterok:66197214, `R64=500` | 500 / 500 / 500 data sets; copied back (21 MB archive, sha256 matched) |
| 2026-11-17 | none | login screen session ended overnight ("[screen is terminating]"); one login node refused port 22 on the first retry | author logged in again; cluster copies `~/xfer_64k.tgz` and `~/xfer/` deleted (author's approval, 2026-11-16) |
| 2026-11-17 | 66267571 | non-Gaussian coverage test, debug, 4 CPUs, 4 data sets x 19 draws, t5 at 4k/16k/64k and mixture at 256k, commit f88b5d1, out `experiments/runs/ds_ng_cov_test` (gl3053) | 75 s; 0.061 / 0.175 / 0.62 / 2.52 s per fit; MaxRSS 317 MB; about 590 CPU-hours for the full run |
| 2026-11-17 | 66267585 | non-Gaussian coverage, `SET=long` (mixture 256k), 125 tasks x 4 CPUs, `--time=01:50:00`, commit f88b5d1, out `experiments/runs/ds_nongaussian_coverage_999` | submitted; 60 tasks running within a minute |
| 2026-11-17 | 66267586 | non-Gaussian coverage, `SET=short` (t5 and mixture at 4k/16k/64k), 330 tasks x 4 CPUs, 50 min limit | submitted |
| 2026-11-17 | 66267587 | merge, afterok:66267585:66267586 | submitted |
| 2026-11-17 | 66267585 | (result) | all 125 completed; 2328-3011 s (median 2574) for one round of 4 data sets at 256k |
| 2026-11-17 | 66267586 | (result) | all 330 completed; 182-1131 s (median 668) |
| 2026-11-17 | 66267587 | merge, afterok:66267585:66267586 | done; 500 distinct data sets in all 7 cells, 999 draws, no failed draws; about 600 CPU-hours in all |
| 2026-11-17 | none | copy back through the tab (`gl_fetch_parts.sh`, 41 parts) | 91,240,593-byte archive (merged rows, summaries, logs, shard provenance; shard rows left on the cluster), sha256 matched; unpacked into local `experiments/runs/ds_nongaussian_coverage_999/`, archive kept in its `transfer/`; summaries recomputed locally from the rows agree to 1e-6 |
| 2026-11-17 | 66272450 | R^2/treated-share coverage test, debug, 8 CPUs, commit 3a63926, out `experiments/runs/ds_r2bal_test` | r2_50_bal equals Table 2's rows exactly (difference 0); 0.37-0.6 s per fit at 64k, 1.4-2.1 s at 256k; MaxRSS 580 MB |
| 2026-11-17 | 66272512 | R^2/treated-share coverage, `SET=long` (10 designs at 256k), 630 tasks x 8 CPUs, `--time=02:00:00`, commit 3a63926, out `experiments/runs/ds_r2_balance_coverage_999` | submitted 03:20 |
| 2026-11-17 | 66272513 | the same, `SET=short` (10 designs at 4k/16k/64k), 850 tasks x 4 CPUs, 75 min limit | submitted |
| 2026-11-17 | 66272514 | merge, afterok:66272512:66272513 | submitted |
| 2026-11-17 | 66272616, 66272617 | taxi bootstrap resampling days / day-hours (`taxi_cluster_boot.py`), 8 CPUs x 3 GB, 999 draws each, out `experiments/runs/taxi_cluster_boot` | submitted |
| 2026-11-17 | 66272733 | taxi_like test, debug, 8 CPUs, n = 633,616 | 8.0-8.2 s per fit; MaxRSS 1.4 GB |
| 2026-11-17 | 66272837, 66272838 | taxi_like coverage (R^2 0.925, 11% treated, eps 0.05): `SET=taxi_big` (633,616; 63 tasks x 8 CPUs, 2 GB/CPU, 6 h) and `SET=taxi_small` (64k, 256k; 126 tasks x 8 CPUs, 2 h); commit d34400a from the worktree `~/src/perfRDD_b` (so the queued tasks above keep commit 3a63926's code), out `~/src/perfRDD/experiments/runs/ds_r2bal_taxi_like_999` | submitted |
| 2026-11-17 | 66272839 | merge, afterok:66272837:66272838, `DESIGNS=taxi_like NS="64000 256000 633616"` | submitted |
| 2026-11-17 | 66272616, 66272617 | (result) | 32 min each; days [$12.42, $13.28], day-hours [$12.53, $13.17]; copied back (sha256 matched) |
| 2026-11-17 | 66272512, 66272513, 66272514 | (result) | all 630 + 850 tasks completed, merge done 07:03; 40 cells x 500 data sets x 999 draws, no failed draws, about 3,500 CPU-hours; summaries and the 844 MB archive of merged rows copied back (sha256 matched; summaries recomputed locally agree to 1e-6); shard rows left on the cluster |
| 2026-11-17 | 66274792 | interim summary from shard rows (`ds_r2_balance_peek.py`), debug | monitoring only |
| 2026-11-17 | 66276359 | packing the merged rows (tar + gzip, base64 parts), debug, 2 CPUs | 2.6 min; 371 parts, about 8 s each through the tab |
| 2026-11-17 | 66272837, 66272838, 66272839 | (result) | taxi_like: 633,616 tasks ran 2.2-3.5 h; merge done about 08:20; copied back (63 MB, sha256 matched) |
| 2026-11-17 | 66277857, 66277858 | location-scale row on the day / day-hour draws, run from `~/src/perfRDD_b` | failed in 3 s: the worktree has no taxi data (git-ignored), so every worker died loading it |
| 2026-11-17 | 66278466, 66278467 | the same, rerun from `~/src/perfRDD` (updated to 3aca0c1 once no task was queued) | 44 and 40 min; day: location-scale [$11.82, $12.96], paired difference [-$0.78, -$0.15]; day-hour: [$12.02, $12.81], [-$0.72, -$0.19]; copied back (sha256 matched) |
| 2026-11-18 | none | login screen session had ended; author logged in again (tab "great lakes login") | scratch check for the author: `/scratch/stats_dept_root/stats_dept1/zoudj` and `stats_dept2/zoudj` are empty (one entry each); all PerfRDD runs are under `/home` |
| 2026-11-18 | 66381766 | review-ablation test (`ds_review_ablations.py`), debug, 8 CPUs, commit dd7bbcd, out `experiments/runs/ds_review_test` | 69 s; 2.3-2.7 s per fit at 256k, 0.6 s at 64k; MaxRSS 837 MB with 4 workers |
| 2026-11-18 | 66381844 | review ablations, `SET=long` (11 designs at 256k), 693 tasks x 8 CPUs, 2 GB/CPU, `--time=03:00:00`, commit dd7bbcd, out `experiments/runs/ds_review_ablations_999` | submitted |
| 2026-11-18 | 66381846 | the same, `SET=short` (16k, 64k), 869 tasks x 4 CPUs, 90 min limit | submitted |
| 2026-11-18 | 66381847 | merge, afterok:66381844:66381846 | submitted; about 5,200 CPU-hours expected in all |
| 2026-11-18 | 66381844, 66381846, 66381847 | (result) | the author chose the cheaper plan (256k only for seven designs, 499 draws), but the login screen ended before the cancel reached the cluster, so both arrays ran as submitted: 692 of 693 long tasks and all 869 short tasks completed; task 66381844_52 (cluster_g31, 256k, data sets 416-423) timed out at 3:00 after 7 of 8 data sets, so the merge was cancelled by its dependency; about 5,200 CPU-hours |
| 2026-11-18 | 66413741 | rerun of task 52 (`--array=52`, SET=long, BOOT=999, 4 h, commit 6529929, whose shard list starts with the same cluster_g31 shards) | 1 h 20 min; resumed from the 7 saved data sets |
| 2026-11-18 | 66413762 | interim merge, debug, LONG_DESIGNS without cluster_g31 | 2.5 min; all other cells complete |
| 2026-11-19 | 66413742 | final merge, afterok:66413741, LONG_DESIGNS = all eleven | done 00:45; 33 cells x 500 data sets x 999 draws; overview in `overview.md`; results in the 2026-11-18 research-log entry |
| 2026-11-19 | none | department billing check for the author (`my_usage`, `sreport -T billing`) | November: $194, 4th of 49 users of stats_dept1/2 (9% of about $2,120); fiscal year: 24th of 108 (1.2%); spending rule added above |
| 2026-11-19 | 66418729 | packing the review-ablation results (merged rows, summaries, logs, shard provenance; shard rows left on the cluster), debug, 2 CPUs | 1.5 min; 464,114,852-byte archive, 204 parts; copied back through the tab (about 8 s per part), sha256 matched; unpacked into local `experiments/runs/ds_review_ablations_999/` (archive kept in its `transfer/`); all 33 summaries recomputed locally agree to 2e-8. Cluster copies in `~/xfer_rev/` (about 1 GB) left for the author to delete |
| 2026-11-19 | 66418944 | full-sample reuse against the four-role estimator (review item m19; `ds_fullsample_reuse.py`), 88 tasks x 4 CPUs, Table 2's data sets at 4k/16k/64k, 999 draws, commit 7a3fe15, out `experiments/runs/ds_fullsample_reuse_999` | all 88 completed, 104.6 CPU-hours; copied back (13,013,487-byte archive, 6 parts, sha256 matched); results in the research log (2026-11-19 follow-up) |
| 2026-11-19 | 66418945 | merge, afterok:66418944 | done; 500 distinct data sets at each n |
| 2026-12-02 | none | login: the macOS UMVPN connection dropped twice at "Connecting", but port 22 became reachable anyway; the first password prompt waited too long and was restarted | logged in on gl-login3 at the second prompt; job ids now start near 159,000 (earlier ones were near 66 million) |
| 2026-12-02 | 159169 | combined taxi row (author, 2026-12-02: "Add the combined row"): R3-E1 spline score with the Poisson location-scale fit, 999 draws, `taxi_locscale_R3E1.sbatch`, 8 CPUs x 3 GB, 2:15 limit, commit 37a2db9 (contains 3821df3), out `experiments/runs/taxi_locscale_row_R3-E1` | submitted; about 8 CPU-hours expected (about $0.12) |
| 2026-12-03 | 159169 | (result) | COMPLETED in 41:40 on gl3021, 5.6 CPU-hours allocated (billing 20037 per minute, about $0.08), MaxRSS 8.4 GB for 8 workers; $12.75 [$12.21, $13.14]; copied back through the tab (one part, sha256 matched); `~/xfer_locscale_r3e1.tgz` and `~/xfer_lsr3/` left on the cluster |
| 2026-12-06 | 382408 | PopQA retrieval pool setup (`popqa_setup.sbatch`, first version: pip) | cancelled after about 10 min: `pip install vllm` backtracked through dependency versions (hundreds of `pip-unpack-*` metadata folders in `/tmp`) without installing anything |
| 2026-12-06 | 382726 | `srun` on spgpu, 1 GPU, `nvidia-smi` | A40, driver 595.71.05 (CUDA 13.2), 46,068 MiB; RHEL 8.10, glibc 2.28 |
| 2026-12-06 | 382872 | setup, second version (downloads first, vLLM with uv), commit b8eab6a; model and index in `/scratch/stats_dept_root/stats_dept1/zoudj/popqa` (author, 2026-12-06: "Use scratch"), environments `~/envs/bm25`, `~/envs/llm` | COMPLETED in 10:38 on gl3014: Qwen3-8B revision b968826d9c46dd6066d109eabc6255188de91218 (16 GB), PopQA revision 098765c79ea10a2cb19c828324e33281b8336ec0, index md5 OK (11 GB unpacked); vLLM 0.34.0, torch 2.14.0+cu130, transformers 5.22.2; `~/envs/llm` 8.7 GB, `~/envs/bm25` 0.6 GB; download caches in scratch (pip 4.3 GB, uv 9.2 GB) |
| 2026-12-06 | 383091 | pilot units and BM25 retrieval (`STAGE=pilot popqa_bm25.sbatch`), 8 CPUs, commit b8eab6a, out `experiments/runs/popqa_pilot` | COMPLETED in 2:03 on gl3131; Pyserini's `LuceneSearcher` import needs scipy, so the script used Anserini's `SimpleSearcher` directly; 4,500 queries in 109 s |
| 2026-12-06 | 383092 | generation test, 64 units, 1 A40, `--time=00:30:00`, afterok:383091 | COMPLETED in 3:35 on gl1512; model load 189 s (first compile), 64 units in 13.8 s |
| 2026-12-06 | 383665 | pilot generation, 4,000 units, 1 A40, `--time=01:00:00` | COMPLETED in 15:50 on gl1500: load 107 s, generation 820 s, 7.69M prompt tokens at 9,377 per second; copied back through the tab (4,819,798-byte archive, 3 parts, sha256 matched) to local `experiments/runs/popqa_pilot/`; results in the 2026-12-06 research-log entry |
| 2026-12-06 | none | author, 2026-12-06: "remove all the transfer and the srsd stuff" (confirmed list): deleted `~/xfer*` (21 items, every archive's sha256 matched the local records), `~/transfer3.11`, `~/srsd-benchmark`, `~/.conda/envs/srsd`, `~/.conda/envs/transfer` | home 39.3 of 80 GiB used afterwards |
| 2026-12-06 | none | login failed: port 22 of greatlakes.arc-ts.umich.edu timed out off campus; the author connected the U-M VPN, then logged in (tab "gl login") | the cluster accepts logins only from the U-M network or VPN |
| 2026-12-06 | 423950 | pool units and BM25 retrieval (`STAGE=pool popqa_bm25.sbatch`), 8 CPUs, cluster commit f3b08c1, out `experiments/runs/popqa_pool`; the pilot's `history_answers.json` copied into the pool directory first | COMPLETED in 7:13 on gl3040; 20,000 units (PopQA evaluation questions 500-5,499 x 4 draws) |
| 2026-12-07 | 423951 | pool generation, 20,000 units, 1 A40, `--time=03:00:00`, afterok:423950 | COMPLETED in 1:11:31 on gl1511: load 105 s, prompts 71 s, generation 4,106 s, 38.4M prompt tokens at 9,350 per second; no history answers generated (all cached); vLLM raised the temperature of the 190 units drawn below 0.01 to 0.01 (32 such units in the pilot); about $0.15 with 423950; rows, info, units meta and provenance (progress bars stripped) copied back through the tab (6,328,084-byte archive, 3 parts, sha256 matched) to local `experiments/runs/popqa_pool/`; the passages (74 MB) stay on the cluster; `~/xfer_popqa_pool.tgz` and `~/xfer_pool/` left there |
| 2026-12-16 | 1141023 | cascade setup (`cascade_setup.sbatch`), three Qwen3 models to scratch, commit 32db289 | COMPLETED in 5:33; model weights match the published byte sizes |
| 2026-12-16 | 1141304, 1141305 | cascade test, 64 units, 4B and 32B-AWQ, 1 A40 each | COMPLETED in 2:23 and 5:34 after about 20 minutes in the queue; one 32B answer cut at 1,024 tokens, so `MAX_TOKENS=1536` afterwards |
| 2026-12-16 | 1143194 | cascade pilot, 1.7B, 4,000 units, out `experiments/runs/cascade_pilot` | COMPLETED in 12:04 on gl1501; copied back (2,686,097-byte archive, sha256 matched) |
| 2026-12-16 | 1143192, 1143193 | cascade pilot, 32B-AWQ and 4B as single jobs | cancelled while pending, replaced by the arrays below (author: "feel free to parallelize jobs") |
| 2026-12-16 | 1147746, 1147747 | cascade pilot, 32B-AWQ in 8 pieces (40 min limit) and 4B in 4 pieces (20 min limit), commit ef8d42d | all 12 COMPLETED, 16-18 and 7-8 minutes each, started 16:54 to 19:50; copied back (4,807,759-byte archive, 3 parts, sha256 matched); `~/xfer_ct/` left there |
| 2026-12-16 | 1176188, 1176189, 1176200 | cascade pool, 20,000 GSM8K units (`STAGE=pool`, `MAX_TOKENS=1536`), commit 53c11f8: 32B-AWQ in 20 pieces (45 min limit), 4B in 8 and 1.7B in 4 (30 min limit, `KEEP=1`), submitted 22:27 (author: "Run the pool") | all 32 COMPLETED, started 2026-12-17 00:51 to 2026-12-18 06:59; 3.3 GPU-hours (2.47 / 0.58 / 0.26); copied back in two batches through the tab (11,571,499 and 11,639,393-byte archives, 6 parts each, sha256 matched) to local `experiments/runs/cascade_pool/`; `~/xfer_ct/p1`, `p2` left there |
| 2026-12-17 | none | the logged-in session ended twice while the pool waited (10:43, and about 13:00 when the Mac slept and the VPN dropped); the author logged in again each time; since 2026-12-18 the login uses `-o ServerAliveInterval=60` | jobs are unaffected by a lost login |
| 2026-12-21 | 1803939, 1803940, 1803941 | cascade pool on MMLU-Pro, 20,000 units (5,000 questions x 4 draws, none in the pilot, no unrelated text; `STAGE=pool`, `MAX_TOKENS=2048` for all three models, `OUT=$HOME/src/perfRDD/experiments/runs/cascade_pool_mmlu`), commit 53c11f8: 32B-AWQ in 20 pieces (60 min limit), 4B in 8 and 1.7B in 4 (40 min limit, `KEEP=1`) (author: "Run MMLU-Pro pool"); expected 6.9 GPU-hours, about $0.75 | submitted 21:07 with 7,175 jobs waiting on spgpu; all 32 finished, first start 22:45, last end 2026-12-22 11:37; 9.4 GPU-hours, about $1.02 (7.42 / 1.47 / 0.55); `sacct` still showed 6 pieces as running or pending after the queue was empty, so completion was checked from the logs (`GEN_DONE`) and unit counts; copied back through the tab (52,614,022-byte archive, 24 parts, 187 s, sha256 matched); `~/xfer_ct/mm` and `~/xfer_ct/mmlu_out.tgz` left there |
| 2027-01-01 | 2728865, 2728866, 2728867, 2728868 | weekly-review runs (author, 2026-12-28: "run now"): taxi rows at eps 0.125 and 0.15 (array and merge with `ROWS_OVERRIDE`), Appendix 7.1 rerun and rate check (`ds_scope_review_20261228.sbatch`, `WHAT=a6`, `WHAT=rate`) | all FAILED within seconds: `execve(): /home/zoudj/envs/perfrdd/bin/python: No such file or directory`; the environment's link pointed into `~/.conda/envs/srsd`, deleted on 2026-12-06; output folders removed |
| 2027-01-01 | none | Python repair (author: "Yes, recreate it"): `conda create -y -q -n perfrdd-py38 python=3.8.20` (an offline create failed, the package cache was incomplete), link and `pyvenv.cfg` of `~/envs/perfrdd` repointed | import test passed (numpy 1.24.4, scipy 1.10.1, pandas 2.0.3); `perfrdd-py38` is 387 MB and must stay |
| 2027-01-01 | 2729885, 2729886 | taxi rows at eps 0.125 and 0.15, 999 draws each, 8 CPUs per array task, cluster commit 6e1cb7b (contains 19d8441) | COMPLETED, 3 to 4.5 minutes per task, about 2 CPU-hours in all (about $0.03; 15 had been expected); merged 999/999 draws per row; $12.31 [$11.79, $12.76] and $11.78 [$11.02, $12.41] |
| 2027-01-01 | 2729887 | Appendix 7.1 rerun on Phi = [-1.5, 1.5], 500 data sets, 8 CPUs, out `experiments/runs/ds_appendix6_rerun_phi15` | table in the research log entry "Weekly scope review" (2027-01-01) |
| 2027-01-01 | 2729888 | rate check without independence, 1,000 data sets, step sizes to 256,000 and location-scale sizes to 64,000, 8 CPUs, out `experiments/runs/ds_rate_no_independence` | running more than two hours when this row was written (about one hour had been expected); result in a later row |
| 2027-01-01 | 2729887, 2729888 | (result) | COMPLETED in 16:52 (2.2 CPU-hours) and 2:49:39 (22.6 CPU-hours; the pair sums at 64,000 were slower than timed on the Mac); with the taxi rows 28.9 CPU-hours, about $0.43; rate table in the research log entry "Rate of the threshold estimate when the spread of eta depends on X: the rerun" |
| 2027-01-01 | none | copy back through the tab (`gl_fetch_parts.sh`, 1 part, 8 s): the two simulation folders, `taxi_robust_boot/eps0.125` and `eps0.15` without shards, `logs_20261228` | 1,953,080-byte archive, sha256 matched; unpacked into local `experiments/runs/`; `~/xfer_sr.tgz` and `~/xfer_sr/` left on the cluster |
| 2027-01-02 | none | inputs for the CHIP and MIPS tests of the data page sent up through the tab: the two processed parquet files, recompressed (126 MB, 15 parts of 9 MB, 19 s each, sha256 matched), now in their `data/processed/` folders in the clone | a 9 MB part is about the size to send at once; on 2027-01-02 the login had been up for 10 hours |
| 2027-01-02 | 2767934, 2767935, 2768355-2768357 | sizing for `page_test_spread_array.sbatch`: one halving or resample each, 4 CPUs, 32 GB | 2767935 FAILED: `chip_premiums.csv` was only a Git LFS pointer (see the lesson below); the others COMPLETED, 81 to 226 s per item, peak 7 to 12 GB; the first halvings equal the Mac's |
| 2027-01-02 | 2768735 | spread of the budget curves, 5 tests x (20 halvings + 100 resamples) in 60 pieces, 4 CPUs, 20 GB, `--time=01:45:00`, commit bdc8d12, out `experiments/runs/page_test_spread` (author: "its ok if we need to use the cluster") | all 60 finished within 50 minutes of submission; with the sizing jobs 88 CPU-hours (from the jobs' own timings), about $1.30; peak 12.6 GB; copied back (313,464 bytes, sha256 matched) |

Lesson (2026-11-15): seconds per replication at n = 64k ranged from 796 to 1637 across
standard nodes, a factor of two, so a time limit of 1.7 times the median was too tight for
the slowest nodes. Allow about 2.5 times the median, or make shards one round long.

Lesson (2026-11-17): a second worktree keeps queued tasks on their commit, but it has none
of the git-ignored inputs (the taxi parquet, saved runs); jobs that read them must run from
the main clone or be given absolute paths.

Lesson (2027-01-02): the cluster has no Git LFS, so every CSV kept in LFS is a three-line pointer
in the clone. Send the real file up, put it in place for the jobs, and restore the pointer
afterwards (`git checkout -- <file>`). `~/xfer_spread/chip_premiums.csv` is the real CHIP table.
