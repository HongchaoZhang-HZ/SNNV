# ATVA SNNV 实验证据独立审计（2026-08-14）

## 结论

**限界通过（PASS with qualifications）。** E2 与 E3 最终账本、本地日志和哈希闭合；E4 三份 canonical JSON 可由声明输入按既定优先级逐字重建；E1 的 3,000 条查询结构与计数闭合。可保留下述逐实验、逐 regime 的描述性结果。不得把这些证据扩写为跨配置总体加速、统计显著性或完整本地可重放性。

本审计未启动新实验、GPU、付费、分布式或长时计算；只读复验现有证据。G0 基线在新假设前已完成：`/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/g0_env/baseline_mnist5/results.json`，SHA-256 `e12ef9c446afdeb5966ce02284866ee827dfa3ce1c64c3e5ed69ddabe977c087`，5/5 certified。

## 主张处置

### 保留

1. **E1 查询级结果。** `full` 模式穷举所有可行 latency 组合，因此 `gap <= 0` 是 exact nonrobust（含 tie），不是 unknown。

   | 数据集 | certified | exact nonrobust | unknown | certified rate | Wilson 95% CI |
   |---|---:|---:|---:|---:|---:|
   | MNIST | 930 | 70 | 0 | 93.0% | [91.25%, 94.42%] |
   | Fashion-MNIST | 950 | 50 | 0 | 95.0% | [93.47%, 96.19%] |
   | CIFAR-10 | 669 | 331 | 0 | 66.9% | [63.92%, 69.75%] |

   三份文件均为 1,000 个唯一 selected index、1,000 条完整记录，且 `(gap > 0) == certified`。

2. **E2 深度上限 6 的配对描述。** 10 个 rank × 3 个策略共 30 次执行均为 `unknown_depth_cap`，没有 certificate outcome 差异。仅 rank 2 的结构轨迹不同：selected / influence / choice-influence 的 solved subproblems 分别为 418 / 280 / 418；其余 rank 均为 127 / 127 / 127。wall-time 中位数分别为 9.956 / 10.356 / 10.275 s。`n=10`，且各执行批次存在并发和系统负载差异，故只作描述，不作显著性、等价性或加速主张。该结论仅覆盖 depth cap 6；不等待、也不并入后续 depth-20 follow-up。

3. **E3 固定十对样本的探索性结果。** attempt01 命令退出码虽为 0，但遗漏 `SNNV_LP_BACKEND=highspy`，产物记录 `scipy`，结构门判失败，且未启动 treatment。attempt02 的 baseline 为 `highspy`，与 retained 17D+3L control 的 sample、pixels、outcome、depth、delta 一致，判定 `PASS_TIMING_ONLY`。十个 15D+5L treatment 为 7 certified、1 internal-timeout unknown、2 external timeout；retained 17D+3L control 为 6 certified、4 unknown。配对转移为 C→C 6、U→C 1、U→U 1、U→external-timeout 2。因此“前景像素增加会降低 certified fraction”的方向性假设不受本样本支持；`n=10`，不得作显著性或总体改善主张。img4 与 img11 在 660 s 外部超时后按设计没有 `result.json`；缺失结果与 exit 124、status、stdout/stderr 一同是应保留的失败证据，不得补造。

4. **E4 逐 regime outcome 和分列时间。** `C/NR/U` 为 certified / not robust / unknown；`TO` 只计文件中显式 `timed_out=true`。`clipped` 是把实际时间截到 600 s 的报告变换，不是观测时间或缺失值插补。

   | regime | method | C/NR/U | TO | actual mean / median (s) | clipped@600 mean (s), n clipped |
   |---|---|---:|---:|---:|---:|
   | 17D+3L, eps=.05 | adaptive | 293/7/0 | 0 | 27.833 / 0.110 | 22.678, 6 |
   | 17D+3L, eps=.05 | full | 292/7/1 | 0 | 125.446 / 152.064 | 125.446, 0 |
   | 17D+3L, eps=.05 | DCS | 292/7/1 | 0 | 121.425 / 147.413 | 121.425, 0 |
   | 17D+3L, eps=.10 | adaptive | 218/0/82 | 82 | 260.920 / 0.148 | 171.758, 75 |
   | 17D+3L, eps=.10 | full | 0/12/288 | 0 | 288.000 / 300.000 | 288.000, 0 |
   | 17D+3L, eps=.10 | DCS | 0/12/288 | 0 | 288.000 / 300.000 | 288.000, 0 |
   | 19D+1L, eps=.20 | adaptive | 269/0/31 | 31 | 101.449 / 0.117 | 61.248, 30 |
   | 19D+1L, eps=.20 | full | 0/3/297 | 0 | 297.001 / 300.000 | 297.001, 0 |
   | 19D+1L, eps=.20 | DCS | 0/3/297 | 0 | 297.001 / 300.000 | 297.001, 0 |

### 弱化

- E1 的 Wilson 区间是固定选取的前 1,000 个 correctly classified 查询上的 query-level 描述区间，不是独立抽样保证或全数据集总体区间。E1 没有 campaign charter、experiment ledger、环境快照或最终 artifact manifest；Fashion-MNIST 与 CIFAR-10 的运行 config 还分别写 3 epochs / 12,000 train limit，而 checkpoint 的 `train_summary` 写 10 / 60,000 与 20 / 50,000。故只保留哈希绑定的查询结果，不称“完整可重放实验”。
- E2 只能说“到 depth 6 未观察到 outcome 差异”，不能说策略等价。并发批处理时间不能支持加速结论，`n=10` 也不能支持显著性结论。
- E3 只能作为固定十对样本的探索性反例/方向检查。原 aggregate 内 retained control 路径指向远端 `results/rand17d3l_...`，本地归档实际位于 `results/mi_server_17d3l_010/`；现已用 append-only correction 修复路径语境，10/10 文件存在且哈希一致，原 aggregate、ledger 和指标均未改写。环境证据仍有缺口：`pip freeze` 失败；runtime probe 写 `highspy 1.14.0`，attempt01 diagnosis 写 `1.11.0`；本地又缺少冻结哈希所指的 `experiments/foreground_fraction_frontier.py`，故不能声称当前 checkout 可逐命令重放。
- E4 的 full/DCS unknown 多在约 300 s 结束，但 canonical JSON 未显式标记 timeout；不得把全部 unknown 自动称作 timeout。任何 timeout-accounted 报告必须同时列出结论、显式 timeout、actual 与预先定义的 clipped 变换。

### 删除

1. 删除 E1 `robustness_summary.unknown_pct` 的现有解释：其数值实际等于 exact nonrobust 比例 7.0% / 5.0% / 33.1%，不是 unknown。
2. 删除 rebuttal 原句：

   > Across all 900 queries, our approach is 3-9x faster than the baselines in mean runtime, with median runtimes three orders of magnitude lower.

   当前 canonical actual mean 的 baseline/adaptive 比值按三个 regime 约为 2.93、4.36–4.51、1.10；clipped@600 比值约为 4.85、5.35–5.53、1.68，均不支持跨全部 900 查询的“3–9x”。原表的 594/576 s 又与约 300 s 的实际 baseline cap 不一致，且文稿未定义 actual、clipped 或 imputed。不同方法的 cap、结论构成和删失方式也不同；即使若干 median 的算术比值达到三数量级，也不能解释为可比的端到端速度。不要用新的跨-regime speedup 句替换。可保留上一节逐 regime outcome counts 与 actual/clipped 分列。
3. 删除任何“E1–E4 全部账本闭合且可由当前本地代码完整重放”的总括主张；E1/E4 没有 skill-format experiment ledger，E3 driver 当前缺失，环境捕获也不完整。

## 结构、哈希与优先级复验

### 权威输入

| 范围 | 绝对路径 | SHA-256 |
|---|---|---|
| E1 MNIST | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e1_scale/mnist/results.json` | `c89451c6c3e0623d0690e7f7bb1c23dc97eb464628611aeab8324b43496055b1` |
| E1 Fashion-MNIST | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e1_scale/fashion-mnist/results.json` | `d4b4d1ed9658b39410148e39dec3fd24c75c66ef2bbe34f405a3c5e7d54c5540` |
| E1 CIFAR-10 | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e1_scale/cifar10/results.json` | `311c4676411b79bc23c13f7cc8b27472ed61d52db088f1763baa899087f5144c` |
| E2 final ledger | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e2_split/experiment-ledger.json` | `f25d2c730ed68b349b7313dd1888f6c50f3fb79eebdfbb8112a6181bd30e26a5` |
| E2 paired analysis | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e2_split/paired-analysis.json` | `9499f122245bda7477034bb3218594d82f4b9a3f76407497705b8876646a6997` |
| E3 final ledger | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e3_frontier/experiment-ledger-final.json` | `60362dcbb8017a8493c559a356cb6ec1a3e4e3191b58523fa702d50a9cb03a4e` |
| E3 aggregate | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e3_frontier/aggregate_summary.json` | `40ce3c57c54391f2ef57ceacf3d5a186c9a41d217d154bd83b227b965f7a16a7` |
| E3 attempt02 config | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e3_frontier/e3_config_attempt02.json` | `419cddc72ecabb781c2762febe15f85000c7200c73d023f696c3755dd9a5142e` |
| E3 final manifest | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e3_frontier/artifact_manifest_final.sha256` | `bb87f0f3bc6bc9b7f3ba31da554bf83db88edfce416a87c3a36579261623e656` |
| E3 path correction | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e3_frontier/retained-reference-path-correction.json` | `bf0eb9cb7e703b32a61a1b41b6d03ec4543d88cca9caa3a5f2cd8545ad0bb638` |
| E4 17D+3L eps=.05 | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e4_analysis/canonical_17d3l_eps005.json` | `ef141dc695adeb30debf1bbdda2af7fdc1d21cc9dae19729bb39cb65334ee5eb` |
| E4 17D+3L eps=.10 | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e4_analysis/canonical_17d3l_eps010.json` | `8715b1fe321630d2244942efcdd0dfe528a4d689b651cf3ec8653f5b9e606713` |
| E4 19D+1L eps=.20 | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/results/atva_camera_ready_20260814/e4_analysis/canonical_19d1l_eps020.json` | `2d14092096124e65b29cb8a0617e489cc9fbfd5fe1175b0720fcf59d3c62b513` |
| E4 merger | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/experiments/aggregate_rebuttal_results.py` | `d6b3960b14ea4402f7c699e5a6221cef73ac81f8a20e560ecd634ec8d596ce6a` |
| rebuttal 原文 | `/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/Rebuttal/Response-Draft.md` | `bde5723ca249fcfd064e3f9c9a05c8871a209355513d606b9f24ac75a4e6f797` |

E2 ledger schema version 1，共 30 项：10 selected、10 influence、10 choice-influence；补齐远端日志前，本地 validator 因 30 个 log 缺失返回 exit 1。日志补齐后重验为 `errors=[]`、`experiment_count=30`、`PASS`，ledger 哈希未变。该失败—补齐—通过链应保留。

E3 final ledger schema version 1，共 12 项：1 failed attempt01 baseline、1 successful attempt02 baseline、8 successful treatments、2 external-timeout treatments；本地 validator 返回 `errors=[]`、`experiment_count=12`、`PASS`。final manifest 的 80/80 项存在且哈希一致；append-only path correction 的 10/10 retained references 存在且哈希一致。

E4 每份 canonical 各 300 条、canonical key 唯一且有序。声明输入数分别为 42 / 47 / 23，所有输入路径与哈希匹配。合并优先级是“后出现的 non-null method block 覆盖旧 block；null 不覆盖”；独立重建的 `records`、`summary`、`inputs`、`merge_policy` 与保存文件完全一致。superseded 计数为：eps=.05 adaptive 26 次（13 条记录，最大链 2）；eps=.10 adaptive 89 次；19D+1L adaptive/full/DCS 分别 31/6/6 次。未发现未声明覆盖。

## 命令、预算与偏差

| 复验命令（摘要） | exit | 结果 |
|---|---:|---|
| 独立 Python 解析 E1 三份 JSON、唯一性、计数、Wilson 95% CI | 0 | 3×1,000 闭合 |
| `experiment-ledger.py validate --ledger .../e2_split/experiment-ledger.json`（日志补齐前） | 1 | 30 个 log 缺失，失败保留 |
| 同一 E2 validator（日志补齐后） | 0 | 30 项，`errors=[]`，PASS |
| 独立 Python 重算 E2 十对 outcome、solved subproblems、wall time | 0 | 与 paired analysis 一致 |
| `experiment-ledger.py validate --ledger .../e3_frontier/experiment-ledger-final.json` | 0 | 12 项，`errors=[]`，PASS |
| 独立 Python 校验 E3 final manifest 与 path correction | 0 | 80/80 与 10/10 通过 |
| 独立 Python 由 E4 全部声明输入重建三份 canonical | 0 | 结构、哈希、计数、优先级一致 |
| `PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider tests/test_aggregate_rebuttal_results.py -q` | 0 | 22 passed |

预算结果：E2 每次外部 cap 660 s，30 次均 success，总 process elapsed 337.367 s。E3 应以 superseding attempt02 config 为准：含失败 baseline 的 process 1,979.574 / 7,920 s；treatment makespan 663.940 / 2,640 s；最大并发 5；img4/img11 各在 660 s 外部超时并保留 exit 124。旧 charter 的 7,260/1,980 s 已被 attempt02 config 显式 supersede。本审计对 E1/E4 只读且未启动计算；E1 是本 campaign 新运行，但缺少同等 ledger/budget 记录，E4 是既有 artifacts 的 canonicalization。这些是证据偏差，不是可补写的成功证据。

工作树固定在 branch `main`、HEAD `5b62c325f720ea6164513b2185698d2e639a9275`。本报告只写入本文件；未编辑论文、脚本、实验产物或其他用户文件。由于任务限制写入范围且本产物不是支持的 workflow handoff kind，未创建 exchange page。
