# 多模型替换评审的最少标注量

[论文 PDF](model-audit-paper.pdf) · [初评和复评雷达图](model-audit-radar.png) · [研究方案和评分依据](plan-and-review.md)

所有结果对应冻结的公开数据批次。本文为研究稿。


本目录复现论文的 Lean 定理、Python 穷举检验和两项公开数据实验。测试过 Windows、Python 3.12.3、Lean 4.24.0。模型和审核策略使用固定种子 `20261209`。单线程运行便于复现。

```sh
python -m venv .venv
# 激活虚拟环境后运行以下命令
python -m pip install -r requirements.txt
lean Audit.lean
python check.py
python verify_results.py results
```

`results/summary.json` 记录六种设置的标注数、全部基线、数据哈希与预算见证。每个 `.npz` 包含覆盖矩阵、审核索引和覆盖要求，CSV 包含组内区间及全标签对照。校验器重新检查可行性，并使用精确整数和有理数算术检查上下界相等。校验器读的是随附结果。重跑实验可重新推导模型预测和覆盖矩阵。

## 重跑数据实验

在 PowerShell 中运行以下命令，默认从 UCI 下载两个数据集原始 ZIP，结果写入新目录。

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python benchmark.py --output replay-results
python verify_results.py replay-results
```

离线运行可用 `python benchmark.py --adult <adult.zip> --bank <bank+marketing.zip> --output replay-results`。研究平台或依赖版本变动可能导致训练预测细节变化，版本、切分与哈希记录在输出中。

- Adult 使用官方 `adult.data` 和 `adult.test`。SHA-256 为 `7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb`。[UCI Adult](https://archive.ics.uci.edu/dataset/2/adult)
- Bank Marketing 取 `bank.zip` 内的 `bank-full.csv`。SHA-256 为 `e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4`。[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)

`paper.tex` 是论文源稿，可用 `tectonic paper.tex` 编译。首次编译需相应 TeX 宏包与 Fandol 字体。
