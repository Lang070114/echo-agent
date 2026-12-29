# ECHO · 智能体自进化算法探索

**当智能体已经能稳定到达终点，它怎样发现一条刚刚打开的近路？**

ECHO 从行动中积累一张经验图，沿成对的走廊推断潜在通路，再亲自验证有望节省步数的候选。图中三条路线取自同一次真实训练。第 3,000 步后墙上开门，智能体先沿旧路绕行，首次穿门时走了 11 步，最终将路线缩短至 9 步。

![从17步到9步的策略变化](figures/routes.svg)

**[阅读完整项目报告](REPORT.md)**　·　[算法源码](agents.py)　·　[任务实现](tasks.py)　·　[结果汇总](results/summary.csv)　·　[逐次数据](results/runs.csv)

## 实验发现

11 项任务，30 个配对随机种子，7 个外部对照配置，3 个消融版本和 1 个完整方法。所有方法使用相同的真实交互步数预算。在线效率为成功回合的理论最短步数之和除以全部训练步数，动态任务取变化后阶段。

| 方法 | 11 项任务平均在线效率 | 固定位置开门后 | 开门后最终走最短路的种子数 |
|---|---:|---:|---:|
| ECHO | **85.81%** | **92.63%** | **29 / 30** |
| NoCheck · 不主动复查 | 80.11% | 51.91% | 0 / 30 |
| OnPath · 只查常走的路 | 75.76% | 56.93% | 5 / 30 |
| Dyna+Low · 低探索率 Dyna-Q+ | 62.26% | 77.08% | 26 / 30 |

主动复查也有成本。墙始终没开时，NoCheck 比 ECHO 高 2.21 个百分点。报告第 5 节还分析了一个反例，解释智能体为何穿过新门后仍然绕路。

## 在本机运行

仅使用 Python 标准库，建议 Python 3.10 及以上。正式实验使用 CPython 3.12.14。进入仓库根目录运行以下命令即可，无需下载数据集或配置密钥。Windows 上可将 `python` 换成 `py -3`。

### 快速查看一次成功和一次失败

```bash
python demo.py
python demo.py --seed 54
python -m unittest -v
```

第一个命令重放种子 30，输出第 3,239 步的预测冲突及前后路线。第二个命令重放未能学会最短路的情况。单元测试覆盖环境规则、路径长度、冲突修复、评测隔离和可复现性等。

### 复现整套实验

```bash
python run.py --start 30 --seeds 30 --workers 4 --out scratch
python analyze.py scratch
```

新数据保存在 `scratch/`，可与版本库的 `results/` 比较。`analyze.py` 针对完整 11 项任务和 30 个配对种子计算区间。只想试跑时可执行 `python run.py --tasks Lake4 Open --seeds 2 --workers 1 --out scratch/quick`，直接查看生成的 `summary.csv`。

若要重新生成报告所用的 CSV 文件和三幅图，请在仓库根目录依次执行下列命令。此操作会更新 `results/` 和 `figures/` 中的同名文件。

```bash
python run.py --out results
python analyze.py results
python figures.py
```

## 如何查数据

| 文件 | 内容 |
|---|---|
| [runs.csv](results/runs.csv) | 每个任务、种子、算法和阶段一行。3,630 次训练，动态任务分阶段后共 4,620 行 |
| [summary.csv](results/summary.csv) | 每项配置的样本数、效率均值和标准差、冻结评测、奖励及复查统计 |
| [paired.csv](results/paired.csv) | ECHO 减去各对照的差值、配对 95% 区间和胜平负次数，差值按百分点计 |
| [curves.csv](results/curves.csv) | 动态任务每 300 步记录的阶段内累计成功次数和有效步数 |
| [events.csv](results/events.csv) | 经验图中旧预测与新观测发生冲突的全局步数、状态、动作、旧落点和新落点 |

`budget` 为真实交互次数，`wins` 为训练成功回合数，`reward` 为训练总奖励，`credit` 为成功回合对应的理论最短步数之和，`efficiency = credit / budget`。`success`、`spl`、`return` 均来自冻结评测。`first_opt` 是本阶段首次用最少动作完成回合的结束步数，空白代表未发生。`probes` 和 `changes` 记录经验图方法安排的主动复查次数与实际预测冲突次数。其他算法这两列以 0 占位。

算法、环境规则、实验限制与参考来源详见 [REPORT.md](REPORT.md)。
