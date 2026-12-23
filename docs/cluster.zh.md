# 集群作业

在本地生成并检查完标注任务包后，即可提交到集群队列执行。批处理脚本生成器同时支持 CP2K 和 VASP 任务包。

## 生成批处理脚本

```sh
mlip-tune label prepare --run RUN
mlip-tune label script --bundle RUN/label-pack --scheduler slurm \
  --output RUN/label.slurm --cpus 8 --walltime 02:00:00
```

按集群调度系统选择 `pbs`（OpenPBS / PBS Pro）、`torque` 或 `slurm`。命令会基于已冻结的任务包在本地生成脚本。以 CP2K 为例，每个数组子任务都会通过包内的 `run_case.sh` 计算一个构型；若包内只有一个算例，则生成普通批处理作业。各调度器的选项可参考 [OpenPBS qsub](https://github.com/openpbs/openpbs/blob/master/doc/man1/qsub.1B)、[Torque 作业数组](https://docs.adaptivecomputing.com/torque/5-1-0/Content/topics/torque/2-jobs/multiJobSubmission.htm)和 [Slurm 作业数组](https://slurm.schedmd.com/job_array.html)。

上传到集群时保持脚本和 `label-pack/` 的相对位置不变，并在脚本所在目录提交。每个 CP2K 任务默认从 `PATH` 查找 `cp2k.psmp`，按 `--cpus` 设置 `OMP_NUM_THREADS`，把输出写入 `labels/`。生成时可用 `--executable` 和 `--results` 覆盖默认路径，运行时也可通过 `MLIPTUNE_LABEL_PACK`、`MLIPTUNE_RESULTS` 和 `MLIPTUNE_CP2K` 临时指定。

计算结束后，把结果目录拉回运行 MLIPTune 的机器，执行收集命令即可：

```sh
mlip-tune label collect --run RUN --results RUN/labels
```

## VASP 作业

为 VASP 任务包准备一个能加载运行环境并调用授权版 `vasp_std` 的启动脚本，生成时通过 `--executable` 指定，或在提交时设置 `MLIPTUNE_VASP`。如果所有元素共用单个外部赝势文件，用 `MLIPTUNE_VASP_POTCAR` 指定它在计算节点上的路径；如果分元素存放，让 `MLIPTUNE_VASP_ASSET_ROOT` 指向包含各个 `ELEMENT/POTCAR` 的目录。修改路径后仍会按原 SHA-256 摘要校验。

在计算节点上请将冻结的任务包与输出目录分开放置，回传结果日志和输入校验记录供收集程序核对，受许可限制的赝势文件留在集群即可。
