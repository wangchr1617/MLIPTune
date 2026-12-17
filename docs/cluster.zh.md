# 集群作业

先生成标注任务包，核对内容后再到集群提交。生成器支持 CP2K 和 VASP。

## 生成批处理脚本

```sh
mlip-tune label prepare --run RUN
mlip-tune label script --bundle RUN/label-pack --scheduler slurm \
  --output RUN/label.slurm --cpus 8 --walltime 02:00:00
```

OpenPBS 和 PBS Pro 选 `pbs`，Torque 选 `torque`，Slurm 选 `slurm`。命令在本地根据已冻结的任务包生成脚本。以 CP2K 为例，数组中的每个任务通过包内的 `run_case.sh` 运行一个算例。若只有一个算例，则生成普通批处理作业。调度器用法见 [OpenPBS qsub](https://github.com/openpbs/openpbs/blob/master/doc/man1/qsub.1B)、[Torque 作业数组](https://docs.adaptivecomputing.com/torque/5-1-0/Content/topics/torque/2-jobs/multiJobSubmission.htm) 和 [Slurm 作业数组](https://slurm.schedmd.com/job_array.html)。

复制到集群时保持脚本与任务包的相对位置，从脚本所在目录提交。每个算例启动一个 CP2K 进程，`OMP_NUM_THREADS` 取自 `--cpus`。脚本默认在 `PATH` 中查找 `cp2k.psmp`，结果写入提交目录下的 `labels/`。用 `--executable` 指定绝对路径或 `PATH` 上的集群启动脚本，用 `--results` 更改输出目录。运行时可通过 `MLIPTUNE_LABEL_PACK`、`MLIPTUNE_RESULTS` 和 `MLIPTUNE_CP2K` 覆盖相应路径。

作业完成后，将结果复制回运行 MLIPTune 的机器，再执行收集命令。

```sh
mlip-tune label collect --run RUN --results RUN/labels
```

## VASP 作业

为 VASP 任务包选择能加载运行环境并启动本集群授权版 `vasp_std` 的脚本。生成时用 `--executable` 指定，或在提交时设置 `MLIPTUNE_VASP`。如果所有元素共用一个外部文件，用 `MLIPTUNE_VASP_POTCAR` 指定它在计算节点上的路径。分元素存放时，让 `MLIPTUNE_VASP_ASSET_ROOT` 指向包含各个 `ELEMENT/POTCAR` 的目录。更换路径后仍按原 SHA-256 校验。

在计算节点上分开存放冻结的任务包和输出目录。回传结果日志与输入哈希记录供收集程序核验。受许可约束的文件应留在计算环境中，不放进任务包或结果归档。
