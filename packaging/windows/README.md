# Scheduleurm Windows x64 安装与升级说明

本压缩包为 Scheduleurm `@VERSION@` 官方 Windows x64 便携版（自带 Python `@PYTHON_VERSION@` 及终端界面、MCP 依赖），适用于 Windows 10/11 x64，可离线安装或原地升级。

## 重要更新（@VERSION@）

- **Slurm 租约真实 `CPU free` 核算与防超卖修复**：修复 Slurm 节点仅扣减 Slurm 账面分配而忽略宿主机真实 `loadavg` 的问题（避免在存在脱离 Slurm 进程或超核线程时虚报空核、导致超卖与错误选点）；远端 Broker 在锁内同步按实测负载与 1 分钟启动爬坡窗口复核物理核上限，并将可扩容槽位与 QoS 批分片统一收紧到真实可用核数。
- **Slurm 租约与 GPU 调度增强**：默认取消客户端侧 8 作业上限（`slurm_lease_max_jobs` 默认 `0`，交由 Slurm 自身 `MaxJobs`/QoS 管控）；支持可选单卡 Batch Step 按需共享（`slurm_lease_batch_steps`）、GPU 租约弹性 CPU 核数（`gpu_step_cpu_cores`）、可选用户自定义阶段共享配置（`gpu_profiles.json`），以及 `gzip` + SHA-256 校验脚本部署。
- **全卡 GPU 实时监控与 TUI 优化**：Slurm GPU 节点可开启 `slurm_gpu_telemetry_probe: true` 展示整机全部物理 GPU 的显存与 10 秒平均利用率（清晰标注 `outside lease` 外部占用卡）；Windows CPU 节点可设 `windows_monitor_gpus: false` 跳过亮机卡探测，把界面位置留给真正算力卡。
- **故障诊断、防误重投与防爆盘**：修复任务显存峰值在短暂空闲间隙被清零的问题；非零退出时自动全日志扫描硬错误并避免把已有进度的长任务误判为 OOM 盲目重投（升级为 `APP_NONZERO_EXIT` 告警）；结果回传新增低磁盘保护（默认保留 `20 GB`）与大型临时缓冲默认排除规则；切片 UTF-8 日志解码改用容错替换。
- **终端布局与 Windows 原生账号面板**：节点表按窗口宽度自适应排布（四卡分行标明 GPU 编号，按 `n` 查看详情，按 `b` 切换账号面板），保留完整的原生 Windows 账号路由（无需 WSL、Node.js 或单独安装 Python，旧版 WSL 联动仍可选用）。

## 调度与安装功能

- **Slurm Lease 零 sudo 调度后端（CPU + GPU 全支持）**：支持通过普通用户 Slurm 租约作业（`sbatch` + 共享 NFS 协调池）向 HPC **CPU 与 GPU 计算节点**派发任务。所有任务均运行在 Slurm 作业 cgroup/cpuset 中，**在 `squeue` / Slurm 中完全可见，不再产生脱离 Slurm 的影子任务**。GPU 节点支持 `--gres=gpu`、同卡多任务打包、CPU-only 任务零 GPU 租约隔离，以及在节点 CUDA 用户态驱动异常时开启 `slurm_lease_gpu_monitor_only: true` 仅监控不派发 GPU 任务。
- **多端共享租约**：同一账号下的多个 Windows / Linux / WSL 客户端指向同一个共享 NFS `slurm_lease_root` 时，会自动复用已有 Slurm 租约并按 QoS 限额协同核算，空闲超时后自动释放 Slurm 作业。
- **非阻塞 Watcher 探测、可靠退出码与 TUI 视图**：Watcher 并发采集节点与运行态，具备租约退出哨兵、容量等待不消耗重试次数、大队列 I/O 优化及原生 Windows CPU/GPU 轻量监控；TUI 节点栏实时展示 `Slurm idle=...`、`lease=...`、GPU 租约与 monitor-only 状态。
- **支持原地升级**：若本机已安装旧版（如 `0.1.0+win.4` 或 `0.2.0`），直接关闭 watcher / TUI / MCP 后运行 `install.cmd` 即可原地升级，**自动保留 `state\` 下的 `nodes.json`、`queue.json`、历史和日志**。

## 全新安装 / 原地升级

1. 将 ZIP **全部解压**（不要在压缩包预览窗口里直接运行）。
2. 如为升级旧版本，先关闭正在运行的 `start-watcher.cmd`、`open-tui.cmd` 以及已连接该目录的 Codex/MCP 进程。
3. 双击 `install.cmd`，按当前用户安装/升级到 `%LOCALAPPDATA%\Scheduleurm`（无需管理员权限）。如需自定义目录，在 PowerShell 中运行 `.\install.cmd -InstallDir "D:\Apps\Scheduleurm"`。
4. 从开始菜单打开 **Scheduleurm**，或运行安装目录里的 `open-tui.cmd`。首次安装的节点表为空，界面可直接打开；配置节点后即可派发。
5. 如需命令行，在安装目录打开 PowerShell，运行 `.\scheduleurm.cmd status --readonly`。

## 配置节点与 Slurm Lease（HPC 集群必读）

连接 Linux 服务器前，请确保已启用 Windows OpenSSH 客户端，并在 `%USERPROFILE%\.ssh\config` 中配置自己的 SSH 别名与免密登录（先用 `ssh -o BatchMode=yes hpc-login true` 验证通过）。

参考安装目录里的 `nodes.example.json` 修改 `state\nodes.json`：

- **普通 SSH Linux 节点**：参考 `compute-a` 示例配置 `host`、`cpu_cores`、`ram_headroom_mb` 和 `capabilities`。
- **Slurm 管控的 HPC 计算节点（推荐 / 禁止影子任务环境必需）**：参考 `hpc-node001`（CPU 节点）与 `hpc-node007`（GPU 节点）示例：
  - 将 `host` 设为登录节点的 SSH 别名（可配合 `ssh_proxy_jump` / `ssh_proxy_jumps`）。
  - **删除旧版配置中的 `sudo_ssh_host` / `sudo_ssh_run_as`**。
  - CPU 节点：设置 `"slurm_lease": true`、`"slurm_lease_node": "node001"`、`"slurm_lease_partition": "cpu"`、`"slurm_lease_qos": "normal"`（如集群无需指定 QoS 可设为 `""`）、`"slurm_lease_max_total_cpus": 0`。
  - GPU 节点：额外设置 `"slurm_lease_partition": "gpu"`、`"slurm_lease_gpus_enabled": true`、`"slurm_lease_gpu_gres": "gpu"`、`"slurm_lease_gpu_lease_cpus": 8`、`"slurm_lease_gpu_vram_mb": 11264`（若节点用户态 CUDA 驱动异常可先设 `"slurm_lease_gpu_monitor_only": true` 仅监控不派发 GPU 任务）。
  - 设置 `"slurm_lease_root"` 指向集群共享 NFS 目录（如 `"/home/YOUR_USER/scheduleurm_work/.slurm_leases"` 或 `"~/scheduleurm_work/.slurm_leases"`；同账号多人共用时填相同路径即可共享租约池）。
  - 若集群登录节点默认 `$PATH` 不含 Slurm 命令，可额外填写 `"slurm_bin_dir"`（例如 `"/cm/shared/apps/slurm/<version>/bin"`；未填时也会自动搜索 `$PATH` 及 `/cm/shared/apps/slurm/*/bin`）。

节点配置更改后重新打开界面或重启 watcher。需要自动派发时，双击 `start-watcher.cmd` 并保留窗口；也可用 `.\scheduleurm.cmd dispatch` 手动派发。安装时不会启用开机自启。

每台电脑各自保存队列、历史和日志。新装不会继承发送方的节点、SSH 配置或任务。结果目录自动回传及自动跨节点迁移默认关闭（可通过环境变量覆盖）。

## 可选账号面板

### Windows 本机模式（默认）

在安装目录双击 `codex-login.cmd`，输入账号别名，按官方 CLI 提示登录。再双击 `open-tui.cmd` 即可看到账号面板。

在安装目录打开 PowerShell，先登录一个账号。把 `work` 换成自己的别名。别名限 1 至 14 个英文字母、数字、连字符或下划线，首位使用字母或数字。

```powershell
.\codex-route.cmd login work
.\open-tui.cmd
```

登录使用官方 Windows CLI。已有原生 CLI 时自动复用，也可将 `SCHEDULEURM_CODEX_EXE` 设为可信的 `codex.exe` 绝对路径。
缺少 CLI 时，首次登录会从 npm 官方仓库下载 Windows x64 版 0.177.3 并验证 SHA-512，约下载 158 MiB，安装时预留 650 MiB。
普通调度和启动面板不会下载 CLI。登录和查询额度需要联网。未登录时面板隐藏。

在另一个终端，使用同一安装目录里的 `codex-route.cmd` 发起任务。例如

```powershell
.\codex-route.cmd list
.\codex-route.cmd exec "请总结本项目的 README"
.\codex-route.cmd --batch exec "请检查本项目的文档链接"
```

- 每条命令启动一次调用。普通模式最多 8 路，超出的调用等空位。按 `g` 或点击账号切换新调用的优先账号，`G` 切回 AUTO。额度不足时可回退到可用账号。无法确认任何账号的额度时，新调用会退出并提示检查登录。
- 多次使用不同别名登录即可添加账号。`--batch exec` 在按别名排列的前 3 个账号间分配任务，每个账号最多 8 路，与普通调用合计不超过每号 8 路。批量池独立选号，面板将它标为“独立”。
- 在跑任务不迁移。运行 `.\codex-route.cmd resume <会话UUID>` 或 `fork <会话UUID>` 时按本机会话记录选择原账号。多个账号都有会话时请显式传入 UUID。
- 运行 `.\codex-route.cmd logout work` 可退出空闲账号。原生账号目录为安装目录下的 `state\codex-accounts`，可用 `SCHEDULEURM_CODEX_ACCOUNTS_ROOT` 指定其他私有目录。请勿分享该目录。升级保留本机账号和队列。
- 面板只管理通过本启动器发起的调用。已有的 `codex`、Desktop 和 WSL 会话继续使用各自配置。若以前配置过其他路由器，可在当前 PowerShell 运行 `Remove-Item Env:SCHEDULEURM_CODEX_ROUTER_PY -ErrorAction SilentlyContinue` 后重新打开界面，启用原生模式。

### 连接已有的 WSL 账号池（可选）

已在 WSL 使用账号路由器的用户，可以在 Windows 安装目录打开 PowerShell，按实际情况改好发行版名称和受信任的路由器路径后启动。

```powershell
$env:SCHEDULEURM_CODEX_WSL_DISTRO = 'Ubuntu'
$env:SCHEDULEURM_CODEX_ROUTER_PY = '/home/user/tools/codex_account_router.py'
.\open-tui.cmd
```

WSL 需要 Python 3.10 或更新版本，使用发行版的默认用户。省略第一行会选用默认发行版。
如果 CLI 使用自定义账号目录，请把 `SCHEDULEURM_CODEX_WSL_ACCOUNTS_ROOT` 设为同一 Linux 绝对路径。
这个模式仅控制该 WSL 路由器管理的 CLI。要使用 Windows 原生启动器，请先切回本机模式。

点击账号或按 `g` 轮换，按 `G` 恢复自动。下一次新调用优先使用手选账号，额度不足时可由路由器回退。
在跑任务、CLI 的 `resume` 和 `fork` 沿用原账号。标记为“独立”的任务由其启动程序选账号，不跟随面板切换。

## 可选 Codex / MCP 集成

在安装目录打开 PowerShell 运行下列命令，再重新打开客户端。已有同名 MCP 时，先用 `codex mcp list` 检查：

```powershell
$here = (Get-Location).Path
codex mcp add scheduleurm -- (Join-Path $here 'runtime\python.exe') -X utf8 -B (Join-Path $here 'run.py') --mcp
```

## 卸载

停止 watcher 和界面，备份所需的 `state` 目录，删除安装目录和开始菜单快捷方式；如注册过 MCP，运行 `codex mcp remove scheduleurm` 移除。

[Scheduleurm 项目](https://github.com/erzhu419/scheduleurm)（MIT）；许可证位于安装目录的 `LICENSE-Scheduleurm.txt`、`runtime\LICENSE.txt` 和 `runtime\Lib\site-packages` 下对应软件包的许可证文件。
