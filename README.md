# 机器人鱼眼渲染与实例分割

基于参考目录中的 render_pilot.py、sampling_ranges.json 和 ego_calibration/camera.json。使用 Open3D 0.19 的 CPU RaycastingScene 读取射线的最近命中，颜色与实例 ID 共享相机投影和深度顺序。原始 GLB 资产保留在外部。

详见[仿真优化计划与资产清单](docs/simulation_optimization_plan.md)。下文的 environments/ 和 robots/ 均相对于 SIM_ASSETS。平台同步会更新共享资产，已有完整资产时可跳过同步。

## 运行

在 Linux 工程根目录使用 Python 3.12。本机已验证 /root/miniconda3/envs/yolo/bin/python 可用。其他环境先运行 python -m pip install -r requirements.txt。

```bash
export SIM_ASSETS=/mnt/data/yuheng/sample_dataset/simulation_assets
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
PY=/root/miniconda3/envs/yolo/bin/python
"$PY" -m scripts.generate --count 12 --seed 42 --workers 4 --output outputs/poses/robot
"$PY" -m scripts.verify --count 12 --output outputs/poses/robot --preview outputs/poses/preview
"$PY" -m unittest discover -s tests
```

--count 表示每个场景的总帧数。可用 --scene room_714 单独生成场景。默认单进程，--workers 控制同一场景并行帧数。每个进程加载独立的场景和加速结构。相同种子和配置下重新运行会跳过已有记录且图像、真值齐全的帧。变更配置或种子时使用新输出路径。每个场景应只启动一个生成命令。校验脚本要求四个场景均达到指定帧数。

## 文件与标签

- <scene>/images/000000.jpg 为 1920×1200 RGB 鱼眼图。
- <scene>/masks/000000.png 为相同尺寸的 8 位单通道标签。背景及无效区域为 0，Ego 固定为 1，其他机器人分别为 2、3、4。编号只在单帧内区分实例。训练时按原始数值读取，缩放使用最近邻插值。
- metadata/<scene>.jsonl 按帧记录随机种子、模型、关节角、相机、世界位姿、光照与可见像素数。位置使用米，关节角使用弧度。
- 预览图从左到右展示原图、叠加图、彩色实例图。青绿色表示 Ego，橙色、蓝色和粉色表示其他机器人。summary.jpg 选取每个场景的第 3 帧。

## 采样及限制

每三帧依次生成 1、2、3 台 Other。Ego 在两个型号之间轮换，所有机器人共享各场景的候选落脚点，其他型号随机采样。沿用参考工程的头壳排除规则、MZ2501 候选外参和 MZ2603 虚拟安装位置。相机采用 head_camera4 OMNI RADTAN6。场景配置位于 `environments/internal_env/<scene>/scene.json`。

按房间 floor.json 指定的地面网格和实测几何平面检查支撑，覆盖底盘九点与轮脚接触区域，容差 2 毫米，中心间距至少 0.80 米。机器人与环境、机器人之间做抽样顶点距离检查，不能保证全部三角形无交叉。允许部分遮挡，每个实例至少有 4000 个可见像素。每帧至多尝试 30 组模型和姿态，失败时报错并保留已有输出。

## 固定灯位与在线模板试渲染

先按上文生成 outputs/poses/robot。下列命令在本机使用 H20、驱动 570.133.20 和 Blender 4.5.6 LTS。Blender 5.3.1 在当前驱动上无法启用 OptiX。scripts/gpu45.sh 使用临时安装目录，清理临时文件后需要重新安装。首次加载内核可能耗时数分钟。强制 OPTIX 会在设备不可用时退出。使用 CPU 时可将两条 gpu45.sh 批处理命令分别替换为 CYCLES_DEVICE=CPU bash scripts/fixed_batch.sh matched 和 CYCLES_DEVICE=CPU bash scripts/fixed_batch.sh studio。

```bash
PY=/root/miniconda3/envs/yolo/bin/python
BL=/root/miniconda3/envs/gripper_blender53/bin/python
/root/miniconda3/envs/nn-visual-geometry/bin/python3.11 -m pip install --target /tmp/sim_bpy45 --no-deps bpy==4.5.6
"$PY" -m scripts.sync_studio
"$PY" -m scripts.studio_samples
"$BL" -m scripts.check_meshes
bash scripts/render_comparison.sh
CYCLES_DEVICE=CPU bash scripts/fixed_batch.sh test
bash scripts/gpu45.sh matched
bash scripts/gpu45.sh studio
"$PY" -m scripts.compare_renderers --source outputs/poses/robot --output outputs/fixed --count 3
"$PY" -m scripts.compare_renderers --source outputs/online/source --output outputs/online --count 2
"$PY" -m scripts.assemble
"$PY" -m scripts.verify --count 5 --output outputs/optimized/robot --preview outputs/optimized/masks
"$PY" -m scripts.quality
```

每个场景 000000 到 000002 为原始随机位姿对照，000003 为模板姿态，000004 为平台轨迹采样。outputs/optimized/comparison.jpg 前三列使用同一位姿，依次展示早期 Cycles、固定灯位和相机处理，第四列独立展示 V2.0 样本。outputs/optimized/metrics.json 按 robots/MZ2501_V1.2/ego_calibration/isp_reference.json 的顺序记录曝光与残差分位数。相机处理使用中心亮度中位数和 P95 调节曝光及高光，保留黑位与相机投影。

`environments/internal_env/<scene>/fixed_lights.json` 给出世界坐标灯位、窗面、太阳方向与曝光。室内使用顶灯和床头灯，外部使用 city.exr 环境光、太阳和窗边面光源。两间 floor25 修改原窗材质，room_714 保留隔断并模拟窗边透光，shanghai_2105 在墙面创建虚拟窗。材质使用原贴图和估算的微凹凸，灯位与功率未经现场标定。outputs/fixed_test/lighting.jpg 各列依次为太阳与环境光、叠加窗边面光源、仅室内灯、全部开启。诊断图为 CPU 480×300，每场景共用位姿与曝光。

复核通过后用 python -m scripts.publish 复制到 /mnt/data/yuheng/sample_dataset/synthetic_data/robot。若同名文件内容不一致则停止，复制后逐文件比对。

## Ego 头部视角

新版默认输出至 outputs/poses/robot，保留 outputs/synthetic/robot 下原有的固定视角样本。视角预览见 outputs/poses/preview/head_views.jpg，同一行使用相同场景与 Ego 型号。场景中的机器人位置和姿态也会变化。

头部相对零位的偏航角在 MZ2501 的 ±35.75°、MZ2603 的 ±53.25° 内，俯仰角在 −28° 至 +16° 内分层采样，正值分别表示左转和抬头。MZ2501 的偏航和俯仰分别对应 Head2_Joint 与 Head1_Joint，MZ2603 顺序相反。使用 GLB 关节的实际旋转中心与轴，累积头部变换后左乘零位相机外参。相机内参不变。metadata 中 head_view 记录角度，robots[0].joints_rad 记录关节弧度，T_base_C 是当前帧的外参。

## 站位和动作

每个场景的 floor_xy_m 由前两批试渲染中所有机器人成功落地的位置去重得到，按优先覆盖远处位置排序。Ego 轮换使用这些位置，加入每轴 ±8.5 厘米随机偏移。根据 Other 方位与头部偏航调整底盘朝向，重新检查支撑、间距和可见性。位置单位为米，T_W_base 前两行最后一列是世界坐标 X、Y。

simulation/actions.py 提供 10 种双臂静态姿态，包括左右前伸、左右举手、左右侧举、双臂前伸、双肘弯曲、自然下垂和一举一伸。每帧无重复抽取，给左右臂各 7 个关节增加独立扰动，并分别采样每台机器人的头部角度。metadata 中 action 为姿态名称，joints_rad 为实际关节值。单帧独立采样，不构成连续动作轨迹。头戴相机视角下自身躯干通常仍在画面下方。前一版数据保存在 outputs/multiview/robot。

## Cycles 同位姿对照

在仓库根目录执行。脚本默认使用本机的 yolo 环境做采样和图像处理，使用 gripper_blender53 环境中的 bpy 5.3.1、NumPy 和 Cycles OSL 编译器做物理渲染。可设置 SIM_PYTHON 和 BLENDER_PYTHON 指向相应解释器。

```bash
bash scripts/render_comparison.sh
/root/miniconda3/envs/gripper_blender53/bin/python -m scripts.check_meshes
/root/miniconda3/envs/yolo/bin/python -m scripts.verify --count 3 --output outputs/realism/robot --preview outputs/realism/preview/masks
```

第一条命令读取 outputs/poses/robot 每场景的 000000 至 000002，复用原图、世界位姿、关节和相机元数据。它会跳过已有 rgb.png 和 ids.npy 的渲染，修改采样、灯光或设备后请为新实验设置不同的 --work，并用 scripts.compare_renderers 的 --output 选择对应目录。单帧 GPU 试跑示例如下。

```bash
PYTHONPATH=/tmp/sim_bpy45:. /root/miniconda3/envs/nn-visual-geometry/bin/python3.11 -m scripts.cycles --device OPTIX --scene room_714 --id 000002 --samples 64 --work outputs/optix/raw
```

默认 CYCLES_DEVICE=AUTO 会在 Blender 能枚举 OptiX 设备时选择 GPU，否则使用 CPU。显式 OPTIX 在找不到设备时退出。自定义相机依赖 OSL，其他设备或 Blender 版本需要重新验证投影。

outputs/realism、outputs/fixed 和 outputs/online 均含以下结果。

- open3d 为基线。cycles 为物理渲染。robot 为 Cycles 加相机成像模拟。每份都保留原来的 images、masks、metadata 布局。
- raw 保存无损 RGB、实例编号数组和灯光记录。preview 保存四列对照，顺序为 Open3D、Cycles、Cycles 加 ISP、可见实例标签。
- alignment.json 记录 Open3D 与 Cycles 各实例的 IoU 和不同标签像素数。Cycles 独立渲染 Object Index，通过无压缩多层 EXR 读取，校验标签后转为单通道 PNG。ISP 不改变相机几何，沿用 Cycles 真值。
- mesh_audit.json 报告机器人与场景、机器人之间、同一机器人的左右臂之间的三角面相交。排除底盘局部支撑平面 0.5 毫米内的地面接触。不覆盖同侧链条自碰撞、包容关系和动作全过程。

simulation/omni.osl 直接对像素反解 OMNI RADTAN6，无效区域与原相机射线表一致。Cycles 最多 64 次自适应采样，最大 6 次反弹，采用 OIDN 去噪和 AgX。environments/internal_env/lighting.json 提供六套相对机器人群中心的面光源配置，灯位为模拟值。PBR 以原模型颜色估计材质，保留房间原始贴图。光源与材质均未做实物测量。

scripts.profile_camera 从本地 730_hotel 的 5 段 head_camera4 影像中各取 6 帧，记录中心亮度和平坦区域高频残差的分位数，结果见 robots/MZ2501_V1.2/ego_calibration/isp_reference.json。simulation/isp.py 据此调节亮度和噪声，并加入轻度色偏、暗角、光学和运动模糊、JPEG 压缩。这是色调映射后的图像近似，未进行传感器 RAW 标定。

## Sim Studio

scripts.sync_studio 通过内网平台的临时会话核对四个场景的对象描述，将匹配的 MZ2501_V2.0 和 demo-v5-arms 及模型配置写入共享资产库的 robots/MZ2501_V2.0/。后续渲染可离线运行。`environments/internal_env/<scene>/studio.json` 沿用参考工程 rooms-20261221-v1 的站位范围。Ego 使用零关节姿态，站位不满足支撑或间距条件时使用备用范围，见 studio_template.fallback_ego。MZ2501_V1.1 的预设按平台肩腕方向及模型关节限位求解。MZ2501_V2.0 使用平台提供的 30 fps、90 帧双臂抬升合成测试轨迹，四个房间依次取第 0、29、59、89 帧。仅检查采样帧的相交，未验证连续动作和抓取。

## 早期环境光基线

以每场景 000000 号样本为例，保持相机和曝光一致，在 480×300 分辨率下比较仅开启世界环境光和仅开启两盏面光源的结果。outputs/light_test/measurements.json 给出实际灯位、功率、色彩、全图 8 位亮度中位数与 P95。低分辨率诊断不作为训练样本。原始 GLB 没有内置灯光或自发光材质，世界光几乎无法进入这些房间。daylight 是面光源模拟的光照名称。

```bash
for mode in world areas; do
  for scene in room_714 shanghai_2105 floor25_160430 floor25_160834; do
    /root/miniconda3/envs/gripper_blender53/bin/python -m scripts.cycles --scene "$scene" --scale 25 --samples 6 --lighting "$mode" --work "outputs/light_test/$mode"
  done
done
python3 -m scripts.light_report
```

## 单独同步机器人

在能访问内网 Atlas 的环境运行 `python -m scripts.sync_robots`，只补充缺少的机器人 GLB 和同名 JSON，保留现有资产。版本冲突会报错。该命令不更新场景、相机标定或动作轨迹。

基础型号保存在 `robots/<model>/`，配置变体保存在 `robots/<model>/configurations/<configurationId>/`。例如 `Asset("MZ2501_V1.2", configuration="MZ2501@V1.2")` 加载对应配置的网格。平台的锁定关节、初始值及参考标记保留在 JSON 中。通过 `scripts.generate --all-models` 启用 10 个基础型号，保留原默认范围以复现历史数据。详见[归档清单](docs/sim_asset_audit.md)。

## 十型号与采样次数对照

使用 `--all-models` 时，9 个带头部关节的型号轮换作为 Ego，所有 10 个基础型号均可作为 Other。MZ2501_V0.5 没有头部关节，仅作 Other。MZ2602 使用独立关节名，保持双腿零位。相机共用 head_camera4 内参，MZ2501_V1.2 使用候选外参，其余采用虚拟安装。未验证实机标定和动态平衡。

以下流程只写入 tmp/spp_compare。先用常规环境执行 python -m scripts.spp_inputs，再用 Blender Python 执行 python -m scripts.spp_audit。检查通过后执行 bash scripts/spp_render.sh，最后用常规环境执行 python -m scripts.spp_report。打开 index.html 滑动比较，或查看 raw_crops.png 与 robot_crops.png。32 和 64 均为自适应采样上限。metrics.json 的时间取自 Blender 输出，包含保存时间，未计入启动、几何准备和后处理。两图的平均绝对差异不代表相对于实拍的误差。

## 32 次采样批处理

本批输出到 `/mnt/data/yuheng/sample_dataset/synthetic_data/robot/`。每个场景 1000 张，编号 000000 至 000999，覆盖同名试渲染。每个场景下的 calibration/intrinsic.json 按 hotel_730 的通道结构记录实际使用的 head_camera4 内参。source_dir_name 指向 images。undistortion 仅描述可选的去畸变参数，实际 JPG 与 Mask 都保留鱼眼几何。

地面配置保存在 `environments/internal_env/<scene>/floor.json`。世界坐标下的地面高度取 a×x + b×y + c，每个采样点从上向下首次命中都必须属于指定地面网格。已按场景位姿拟合坡面，修改房间或位姿后须重新校验。每个实例的 floor_check 记录命中网格、采样点数和最大离地偏差。

本机用 `python3 -m scripts.intrinsics` 校验内参，使用 `bash scripts/launch32.sh` 启动或断点续跑。该命令需要可用的 H20、/tmp/sim_bpy45 及目标目录写权限。运行中请勿清除 tmp/robot32。progress.json 记录已回读校验的数量，job.log 为运行日志，records/ 为逐帧断点。新场景前 5 帧逐帧更新 metadata，之后每 20 帧及场景结束时汇总。图像和 Mask 通过逐帧检查后发布。同一张 H20 默认使用两个常驻渲染进程，CPU 并行预取并独立投射射线核对实例标签，每个工作进程每 80 帧重启释放资源。完整校验可使用 scripts.verify 的 --count 1000，预览每个场景最多展示前 24 帧。

## 随机腰部升降

十型号采样模式和 32 次采样批处理为每个 MZ2501 实例独立采样 `Waist1_Joint`。0–5、5–15、15–25、25–30 厘米四段的抽样概率依次为 25%、30%、30%、15%，每段内均匀采样。遮挡与碰撞筛选会影响最终分布。同帧不同机器人按实例编号分别设定随机种子。图像为静态姿态样本。

每个实例的 `waist_lift_m` 使用米，`joints_rad` 仅存旋转关节。通过 `Asset.from_record(r)` 重建姿态，旧记录未保存升降值时按零位加载。移动关节沿底盘局部 Z 轴带动上身，头部相机随动，轮子和底盘保持接地。MZ2602 与 MZ2603 保持原有腰部姿态。相机内参保持一致，逐帧外参见 `T_base_C` 和 `T_W_C`。

## 批处理加速与复测

启动器默认设置 `ROBOT_GPU_WORKERS=2`。需要单进程时可在启动前设置为 1。任务按帧分配给空闲进程，因此文件可能乱序出现。完成数以 `tmp/robot32/progress.json` 为准，不要用最大图片编号推断进度。

- CPU 生成下一帧位姿、执行地面与碰撞检查，并生成独立的 Open3D 真值。每个渲染进程复用房间、材质、机器人拓扑和焊接索引，按姿态更新顶点与变换。同型号机器人按同帧出现顺序使用不同网格，避免关节和标签相互覆盖。
- 每帧使用独立临时目录，优先使用 /dev/shm，空间不足时使用本地工作目录。后处理线程直接读取 32 位 EXR 实例通道，跳过中间 ids.npy。无损 RGB 沿用 AgX 和 OIDN。工作线程在后台完成 ISP、编码、OSS 写入和逐文件回读，成功后才写入断点。
- 在本批次单独测速时，使用 yolo 环境执行 `python -m scripts.bench32`。该脚本依赖 floor25_160430 已完成的 000001、000002、000010、000011 四组本地记录及原图。测速期间避免其他任务占用同一 GPU。输出位于 `tmp/robot32/speed/results.json`，时间仅计渲染请求至中间文件就绪，排除初始预热、真值提取与最终写盘。双进程每张耗时按总时长除以帧数计算。

### Replica 正式批次

使用 `bash scripts/launch_replica32.sh` 启动或续跑已发布的 18 个 Replica 场景，每场景 1000 帧。脚本显式启用 `SIM_REPLICA_BATCH=1` 并选择 `replica_glb`，默认使用 2 个 GPU 工作进程。只有设置该开关后才允许在 Replica 库上运行生产入口。原库的 `scripts/launch32.sh` 和试渲染目录保持独立。

结果写入 `/mnt/data/yuheng/sample_dataset/synthetic_data/robot/replica_<场景名>/` 的 `images/`、`masks/` 和 `calibration/intrinsic.json`。帧记录汇总到同一 robot 根目录的 `metadata/replica_<场景名>.jsonl`。每帧通过落地、碰撞、标签对齐检查和共享目录回读后才保存断点。重试时保持机器人数量，实际采样编号记录为 `sample_idx`。

查看 `tmp/replica32/progress.json` 和 `tmp/replica32/job.log` 跟踪状态。保留 `tmp/replica32/records/` 以便续跑。后台可用 `tmux new-session -d -s replica32 'bash scripts/launch_replica32.sh'`，任务已在运行时无需重复执行。
