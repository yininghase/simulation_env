# 机器人仿真优化计划

## 当前基线

2026-12-26 的试渲染覆盖 4 个房间、20 组图像与真值、52 个机器人实例。每个房间有 3 组随机站位对照、1 组平台方向预设和 1 组平台合成轨迹采样。随机组改变 Ego 头部视角和关节姿态，模板组保留零关节 Ego。每帧有 1 至 3 台 Other。

已验证 H20 上的 Blender 4.5.6 LTS、Cycles OptiX 与鱼眼投影。固定灯位、太阳、HDRI、窗边面光源、材质微凹凸和相机后处理均已接入。上海场景使用虚拟窗。当前碰撞检查覆盖静态采样帧中的环境、机器人之间和左右臂之间的三角面相交。

- Cycles 与 Open3D 的可见实例掩码平均 IoU 为 99.9984%。该数值衡量投影与可见性的一致性，不能证明场景逼真。
- 20 帧中心区域亮度 P95 的中位数从 189 降至 143。30 帧实拍参考为 143.5。对照还需检查不同房间的亮度分布和局部阴影。
- 当前结果见 [同位姿对比](../outputs/optimized/comparison.jpg)、[分光源对比](../outputs/fixed_test/lighting.jpg)、[掩码叠加](../outputs/optimized/masks/summary.jpg) 和 [统计报告](../outputs/optimized/metrics.json)。

## 下一轮工作

| 优先级 | 方向 | 实施内容 | 验收方式 |
|---|---|---|---|
| P0 | 场景材质 | 逐房间检查床品、木地板、墙面及金属件。优先替换近景低清贴图，补齐法线与粗糙度，按实物尺寸设置纹理比例 | 固定相机和光源，对照实拍裁剪图检查纹理尺度、重复、接缝和高光 |
| P0 | 光照标定 | 采集窗边、床头、暗角的实拍参照，记录灯具位置、色温、照度及曝光。单独核对上海虚拟窗 | 分别渲染天空、日光、室内灯、混合光。逐房间比较亮度分位数、过曝面积与阴影方向 |
| P1 | 室内多样性 | 为床品、窗帘和桌面物品建立可复现的变体，记录资产版本、摆放位置与随机种子 | 检查支撑、穿插和遮挡。核对新增物体遮挡处的机器人标签 |
| P1 | 动作与交互 | 引入匹配型号的实录轨迹，核对关节映射、时间戳与夹爪状态，再增加抓取和放置 | 连续检查关节限位、自碰撞、物体接触和动作连贯性，区分实录与合成来源 |
| P1 | 相机成像 | 按设备和曝光条件采集标定数据，拟合暗角、色彩、噪声和运动模糊 | 用独立实拍片段比较中心与边缘亮度、平坦区域残差及运动边缘，复核几何对齐 |
| P2 | 批量生成 | 固化资产版本和种子，按房间、视角、实例数与遮挡程度分层采样，验证断点续跑 | 汇总覆盖率、失败率、速度及存储开销。按场景或轨迹划分训练与验证集，避免相邻帧泄漏 |

先以原有 12 个随机位姿分别验证材质和光照，再加入物品变体。每次对照只改变一个因素，保存原始渲染、相机处理结果和相同帧的可见实例掩码。扩量前复查实拍验证集上的分割表现。

## 资产与数据位置

共享资产根目录为 `/mnt/data/yuheng/sample_dataset/simulation_assets/`。可通过 `SIM_ASSETS` 切换整个资产库，子目录关系由 [simulation/paths.py](../simulation/paths.py) 定义。

| 相对目录 | 资产及配置 |
|---|---|
| `environments/internal_env/` | index.json 保留场景顺序和公共配置，lighting.json 与 city.exr 供各房间共用 |
| `environments/internal_env/<scene>/` | `<scene>.glb`、同名资产描述 JSON、scene.json、studio.json、sampling_ranges.json、fixed_lights.json、floor.json |
| `robots/<model>/` | `<model>.glb` 与同名模型配置 JSON |
| `robots/MZ2501_V1.2/ego_calibration/` | camera.json、pose.json、source.json、isp_reference.json |
| `robots/MZ2501_V2.0/` | 配套双臂轨迹 demo-v5-arms.json |

场景目录为 `floor25_160430`、`floor25_160834`、`room_714` 和 `shanghai_2105`。机器人资产包含 10 个基础型号和 9 个配置变体。变体放在 `robots/<model>/configurations/<configurationId>/`，详见[资产核对记录](sim_asset_audit.md)。相机标定按来源归入 MZ2501_V1.2，当前渲染仍共用这套内参和成像参考。修改 index.json 的场景顺序会改变随机采样结果。

原有 `gripper/` 独立保存。渲染结果位于 `/mnt/data/yuheng/sample_dataset/synthetic_data/robot/`。每个场景分别保存 `images/<id>.jpg` 和 `masks/<id>.png`。单通道掩码中背景为 0，Ego 为 1，Other 为 2 至 4。

## 回归检查

按 [README](../README.md) 设置运行环境。修改模型、灯光或配置后使用新输出目录重新渲染，避免复用旧缓存。共享目录中的更新会影响其他使用者，实验时可将 SIM_ASSETS 指向独立版本。

1. 运行 `python -m unittest discover -s tests` 核对模型、轨迹、姿态与配置。
2. 运行 `scripts.check_meshes` 检查采样帧相交，再使用 `scripts.compare_renderers` 核对每个实例的 IoU，沿用 0.99 下限。
3. 使用 `scripts.verify` 核验图像与标签配对、相机外参及可见像素数。通过 `scripts.quality` 比较成像统计，并人工检查同位姿对照图。
