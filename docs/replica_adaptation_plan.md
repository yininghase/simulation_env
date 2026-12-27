# Replica 场景适配计划

## 结论与检查范围

2026-12-27 对 `/mnt/data/yuheng/sample_dataset/simulation_assets/environments/Replica/` 进行了只读检查。18 个场景均具备转换输入。当前完成了文件、头部、语义类别和分块面索引检查，尚未完成全量纹理解码、落点验证或渲染。不能据此承诺每个房间都适合同时放置四台机器人。

| 场景 | 数量 | 检查结果与优先事项 |
|---|---:|---|
| hotel_0 | 1 | 约 110 万原始面，2 个 floor 实例。优先验证酒店任务和室内光照 |
| office_0 至 office_4 | 5 | office_1 约 42 万面，适合快速验证。office_2 至 office_4 有 window 标注 |
| room_0 至 room_2 | 3 | 均有 window 标注。优先用 room_1 核对窗户透光与多机器人间距 |
| apartment_0 至 apartment_2 | 3 | apartment_0 约 456 万面，31 个纹理分块。验证大场景分区、内存和多块地面 |
| frl_apartment_0 至 frl_apartment_5 | 6 | 均无 window 类标注，frl_apartment_1 缺少 glass.sur。需逐场景检查窗面和室内光源 |

各场景均有 mesh.ply、habitat/mesh_semantic.ply、info_semantic.json、mesh_semantic.navmesh、sorted_faces.bin 和 textures/parameters.json。18 份 sorted_faces.bin 中的面号均恰好覆盖对应原始网格一次，分块数与 HDR 文件数一致，tileSize 均为 16。纹理文件合计约 38.45 GiB。语义标注中的 floor 只用作候选区域，不能直接保证可站立。加载时显式读取 info_semantic.json，不能依赖缺失的 info_semantic.txt。

## 目标目录与隔离

保留 Replica 原始目录。建议在同级新建 `replica_glb/`，使用独立 index.json 和 `replica_<原名>` 场景 ID。每个目录包含同名 GLB、资产描述 JSON、scene.json、floor.json、fixed_lights.json、sampling_ranges.json 和转换报告。studio.json 仅在需要平台模板时生成，记录本地推导来源。原有 internal_env 的索引顺序、训练数据和任务断点保持不变。

1. 在 simulation/paths.py 增加场景库选择。统一处理场景路径、公共灯光与环境贴图。移除 scripts/cycles.py 中对四个旧场景的硬编码依赖，按需载入模板。
2. 将 scripts/batch32.py 和 scripts/intrinsics.py 的输出根目录、工作目录及断点按库隔离。试渲染写入 `tmp/replica_pilot/`，不得复用原 robot/ 的 metadata 或 tmp/robot32 断点。

## 转换与验收顺序

### P0　几何与语义

- 先转换 office_1、hotel_0 和 room_1。在本地临时目录逐场景处理。检查单位、重力轴、法线、包围盒和面绕序。将源 Z 向上坐标写成 GLB 的 Y 向上坐标，保证经过仓库 Y_UP_TO_Z 后还原，记录变换及逆变换。
- 按 PLY 的实际面顶点数读取，保留原面编号与角点顺序，三角化后映射回原面。验证渲染网格与语义网格的顶点和面序，若不一致则按空间位置和面匹配转移标签，拒绝低置信度地面。
- 分开组织地板、桌子、床、墙体、窗和其他家具，保留物体 ID 与网格对照。环境对象统一输出背景标签 0。用同一个 GLB 检查 Open3D 和 Cycles 中墙角、门窗、家具等标志位置。

### P0　纹理与光照

- 先核对单块 HDR 的实际像素编码、行列排列和颜色空间。按 sorted_faces.bin 将逐面纹理重排为分块 UV 图集，先映射四角再三角化，处理边缘填充和不同图集之间的接缝。避免把超大场景打成单一贴图。检查文字方向、门框边缘、地板拼缝和不同曝光下的亮度。
- 当前 simulation/assets.py 对 COLOR_0 只取首个颜色且优先于纹理。正式导出使用带 TEXCOORD_0 的材质并移除冲突的 COLOR_0，必要时扩展读取器。顶点色预览不能代替正式纹理验收。
- 原配置使用 flat 和 no_lights。先保留扫描外观作为基线，再测试低强度补光、机器人接触阴影和带窗日光，避免重复照亮已有阴影。无可靠窗面时关闭窗光，不默认开虚拟窗。固定灯位与几何编号按场景生成。

### P1　落地与多机器人采样

- 将导航网格转换到与 GLB 一致的坐标系，只用于产生候选站位。以语义地板和连通区域拟合局部平面，分别处理台阶、坡面和多房间，避免把不同高度的地面强行拟合到同一平面。
- 保留底盘九点与轮脚接触检测、地面网格白名单、2 毫米接触容差和三角面碰撞检查。拒绝桌面、床面、柜顶、悬空和穿插。扫描噪声过大时标记不可用区域，记录失败原因。
- 保持现有 10 个基础型号、9 个可用 Ego 型号、MZ2501 独立腰部升降和头部相机随动。分别测试 Ego 加 1、2、3 台 Other，统计各组合成功率。空间不足的房间单列容量，不放宽落地或遮挡约束。

### P1　试渲染与扩展

- 三个试点各计划 6 帧，三种机器人数量各 2 帧。若容量不足则如实报告。使用 1920×1200、32 次自适应采样、6 次反弹、OIDN 和相同的鱼眼投影。输出 images、masks、calibration/intrinsic.json 和逐帧元数据。
- 每实例可见面积至少 4000 像素，Open3D 与 Cycles 独立标签 IoU 至少 0.99。对照图检查贴图、光照、接地、遮挡和 Mask 边缘。记录峰值内存、显存、每帧耗时与重试率。
- 试点通过后，先用 apartment_0 验证最大场景的资源占用，再处理剩余 14 个场景。最终给出逐场景的可用状态、机器人容量、已知问题和预览。只有通过验收的场景进入后续批量生成清单。

## 执行记录

18 个场景的适配、试渲染和限制见[验收报告](replica_results.md)。本轮仅做小样验证。
