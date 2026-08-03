# AOI 范围规则转换工具

[English](README.md) | **简体中文**

AOI Rule Transformer 是一款面向商业卫星影像采购的 Windows 桌面软件和 Python 命令行工具，可把客户提供的点、线或面 AOI 转换成满足订购规则的多边形范围。

v3.1.0 使用“硬覆盖最小冗余”算法，不是简单添加缓冲区，也不声称获得数学意义上的全局最优解。输出写盘后还会再次进行完整质检。v3.1 会并行生成彼此独立的候选路径，但保持 v3.0 的候选集合、评估顺序和最终几何不变。

## 核心约束

默认 5 km / 25 km² 预设同时保证：

1. 输出完整覆盖原始点、线或面。
2. 多边形外环每条边都不小于 5 km。
3. 多边形最小宽度不小于 5 km。
4. 每个独立输出面不小于 25 km²。
5. 最小内角不小于 60°。
6. 至少有 4 个有效顶点，禁止三角形。
7. 无孔洞、无自相交。
8. 在全部合格候选中优先选择采购面积更小的结果。

默认启用 5 m 覆盖保险，用于避免投影和文件写盘往返产生数值漏边。它不是 5 km 缓冲区。

## 内置预设

| 预设 | 最短边 | 最小宽度 | 最小面积 |
|---|---:|---:|---:|
| 标准 5 km | 5 km | 5 km | 25 km² |
| 标准 3 km | 3 km | 3 km | 25 km² |
| 仅面积 | 不限制 | 不限制 | 300 km² |
| 扩展规则 | 5 km | 5 km | 50 km² |
| 扩展规则 | 8 km | 8 km | 100 km² |

也可以分别设置最短边、最小宽度、最小面积、最小内角、覆盖保险、融合距离和搜索强度。最短边或最小宽度填 `0` 表示不限制该项。

## 支持格式

输入支持：

- 点、线、面 Shapefile；
- 点、线、面 GeoJSON；
- 点、线、面 KML。

输出支持多边形 Shapefile 和 GeoJSON。点、线输入会自动转换为覆盖面。相交或邻近范围只有在融合后能减少采购总面积时才会被合并。

## 下载和使用

- [下载 Windows EXE](release/矢量范围规则修改工具3.1.0.exe)
- [SHA-256 校验值](release/SHA256.txt)

打包后的 EXE 不需要安装 Python。

1. 选择输入矢量。
2. 选择预设，或者填写自定义规则。
3. 选择另存为新文件，或者使用带自动备份的覆盖模式。
4. 点击“开始处理”。

顶部醒目进度条会显示读取、单面优化、经济融合、写盘、逐面质检、全局覆盖复检和报告生成阶段。只有全部写盘后复检通过，进度才会到达 100%。复选框使用 Windows 原生勾号样式。

## 输出报告和字段

启用报告后会生成：

- `*_质检报告.csv`：逐面质检表；
- `*_质检报告.json`：规则、覆盖、耗时和算法路径；
- `*_覆盖效果.png`：整体覆盖效果；
- `*_覆盖效果_分面.png`：逐面覆盖效果。

可选的 `MC_*` 字段：

| 字段 | 含义 |
|---|---|
| `MC_AREA` | 输出面积 km² |
| `MC_ADDED` | 新增采购面积 km² |
| `MC_EDGE` | 最短边 km |
| `MC_WIDTH` | 最小宽度 km |
| `MC_ANGLE` | 最小内角 ° |
| `MC_VERT` | 顶点数 |
| `MC_SRCS` | 来源分片编号 |
| `MC_METHOD` | 最终候选算法路径 |

## 从源码运行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\run_vector_tool.py
```

无界面处理示例：

```powershell
.\.venv\Scripts\python.exe .\run_vector_tool.py --headless `
  --input input.shp --output output.shp `
  --preset 5km-25km2 --progress

.\.venv\Scripts\python.exe .\run_vector_tool.py --headless `
  --input input.kml --output output.shp `
  --preset 300km2 --progress
```

## 验证情况

v3.1.0 已通过 37 项自动测试，包括：

- 点 KML 和线 GeoJSON 转多边形；
- 写盘后完整空间覆盖；
- 5 km/25 km²、3 km/25 km²规则；
- 仅 300 km² 且无隐藏边长、宽度约束；
- 无三角形、孔洞和自相交；
- 覆盖 Shapefile 时自动完整备份；
- 只有质检成功后进度才到达 100%。

三套主要预设在真实业务多边形抽样上均得到 0 未覆盖面积。详细判定逻辑见[后端算法说明](docs/ALGORITHM.zh-CN.md)。

在 6 个分片的基准数据上，v3.1 与 v3.0 输出的 SHP 节点坐标、属性和质检指标逐项完全一致；记录到的 5 km、3 km 规则耗时约缩短 28%～41%。实际速度会随 CPU 负载和磁盘状态波动。测量值和一致性检查见[性能对比报告](docs/PERFORMANCE_v3.1.0.zh-CN.md)。

## 仓库结构

```text
src/vector_rule_tool/          GUI、CLI、矢量读写和处理入口
scripts/procurement_aoi_min_cover.py
                               约束几何搜索算法
tests/                         自动测试
release/                       Windows EXE 和校验值
build.ps1                      PyInstaller 构建脚本
```

## 构建 EXE

当前版本在 Windows 11、Python 3.14.5 下完成构建和验证：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
```

构建脚本会先运行全部测试，再打包单文件 EXE，随后启动打包后的程序进行自检，最后生成 SHA-256 清单。

## 算法边界

算法会确定性地搜索候选并严格验证最终结果，但带多项约束的最小面积多边形属于非凸组合优化问题，因此项目不声称证明了全局最优。深度搜索只增加候选，不会放宽任何硬性规则。
