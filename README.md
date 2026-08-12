# Bearing Random Forest Diagnosis

基于 Paderborn 轴承数据和边缘感知特征的随机森林三分类研究仓库。

当前研究目标：

- `healthy`
- `outer_ring_damage`
- `inner_ring_damage`

## 当前状态

第一轮使用单个 50 ms 感知包的 27 维特征进行整根轴承隔离四折验证。最佳方案为
“真实轴承 + 全部 27 维特征”，窗口级 Macro-F1 为 `0.5694`，未达到预设部署门槛
`0.90`，因此没有开启锁定测试集，也没有生成可部署模型。

失败结果是本仓库的研究基线，不应表述为部署就绪模型。下一轮计划与边缘侧的 20 包窗口
保持一致，比较“20 次包级预测汇总”和“20 包特征聚合后的 1 秒窗口模型”。

## 仓库结构

```text
cloud_edge_project/
  edge_service/src/edge_perception/       # 50 ms 感知特征提取
  sender_module/sender/                   # MAT读取与传感包构造的最小依赖
  model_training/bearing_random_forest/   # 提取、训练、评估和测试代码
data/
  manifests/                              # 轴承分组与四折清单
docs/design/                              # 第一轮设计记录
reports/                                  # 四方案交叉验证与失败分析
```

原始 MAT 数据、完整特征表、虚拟环境、缓存、完整感知 JSONL 和重复分片不进入 Git。完整
特征表包含锁定测试轴承，公开它会破坏最终测试隔离。原始数据需由协作者按 Paderborn 数据
许可自行获取，并在本地准备相同分组。

## 环境

建议使用 Python 3.10：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 运行交叉验证

运行需要一个包含 `dataset_split.csv`、`cv_folds.csv` 和对应MAT目录的数据根目录。先按训练
模块提取特征，再进行交叉验证：

```powershell
$env:BEARING_DATASET_ROOT = "D:\path\to\bearing-dataset-split"
$python = ".\.venv\Scripts\python.exe"
$package = "cloud_edge_project.model_training.bearing_random_forest"

& $python -m "$package.train" cv `
  --features ".\var\edge-faithful\features.parquet" `
  --model-dir ".\var\model" `
  --dataset-root $env:BEARING_DATASET_ROOT `
  --experiments ".\cloud_edge_project\model_training\bearing_random_forest\experiments.json"
```

请勿运行 `locked-test`。当前开发集门槛没有通过，锁定测试轴承仍需保持未使用状态。

## 测试

不依赖原始 MAT 的测试可直接运行。需要原始数据的测试会在未设置
`BEARING_DATASET_ROOT` 时自动跳过：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

完整数据测试：

```powershell
$env:BEARING_DATASET_ROOT = "D:\path\to\bearing-dataset-split"
.\.venv\Scripts\python.exe -m pytest -q
```

## 协作方式

每个人从 `main` 新建自己的功能分支，完成后通过 Pull Request 合并：

```powershell
git switch -c feature/one-second-window
git push -u origin feature/one-second-window
```
