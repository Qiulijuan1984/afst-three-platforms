# MK-AFST 外部数据接入规范（DATA SPEC v1）

> 本文档是**湿实验/硬件团队与软件平台之间的数据交付合同**。
> 按此规范产出的数据目录，可直接用 `python -X utf8 -m mk_afst.pipeline assay --data <目录>` 一键分析出报告。

## 1. 目录结构（一个样本一个目录）

```
<sample_dir>/
├── layout.json              # 必需：微室-药物映射 + 成像参数
├── meta.json                # 可选但强烈建议：样本/菌种/金标准信息
└── images/                  # 必需：时序图像
    ├── CTRL-1/
    │   ├── t000.png         # 第 0 帧
    │   ├── t001.png
    │   └── ... t015.png     # 文件名字典序 = 时间序
    ├── FLU-0.5/
    │   └── ...
    └── MICA-0.03/
        └── ...
```

## 2. layout.json 格式

```json
{
  "chip_type": "MK-AFST-v1",
  "imaging": {
    "n_frames": 16,
    "interval_min": 15,
    "pixels_per_um": 1.2,
    "modality": "brightfield"
  },
  "chambers": [
    {"chamber_id": "CTRL-1", "drug": "control",     "conc": 0},
    {"chamber_id": "FLU-0.5", "drug": "fluconazole", "conc": 0.5},
    {"chamber_id": "MICA-0.03", "drug": "micafungin", "conc": 0.03}
  ]
}
```

字段说明：
- `chamber_id`：与 images/ 下子目录名**严格一致**；
- `drug`：`control` / `fluconazole` / `micafungin` / `amphotericin_b`（新增药物需同步扩展 `clinical/breakpoints.py`）；
- `conc`：µg/mL，对照孔固定 0；
- `n_frames` 可省略（自动按图像数推断）；`interval_min` 默认 15。

## 3. meta.json 格式（可选字段均可省略）

```json
{
  "sample_id": "PATIENT-001 或 ATCC-90028",
  "species": "C_albicans",
  "source": "positive_blood_culture | reference_strain",
  "strain": {"id": "ATCC-90028", "mechanism": null},
  "truth": {
    "mechanism": "ERG11_mut",
    "mic": {"fluconazole": 64, "micafungin": 0.03, "amphotericin_b": 0.5},
    "method": "CLSI BMD",
    "sequenced": true
  },
  "patient": {"age": 55, "sex": "M", "weight_kg": 70, "crcl": 90},
  "operator": "张三", "date": "2026-11-01"
}
```

`truth.mic` = 金标准（CLSI 肉汤微稀释）结果；有它则报告自动附一致率评估。

## 4. 图像要求

| 项目 | 要求 | 说明 |
|---|---|---|
| 模式 | 明场/相差，灰度或可转灰度 | 免标记；荧光图像暂不在此通道 |
| 格式 | PNG（推荐）/ TIFF / BMP / JPG | 当前读取器转为 8-bit 灰度；16-bit 图像请先完成可追溯的 8-bit 转换并检查对比度 |
| 尺寸 | ≥ 256×256 px，同一微室全程一致 | 微室视野不移动 |
| 分辨率 | 建议 ≥ 1.2 px/µm（念珠菌 4–6µm → ≥5px/细胞） | 低于此分割性能下降 |
| 帧数/间隔 | ≥8 帧、10–20 min 间隔（总时长 ≥2h） | 16 帧×15min 为标准配置 |
| 对焦 | 全程稳定，细胞边缘清晰 | 焦漂是分割最大敌人 |
| 每孔细胞数 | 10–40 个/视野 | 过密粘连影响单细胞追踪 |
| 必须包含 | **≥1 个无药对照孔** | 无对照无法计算抑制率 |

## 5. 交付前自检（常见坑）

- [ ] images/ 子目录名与 layout.json 的 chamber_id 完全一致（区分大小写）
- [ ] 对照孔存在且细胞正常生长（终帧/首帧 ≥1.5 倍）
- [ ] 各微室帧数一致或差异可解释
- [ ] 文件名字典序 = 时间序（推荐 `t000.png` 命名，不用 `t1.png t10.png t2.png`）
- [ ] 无病人身份信息嵌入文件名/元数据（伦理合规）

## 6. 运行分析

```bash
python -X utf8 -m mk_afst.pipeline assay --data <sample_dir> [--species C_auris]
```

输出与仿真版完全一致：`runs/<sample_id>/report.md + report.json + curves.json + qc_images/`，自动入数据湖。

## 7. 模板与 INSTR 布局骨架

本核心公开包不附带模板图像或模板导出脚本。湿实验团队可按上述目录结构准备数据，并先用少量非身份化测试图像检查接口。

INSTR 的 `/api/chip/layoutv2` 可生成可被 MK 外部布局读取器加载的 JSON 骨架；但其默认药物阶梯、32 微室、62 锚位和体积字段仍与 MK 默认 31 微室存在待确认差异。格式可读不等于科研/硬件映射已经确认。
