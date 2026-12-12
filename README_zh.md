# 三平台数字孪生代码包（MK / HM / INSTR）

本仓库是论文配套的**科研仿真代码**，包含检测平台 MK、宿主模拟平台 HM 和仪器数字样机 INSTR。它不是临床诊断软件，不构成用药建议，也不代表仪器已经加工或实验验证。

## 一键复验

推荐 Python 3.13.16。先在仓库根目录创建虚拟环境，再安装 `requirements.txt` 中的精确依赖版本。

```bash
# 快速复验：MK 两个代表样本、三平台测试、三个 Web 服务及异常输入
python verify_release.py

# 完整复验：MK 全部 18 批，与随包参考报告逐字段比较（仅忽略生成时间）
python verify_release.py --full
```

所有新结果写入 `verification_output/<时间戳>`；也可使用 `--output-dir` 指定一个全新的目录。脚本不会读取历史影子结果。

## 启动三个 Web 平台

分别在三个终端执行：

```bash
cd mk_afst
python -m uvicorn --factory webapp.app:create_app --port 8000
```

```bash
cd hm_afst
python -m uvicorn webapp.app:app --port 8001
```

```bash
cd instr_afst
python -m uvicorn webapp.app:app --port 8002
```

浏览器访问 `http://127.0.0.1:8000`、`:8001`、`:8002`。接口文档位于各服务的 `/docs`。

## 命令行示例

```bash
cd mk_afst
python -m mk_afst.pipeline demo --mechanism WT --seed 42
```

```bash
cd hm_afst
python -m hm_afst.pipeline demo --mechanism WT --seed 42 --module all
python -m hm_afst.pipeline batch
```

HM 批验证当前应如实显示 `status=incomplete`：米卡芬净部分结果不可定量，不能把缺失值算作“一致”。INSTR 的布局兼容性和首末帧时序仍标记为 `pending_scientific_confirmation`。

更多说明见 `docs/REPRODUCE.md`、`docs/VALIDATION.md` 和 `docs/LIMITATIONS.md`。公开上传前必须完成许可证、署名/引用、仓库地址、DOI 和匿名化核对；模板中的占位符不能直接发布为正式信息。
