# `code/` 



```
code/
├── main.py                 # 训练入口：数据模块 + Trainer + 可选测试评估
├── inference.py            # 推理入口：加载 checkpoint，写 CSV
├── config.yaml             # 训练/模型相关默认 YAML（与 utils.config 解析配合）
├── requirements.txt
├── setup.py                # `pip install -e .` 安装 `valuebind` 包
├── scripts/
│   ├── check_environment.py    # 检查 torch / cuda / 可选依赖是否可用
│   └── print_model_summary.py  # 构建默认模型并打印参数量与配置摘要
├── tests/
│   ├── conftest.py           # pytest 公共 fixture（随机种子、假张量）
│   ├── test_metrics.py       # 回归指标单元测试
│   └── test_forward_shapes.py # 随机张量前向形状烟测
└── valuebind/
    ├── __init__.py
    ├── encoders/             # visual_encoder, text_encoder, numeric_encoder
    ├── fusion/               # uvrs_projection, cmrf
    ├── models/               # valuebind.py, decoder.py, model_variants.py
    ├── losses/               # vfcl.py, total_loss.py
    ├── data/                 # dataset, preprocessing, augmentation, validation
    ├── training/             # trainer.py, advanced_training.py
    ├── evaluation/           # evaluator, visualizer, benchmark, explainer, explainability
    ├── export/               # exporter.py
    ├── metrics/              # 与 nn.Module 解耦的 MAE/RMSE/Acc@10% 等
    ├── io/                   # 工程路径、checkpoint 安全加载封装
    └── utils/                # config, device_utils, logging_utils, experiment_tracking
```

## 命令速查

```text
pip install -r requirements.txt
pip install -e .
pip install pytest
pytest tests/
python scripts/check_environment.py
python scripts/print_model_summary.py
python main.py --data_dir ./data --output_dir ./outputs
python inference.py --checkpoint ./outputs/.../final_model.pt --input ./data/test.csv
```
