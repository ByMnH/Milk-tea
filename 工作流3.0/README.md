# 奶茶销量预测工作流 3.0

基于第七次课需求升级，在 2.0 基础上新增：

- Step1：单配料样本自动补「水」基底 / 剔除无效样本
- Step2：同配料+同价格 → 月销量取平均（消除标签冲突）
- Step3：LightGBM + 随机森林对比，自动生成 `docs/模型对比报告.md`
- Step4 / app：完整衍生特征（配料数量、是否有珍珠/水果、价格_log）
- Streamlit 前端：价格-销量曲线 + 分类配料选择

## 目录结构

```
工作流3.0/
├── config.py
├── features.py          # 公共特征构造
├── step1_extract_ingredients.py
├── step2_build_onehot_table.py
├── step3_train_model.py
├── step4_predict.py
├── app.py               # Streamlit 前端
├── run_all.py           # 一键跑 step1-3
├── test.py
└── docs/
    ├── 模型对比报告.md   # step3 自动生成
    └── 问题解决记录.md
```

## 数据目录（桌面）

| 目录 | 用途 |
|------|------|
| `配料提取处理站/` | 放入原始 Excel（如 products_export_*.xlsx） |
| `奶茶数据仓库/` | 中间产物、模型、特征表 |

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 将原始 Excel 放入 Desktop/配料提取处理站/

# 3. 一键训练
python run_all.py

# 4. 命令行预测
python step4_predict.py

# 5. 启动拖拽制作台前端
streamlit run app.py
# 或双击 start_app.bat（局域网可访问）
```

## 配置项（config.py）

- `SINGLE_INGREDIENT_POLICY`: `"fill_water"` 或 `"drop"`
- `MODEL_MODE`: `"lgb"` / `"rf"` / `"both"`
