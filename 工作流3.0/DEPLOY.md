# 公网链接部署指南

## 方案 A：临时公网链接（立即可用）

适合课堂演示、快速分享给同学。**你的电脑必须保持开机**，且 Streamlit 和隧道都在运行。

### 一键启动

双击 `start_public.bat`，会：
1. 启动 Streamlit（8501 端口）
2. 自动生成公网链接（形如 `https://xxx.loca.lt`）

把终端里显示的链接复制发给任何人即可。

### 访客首次打开可能看到

localtunnel 有时会弹出「Tunnel Password」页面，密码是你电脑的**公网 IP**。
可在 https://ifconfig.me 查看，或在启动隧道的终端里看到提示。

---

## 方案 B：永久公网链接（推荐）

部署到 **Streamlit Community Cloud**，获得固定链接，如：

`https://milktea-maker.streamlit.app`

**电脑关机也能访问**，适合长期分享。

### 步骤（约 10 分钟）

1. 注册 GitHub：https://github.com/signup
2. 新建仓库（如 `milktea-app`），设为 **Public**
3. 上传 `工作流3.0` 文件夹内所有文件（或 git push）
4. 打开 https://share.streamlit.io 并用 GitHub 登录
5. 点击 **New app**：
   - Repository：选你的仓库
   - Branch：`main`
   - Main file path：`app.py`
6. 点击 **Deploy**，等待 2–5 分钟
7. 复制页面上的 `https://xxx.streamlit.app` 链接

### 仓库需包含的关键文件

- `app.py`
- `requirements.txt`
- `config.py`、`catalog.py`、`features.py`、`drag_cup_component.py`
- `components/drag_cup/index.html`
- `data/` 目录（模型 + products.csv）

---

## 对比

| | 临时链接 (localtunnel) | 永久链接 (Streamlit Cloud) |
|---|---|---|
| 电脑关机后 | ❌ 不可用 | ✅ 可用 |
| 链接固定 | ❌ 每次可能变 | ✅ 固定 |
| 设置难度 | 低 | 中（需 GitHub） |
