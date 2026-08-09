@echo off
chcp 65001 >nul
echo 正在启动奶茶制作台...
start "Streamlit" cmd /k "cd /d %~dp0 && python -m streamlit run app.py --server.port 8501 --server.headless true"
timeout /t 5 /nobreak >nul
echo.
echo 正在创建公网链接（需保持本窗口开启）...
echo 链接生成后，复制发给任何人即可打开
echo.
npx --yes localtunnel --port 8501
