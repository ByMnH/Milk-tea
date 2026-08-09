"""一键运行 step1 → step2 → step3"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    "step1_extract_ingredients.py",
    "step2_build_onehot_table.py",
    "step3_train_model.py",
]


def main():
    for step in STEPS:
        script = ROOT / step
        print(f"\n{'=' * 50}")
        print(f"运行 {step}")
        print('=' * 50)
        result = subprocess.run([sys.executable, str(script)], cwd=str(ROOT))
        if result.returncode != 0:
            print(f"\n[ERR] {step} 执行失败，退出码 {result.returncode}")
            sys.exit(result.returncode)

    print("\n" + "=" * 50)
    print("[OK] 全流程完成")
    print("  CLI 预测: python step4_predict.py")
    print("  前端界面: streamlit run app.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
