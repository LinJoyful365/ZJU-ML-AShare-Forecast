"""执行小组原本的神经网络训练，所有新文件都写入本实验的 retrained 子目录。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / "本地实验"
sys.path.insert(0, str(SOURCE))
import compare
import torch

if __name__ == "__main__":
    assert Path(compare.__file__).resolve() == SOURCE / "compare.py"
    compare.OUT = HERE / 'retrained'
    compare.OUT.mkdir(exist_ok=True)
    print('Python', sys.version, 'NumPy', compare.np.__version__, 'PyTorch', torch.__version__)
    compare.audit()
    compare.neural()
    compare.neural(export_only=True)
    compare.verify_candidate()
