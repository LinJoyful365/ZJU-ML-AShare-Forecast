"""从白名单打包分析成果，在独立解压目录验证原始输入和缓存能否支持复算。"""
from common import *
from zipfile import ZipFile, ZIP_DEFLATED
import re, tempfile, subprocess
def main():
    includes=[SRC.parent/'train_data.npy', SRC/'compare.py', SRC/'seeds.csv', SRC/'predictions.csv',
        ROOT/'V11复现与V13实验'/'models.py', ROOT/'V14普通窗口实验'/'results'/'seeds.csv',
        ROOT/'V17分支消融实验'/'results'/'predictions.csv']
    includes += [HERE/(nm+'.py') for nm in 'common neural refine traditional explain details verify figures atlas package'.split()]
    includes += [HERE/'README.md',HERE/'模型可解释性分析.md',HERE/'output/pdf/模型可解释性分析.pdf']
    for folder,pat in [(TABLE,'*.csv'),(FIG,'*.png'),(RAW,'*.npz'),(RAW,'*.ubj'),(RAW,'versions.json')]:
        includes+=sorted(folder.glob(pat))
    assert len(list(TABLE.glob('*.csv')))==33
    assert len(list(FIG.glob('*.png')))==25
    for doc in HERE.glob('*.md'):
        for name in re.findall(r'\]\(([^)\n]+)\)',doc.read_text(encoding='utf8')):
            assert (HERE/name).is_file(),name
    destination=HERE/'output'/'A股预测_可解释性分析复现包.zip'
    with ZipFile(destination,'w',ZIP_DEFLATED,compresslevel=5) as z:
        for file in includes:z.write(file,Path('A股预测分析')/file.relative_to(ROOT.parent))
    env=os.environ.copy()
    if DEPS.is_dir():env['PYTHONPATH']=str(DEPS)
    with tempfile.TemporaryDirectory(dir=HERE/'tmp' if (HERE/'tmp').exists() else None) as temp:
        with ZipFile(destination) as z:
            assert z.testzip() is None
            z.extractall(temp)
        work=Path(temp)/'A股预测分析'/ROOT.name/HERE.name
        for task in ['explain','details','verify']:
            r=subprocess.run([sys.executable,'-B','-X','utf8',task+'.py'],cwd=work,capture_output=True,env=env)
            if r.returncode:raise RuntimeError(r.stderr.decode('utf8',errors='replace'))
        for file in TABLE.glob('*.csv'):
            assert file.read_bytes()==(work/TABLE.name/file.name).read_bytes(),file.name
    print('已验证解压、副本复算及 33 张表逐字节一致',len(includes),'files',destination.stat().st_size)
if __name__=='__main__':main()
