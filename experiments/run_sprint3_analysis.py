"""Local Sprint 3 orchestration. No rebuilding of earlier frozen stages."""
import os,sys,subprocess,argparse
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.models.protocol import check_frozen,ROOT
from src.models.s3_strict import locked,prepare

def main():
    check_frozen()
    locked()
    if (ROOT/'SHA256SUMS_SPRINT3').exists():
        raise RuntimeError('Frozen run. Reproduce in a separate working copy without the Sprint 3 manifest.')
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',nargs='+',default=['cnn','fit','evaluate','uncertainty','drift'],
                        choices=['cnn','fit','evaluate','uncertainty','drift'])
    steps=parser.parse_args().steps
    if 'cnn' in steps:
        prepare()
        subprocess.run([os.getenv('HP_TORCH_PY') or sys.executable,
                        str(ROOT/'src/models/s3_cnn.py')],check=True)
    if 'fit' in steps:
        from src.models.s3_fit import train
        train()
    if 'evaluate' in steps:
        from src.models.s3_eval import evaluate
        evaluate()
    if 'uncertainty' in steps:
        from src.physics.s3_mc import simulate
        simulate()
    if 'drift' in steps:
        from src.physics.s3_drift import deployment
        deployment()
    check_frozen()
    locked()
if __name__=='__main__':
    main()


