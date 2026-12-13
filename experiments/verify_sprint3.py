"""Verify archived runs. Initial --seal uses exclusive create and never replaces a manifest."""
from pathlib import Path
import argparse,hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.models.s3_strict import ROOT,R,W,locked
from src.models.protocol import check_frozen

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def seal(path,base,items):
    lines=[digest(f)+'  '+f.relative_to(base).as_posix() for f in sorted(set(items))]
    with path.open('x',encoding='utf8',newline='\n') as out:
        out.write('\n'.join(lines)+'\n')

def verify(path,base):
    lines=path.read_text(encoding='utf8').splitlines()
    for line in lines:
        expected,key=line.split('  ',1)
        if digest(base/key)!=expected:
            raise ValueError(key)
    print(path.name,len(lines),'verified')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seal',action='store_true')
    parser.add_argument('--cache',action='store_true')
    args=parser.parse_args()
    if (ROOT/'SHA256SUMS_RELEASE').exists():
        if args.seal or args.cache:
            parser.error('Private training caches are not part of the public release.')
        from verify_release import main
        main()
        sys.exit(0)
    check_frozen()
    locked()
    print('Sprint 1 and 2 verified')
    frozen=ROOT/'SHA256SUMS_SPRINT3'
    local=R/'sprint3_cache.sha256'
    if args.seal:
        if frozen.exists() or local.exists():
            raise FileExistsError('Archive already sealed')
        if len(list(W.glob('fit_*.npz')))!=12 or len(list(W.glob('cnn_*.npz')))!=13:
            raise ValueError('Missing fitted folds')
        paths=[ROOT/p for p in ('SHA256SUMS','SHA256SUMS_SPRINT2')]
        for pattern in ('src/models/s3_*.py','src/physics/s3_*.py','experiments/*sprint3*.py',
                        'tests/test_sprint3_analysis.py','results/sprint3_*','results/figures/Fig6_*'):
            paths.extend(ROOT.glob(pattern))
        seal(local,W,[*W.glob('fit_*.npz'),*W.glob('cnn_*.npz'),W/'mc.npz'])
        seal(frozen,ROOT,paths+[local])
    verify(frozen,ROOT)
    if args.cache or args.seal:
        verify(local,W)
