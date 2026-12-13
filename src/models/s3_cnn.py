from seq_cnn import fit,device,torch,np,Path,os
from src.paths import S3_CACHE as W
if __name__=='__main__':
    if (Path(__file__).resolve().parents[2]/'SHA256SUMS_RELEASE').exists():
        raise SystemExit('Protected release. Use reproduce.py with an external workspace.')
    print(torch.__version__,device,flush=True)
    with np.load(W/'cnn_inputs.npz') as z:
        x,s,y=[torch.as_tensor(z[k],device=device) for k in ['x','s','y']]
        assert s.shape[1]==120
        for k in z.files:
            if not k.endswith('_train'):continue
            key=k[:-6]
            tr,te=[torch.as_tensor(z[key+a],device=device) for a in ['_train','_test']]
            out=fit(x,s,y,tr,te)
            np.savez(W/f'cnn_{key}.npz',pred=out,train=z[k],test=z[key+'_test'])
            print(key,len(te),flush=True)

