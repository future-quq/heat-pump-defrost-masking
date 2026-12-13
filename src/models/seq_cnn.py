"""Raw pre-onset channels, static and tabular covariates. No pretrained weights."""
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.paths import CACHE_ROOT
P=CACHE_ROOT/'sprint2'
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
class SequenceModel(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(8,24,5,padding=2),nn.SiLU(),nn.MaxPool1d(2),
             nn.Conv1d(24,32,5,padding=2),nn.SiLU(),nn.AdaptiveAvgPool1d(5),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(160+k,96),nn.SiLU(),nn.Dropout(.12),
                                nn.Linear(96,48),nn.SiLU(),nn.Linear(48,5))
    def forward(self,s,x):
        return self.head(torch.cat([self.conv(s),x],1))

def fit(x,s,y,tr,te):
    torch.manual_seed(20261213)
    def normalize(v,axes):
        mu=v[tr].mean(axes,keepdim=True)
        sigma=v[tr].std(axes,keepdim=True)
        return ((v-mu)/sigma.clamp_min(.001)).clamp(-6,6)
    x=normalize(x,0)
    s=normalize(s,(0,1)).transpose(1,2).contiguous()
    ym=y[tr].mean(0)
    ys=y[tr].std(0).clamp_min(.001)
    model=SequenceModel(x.shape[1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,22)
    loss=nn.SmoothL1Loss(beta=.7)
    for epoch in range(22):
        for b in tr[torch.randperm(len(tr),device=device)].split(256):
            pred=model(s[b],x[b])
            obj=loss(pred,(y[b]-ym)/ys)
            opt.zero_grad(set_to_none=True)
            obj.backward()
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        return (model(s[te],x[te])*ys+ym).cpu().numpy()

if __name__=='__main__':
    if (Path(__file__).resolve().parents[2]/'SHA256SUMS_RELEASE').exists():
        raise SystemExit('Protected release. Use reproduce.py with an external workspace.')
    print(torch.__version__,device,flush=True)
    with np.load(P/'cnn_inputs.npz') as z:
        x,s,y=[torch.as_tensor(z[k],device=device) for k in ['x','s','y']]
        for k in z.files:
            if not k.endswith('_train'): continue
            key=k[:-6]
            tr,te=[torch.as_tensor(z[key+a],device=device) for a in ['_train','_test']]
            out=fit(x,s,y,tr,te)
            np.savez(P/f'cnn_{key}.npz',pred=out,train=z[k],test=z[key+'_test'])
            print(key,len(te),flush=True)
