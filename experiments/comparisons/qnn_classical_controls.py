#!/usr/bin/env python3
"""Five-client classical controls on frozen teacher embeddings; no test-set evaluation."""
import argparse, copy, csv, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
import medmnist
from medmnist import INFO
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all

class Control(nn.Module):
    def __init__(self, teacher, kind):
        super().__init__()
        self.kind = kind
        self.transform = nn.Identity() if kind == 'direct' else nn.Linear(4, 4)
        self.hidden = nn.Linear(4, 24)
        self.head = nn.Linear(24, 9)
        with torch.no_grad():
            self.hidden.load_state_dict(teacher.hidden.state_dict())
            self.head.load_state_dict(teacher.classifier.state_dict())
            if kind == 'transform':
                nn.init.eye_(self.transform.weight)
                nn.init.zeros_(self.transform.bias)
    def forward(self, z):
        z = self.transform(z)
        return self.head(torch.tanh(self.hidden(z)))

@torch.no_grad()
def embed(teacher, ds, batch_size):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    zs, ys = [], []
    for x, y in loader:
        z = torch.tanh(teacher.pre_quantum(teacher.features(x).flatten(1))) * torch.pi
        zs.append(z.cpu()); ys.append(y.reshape(-1).long().cpu())
    return TensorDataset(torch.cat(zs), torch.cat(ys))

@torch.no_grad()
def evaluate(model, ds, batch_size):
    model.eval(); correct = n = 0
    for z,y in DataLoader(ds,batch_size=batch_size,shuffle=False):
        correct += (model(z).argmax(1)==y).sum().item(); n += len(y)
    return 100*correct/n

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--teacher-checkpoint',default='experiment6_5k_seed42_source_final.pt')
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026])
    p.add_argument('--data-seed',type=int,default=42)
    p.add_argument('--train-size',type=int,default=1000)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--rounds',type=int,default=10)
    p.add_argument('--local-epochs',type=int,default=2)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--prefix',default='qnn_classical_controls')
    a=p.parse_args()
    torch.set_num_threads(2)
    seed_all(a.data_seed)
    train,_,_,_=datasets(a.data_seed,a.train_size,200,a.batch_size)
    info=INFO['pathmnist']; cls=getattr(medmnist,info['python_class'])
    tfm=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
    full_val=cls(split='val',transform=tfm,download=True)
    teacher=ClassicalCNN()
    teacher.load_state_dict(torch.load(a.teacher_checkpoint,map_location='cpu',weights_only=True),strict=True)
    teacher.eval()
    print('Caching frozen teacher embeddings...',flush=True)
    train_z=embed(teacher,train,a.batch_size)
    val_z=embed(teacher,full_val,a.batch_size)
    print(f'train={len(train_z)} official_validation={len(val_z)}',flush=True)
    rows=[]
    for seed in a.seeds:
        for kind in ('direct','transform'):
            seed_all(seed+10000)
            global_model=Control(teacher,kind)
            count=sum(p.numel() for p in global_model.parameters() if p.requires_grad)
            print(f'seed={seed} kind={kind} parameters={count} round=0 val={evaluate(global_model,val_z,a.batch_size):.4f}%',flush=True)
            for rnd in range(1,a.rounds+1):
                start=time.perf_counter(); states=[]; counts=[]
                for cid,ids in enumerate(np.array_split(np.arange(len(train_z)),5),1):
                    local=copy.deepcopy(global_model)
                    opt=torch.optim.Adam(local.parameters(),lr=a.lr)
                    gen=torch.Generator().manual_seed(seed*100000+rnd*100+cid)
                    subset=torch.utils.data.Subset(train_z,ids.tolist())
                    loader=DataLoader(subset,batch_size=a.batch_size,shuffle=True,generator=gen,num_workers=0)
                    local.train()
                    for _ in range(a.local_epochs):
                        for z,y in loader:
                            opt.zero_grad(); loss=nn.functional.cross_entropy(local(z),y)
                            loss.backward(); opt.step()
                    states.append({k:v.detach().clone() for k,v in local.state_dict().items()}); counts.append(len(ids))
                with torch.no_grad():
                    averaged={k:sum(s[k]*(n/sum(counts)) for s,n in zip(states,counts)) for k in states[0]}
                    global_model.load_state_dict(averaged)
                accuracy=evaluate(global_model,val_z,a.batch_size)
                rows.append(dict(seed=seed,kind=kind,round=rnd,parameters=count,validation_images=len(val_z),accuracy_percent=accuracy,seconds=time.perf_counter()-start))
                print(f'seed={seed} kind={kind} round={rnd}/{a.rounds} full_val={accuracy:.4f}%',flush=True)
            torch.save(global_model.state_dict(),f'{a.prefix}_seed{seed}_{kind}.pt')
    with open(f'{a.prefix}_history.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for kind in ('direct','transform'):
        values=np.array([r['accuracy_percent'] for r in rows if r['kind']==kind and r['round']==a.rounds])
        print(f'FINAL {kind}: {values.mean():.4f}% +/- {values.std(ddof=1):.4f} pp sample SD',flush=True)
    print(f'Saved {a.prefix}_history.csv',flush=True)

if __name__=='__main__':main()

