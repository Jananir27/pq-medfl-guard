#!/usr/bin/env python3
"""Matched-epoch supervised warm-up control for teacher-guided HQNN; validation only."""
import argparse, csv, math, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import transforms
import medmnist
from medmnist import INFO
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from federated_qnn_teacher_guided import TeacherGuidedQNN, teacher_cache, calibrate_adapter

@torch.no_grad()
def accuracy(model, dataset, batch_size):
    model.eval()
    correct = total = 0
    for z,y in DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
        pred = model.head(model.adapter(model.quantum(z))).argmax(1)
        correct += int((pred==y).sum()); total += len(y)
    return 100*correct/total

@torch.no_grad()
def cache_labels_and_z(teacher, dataset, batch_size):
    zz, yy = [], []
    for x,y in DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
        z = torch.tanh(teacher.pre_quantum(teacher.features(x).flatten(1)))*math.pi
        zz.append(z.cpu()); yy.append(y.reshape(-1).long().cpu())
    return TensorDataset(torch.cat(zz),torch.cat(yy))

def train_fed(model, train_z, seed, args, val_z, history):
    partitions=np.array_split(np.arange(len(train_z)),5)
    for rnd in range(1,args.rounds+1):
        start=time.perf_counter(); states=[]; counts=[]
        for cid,ids in enumerate(partitions,1):
            local=model.clone_for_client()  # simulator-safe clone
            local.load_state_dict(model.state_dict(),strict=True)
            opt=torch.optim.Adam([p for p in local.parameters() if p.requires_grad],lr=args.lr)
            gen=torch.Generator().manual_seed(seed*100000+rnd*100+cid)
            loader=DataLoader(Subset(train_z,ids.tolist()),batch_size=args.batch_size,
                              shuffle=True,generator=gen,num_workers=0)
            local.train()
            for _ in range(args.local_epochs):
                for z,y in loader:
                    opt.zero_grad()
                    loss=nn.functional.cross_entropy(local.head(local.adapter(local.quantum(z))),y)
                    loss.backward();opt.step()
            states.append({k:v.detach().clone() for k,v in local.state_dict().items()})
            counts.append(len(ids))
        with torch.no_grad():
            total=sum(counts)
            averaged={k:sum(s[k]*(n/total) for s,n in zip(states,counts)) for k in states[0]}
            model.load_state_dict(averaged,strict=True)
        acc=accuracy(model,val_z,args.batch_size)
        history.append(dict(seed=seed,stage='fedavg',round=rnd,full_val_accuracy=acc,
                            seconds=time.perf_counter()-start))
        print(f'seed={seed} supervised_control round={rnd}/{args.rounds} full_val={acc:.4f}%',flush=True)
    return model

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--teacher-checkpoint',default='experiment6_5k_seed42_source_final.pt')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,123,2026])
    p.add_argument('--data-seed',type=int,default=42)
    p.add_argument('--train-size',type=int,default=1000)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--calibration-size',type=int,default=300)
    p.add_argument('--ridge',type=float,default=1.0)
    p.add_argument('--warmup-epochs',type=int,default=15)
    p.add_argument('--warmup-lr',type=float,default=.003)
    p.add_argument('--rounds',type=int,default=10)
    p.add_argument('--local-epochs',type=int,default=2)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--prefix',default='qnn_supervised_warmup_week4')
    a=p.parse_args()
    if not (1<=a.calibration_size<=a.train_size):
        p.error('calibration-size must be between 1 and train-size')
    torch.set_num_threads(2)
    seed_all(a.data_seed)
    train,_,_,_=datasets(a.data_seed,a.train_size,200,a.batch_size)
    info=INFO['pathmnist']; cls=getattr(medmnist,info['python_class'])
    tfm=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
    val=cls(split='val',transform=tfm,download=True)
    teacher=ClassicalCNN()
    teacher.load_state_dict(torch.load(a.teacher_checkpoint,map_location='cpu',weights_only=True),strict=True)
    teacher.eval()
    for param in teacher.parameters():param.requires_grad_(False)
    print('Caching training z, teacher h, and official validation z...',flush=True)
    zall,hall=teacher_cache(teacher,train,a.batch_size)
    train_z=cache_labels_and_z(teacher,train,a.batch_size)
    val_z=cache_labels_and_z(teacher,val,a.batch_size)
    mu=zall.mean(0)
    angles=math.pi*torch.tanh(teacher.hidden.weight.detach()@mu+teacher.hidden.bias.detach())
    print(f'train={len(train_z)} full_val={len(val_z)} warmup_epochs={a.warmup_epochs}',flush=True)
    history=[]; finals=[]
    for seed in a.seeds:
        seed_all(seed+10000)
        model=TeacherGuidedQNN(teacher)
        with torch.no_grad():
            model.quantum.weights.copy_(angles.reshape_as(model.quantum.weights))
            model.head.load_state_dict(teacher.classifier.state_dict())
        mse=calibrate_adapter(model,zall[:a.calibration_size],hall[:a.calibration_size],a.batch_size,a.ridge)
        baseline=accuracy(model,val_z,a.batch_size)
        print(f'seed={seed} mapped_round0={baseline:.4f}% calibration_mse={mse:.6f}',flush=True)
        history.append(dict(seed=seed,stage='mapped_round0',round=0,full_val_accuracy=baseline,seconds=0.0))
        # Control: same number of full training-set epochs as representation distillation.
        # Optimize quantum + adapter while keeping the pretrained teacher head fixed,
        # exactly as in the distillation warm-up. Only the loss target differs.
        for param in model.head.parameters():param.requires_grad_(False)
        optimizer=torch.optim.Adam([*model.quantum.parameters(),*model.adapter.parameters()],lr=a.warmup_lr)
        for epoch in range(1,a.warmup_epochs+1):
            generator=torch.Generator().manual_seed(seed*1000000+epoch)
            loader=DataLoader(train_z,batch_size=a.batch_size,shuffle=True,generator=generator,num_workers=0)
            model.train(); loss_sum=0.0
            for z,y in loader:
                optimizer.zero_grad()
                logits=model.head(model.adapter(model.quantum(z)))
                loss=nn.functional.cross_entropy(logits,y)
                loss.backward();optimizer.step()
                loss_sum+=float(loss.detach())*len(z)
            if epoch==1 or epoch%5==0 or epoch==a.warmup_epochs:
                print(f'seed={seed} supervised_warmup epoch={epoch}/{a.warmup_epochs} train_ce={loss_sum/len(train_z):.6f}',flush=True)
        init_acc=accuracy(model,val_z,a.batch_size)
        print(f'seed={seed} supervised_warmup_round0_full_val={init_acc:.4f}%',flush=True)
        history.append(dict(seed=seed,stage='supervised_warmup_round0',round=0,full_val_accuracy=init_acc,seconds=0.0))
        torch.save(model.state_dict(),f'{a.prefix}_seed{seed}_round0.pt')
        for param in model.head.parameters():param.requires_grad_(True)
        model=train_fed(model,train_z,seed,a,val_z,history)
        torch.save(model.state_dict(),f'{a.prefix}_seed{seed}_final.pt')
        finals.append(accuracy(model,val_z,a.batch_size))
    with open(f'{a.prefix}_history.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    vals=np.asarray(finals)
    print(f'FINAL supervised_control full_val={vals.mean():.4f}% +/- {vals.std(ddof=1) if len(vals)>1 else 0:.4f} pp sample SD',flush=True)
    print(f'Saved {a.prefix}_history.csv and checkpoints',flush=True)

if __name__=='__main__':main()

