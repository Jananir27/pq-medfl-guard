#!/usr/bin/env python3
"""Teacher vs single-client and five-client hybrid QNN; paired data and budgets.

Teacher was pretrained centrally on its own original data; it is NOT trained on
this selected student subset. Calibration uses a subset of the SAME student
training examples (no reduction in student training data). No security layer.
"""
import argparse
import csv
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from federated_qnn_teacher_guided import TeacherGuidedQNN, teacher_cache, calibrate_adapter, evaluate
from server import weighted_fedavg
from client_qnn import QNNClient


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--data-seed',type=int,default=42)
    p.add_argument('--train-size',type=int,default=1000)
    p.add_argument('--val-size',type=int,default=200)
    p.add_argument('--calibration-size',type=int,default=300)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--local-epochs',type=int,default=1)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--ridge',type=float,default=1.)
    p.add_argument('--source-prefix',default='experiment6_5k',help='Legacy teacher checkpoint prefix; uses --seed unless --teacher-checkpoint is supplied')
    p.add_argument('--teacher-checkpoint',type=Path,default=None,help='Exact pretrained teacher .pt path, independent of student --seed')
    p.add_argument('--prefix',default='qnn_accuracy_comparison_smoke')
    p.add_argument('--evaluate-test',action='store_true',help='Evaluate full official test split at end (slow on CPU)')
    a=p.parse_args()
    if min(a.train_size,a.val_size,a.calibration_size,a.batch_size,a.rounds,a.local_epochs)>0 and a.calibration_size<=a.train_size and a.lr>0 and a.ridge>0 and a.train_size>=5:
        pass
    else: p.error('Invalid sizes, calibration, learning rate, or ridge')
    torch.set_num_threads(2)
    seed_all(a.seed)
    train, val_loader, test_loader, _=datasets(a.data_seed,a.train_size,a.val_size,a.batch_size)
    ckpt = a.teacher_checkpoint if a.teacher_checkpoint is not None else Path(f'{a.source_prefix}_seed{a.seed}_source_final.pt')
    if not ckpt.is_file():
        p.error(f'Teacher checkpoint not found: {ckpt}. Specify --teacher-checkpoint experiment6_5k_seed42_source_final.pt to reuse the fixed teacher.')
    teacher=ClassicalCNN()
    teacher.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
    teacher.eval()
    for param in teacher.parameters():param.requires_grad_(False)
    tl,ta=evaluate(teacher,val_loader)
    print(f'Teacher checkpoint={ckpt}; validation={ta:.2f}%; train={len(train)} val={a.val_size}',flush=True)
    calibration=Subset(train,list(range(a.calibration_size)))
    zcal,hcal=teacher_cache(teacher,calibration,a.batch_size)
    zall,_=teacher_cache(teacher,train,a.batch_size)
    mu=zall.mean(0)
    angles=math.pi*torch.tanh(teacher.hidden.weight.detach()@mu+teacher.hidden.bias.detach())
    seed_all(a.seed+10000)
    base=TeacherGuidedQNN(teacher)
    models={}
    rows=[dict(setup='teacher',method='classical',round=0,val_loss=tl,val_accuracy=ta,calibration_mse='',seconds=0)]
    for method in ('random','mapped'):
        model=base.clone_for_client()
        if method=='mapped':
            with torch.no_grad():model.quantum.weights.copy_(angles.reshape_as(model.quantum.weights))
        with torch.no_grad():model.head.load_state_dict(teacher.classifier.state_dict())
        mse=calibrate_adapter(model,zcal,hcal,a.batch_size,a.ridge)
        for setup in ('single','five'):
            replica=model.clone_for_client()
            models[(setup,method)]=replica
            vl,va=evaluate(replica,val_loader)
            rows.append(dict(setup=setup,method=method,round=0,val_loss=vl,val_accuracy=va,calibration_mse=mse,seconds=0))
            print(f'{setup:6s} {method:6s} round 0: val={va:.2f}% repr_mse={mse:.6f}',flush=True)
    for rnd in range(1,a.rounds+1):
        for setup in ('single','five'):
            nclients=1 if setup=='single' else 5
            partitions=np.array_split(np.arange(len(train)),nclients)
            for method in ('random','mapped'):
                model=models[(setup,method)]
                start=time.perf_counter()
                updates=[]
                for cid,indices in enumerate(partitions,1):
                    generator=torch.Generator().manual_seed(a.seed*100000+rnd*100+cid)
                    loader=DataLoader(Subset(train,indices.tolist()),batch_size=a.batch_size,shuffle=True,generator=generator,num_workers=0)
                    client=QNNClient(cid,loader,learning_rate=a.lr,local_epochs=a.local_epochs)
                    updates.append(client.train(model,torch.device('cpu')))
                model.load_state_dict(weighted_fedavg(updates))
                vl,va=evaluate(model,val_loader)
                elapsed=time.perf_counter()-start
                rows.append(dict(setup=setup,method=method,round=rnd,val_loss=vl,val_accuracy=va,calibration_mse='',seconds=elapsed))
                print(f'{setup:6s} {method:6s} round {rnd}/{a.rounds}: val={va:.2f}% time={elapsed:.1f}s',flush=True)
    path=Path(f'{a.prefix}_history.csv')
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for (setup,method),model in models.items():
        torch.save(model.state_dict(),f'{a.prefix}_{setup}_{method}.pt')
    if a.evaluate_test:
        _,teacher_test=evaluate(teacher,test_loader)
        print(f'Teacher TEST accuracy={teacher_test:.2f}%',flush=True)
        for (setup,method),model in models.items():
            _,test_acc=evaluate(model,test_loader)
            print(f'{setup} {method} TEST accuracy={test_acc:.2f}%',flush=True)
    print(f'Finished: {path}; teacher pretraining was centralized; calibration overlaps student training data; no CKKS/ML-DSA.',flush=True)

if __name__=='__main__':main()

