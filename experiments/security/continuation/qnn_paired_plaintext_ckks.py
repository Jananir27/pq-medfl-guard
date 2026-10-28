#!/usr/bin/env python3
"""Paired plaintext/CKKS FedAvg with identical real PathMNIST client updates.

Teacher-guided mapped initialization; five clients, 1000 student training images,
300 of which are also used for calibration. One-process trusted-verifier prototype.
No test-set evaluation; use held-out official validation for model selection.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import argparse, csv, math, time
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from Pyfhel import Pyfhel
from dilithium_py.ml_dsa import ML_DSA_65
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from federated_qnn_teacher_guided import TeacherGuidedQNN, teacher_cache, calibrate_adapter
from client_qnn import QNNClient
from config import CKKS_POLY_MODULUS_DEGREE, CKKS_QI_SIZES, CKKS_SCALE_BITS
from qnn_ckks_mldsa_attack_test_fixed import (UntrustedCoordinator, TrustedVerifier,
                                                canonical_message, encrypt_vector)
from qnn_teacher_guided_ckks_mldsa_secure import (trainable_spec, flatten_trainable,
                                                   apply_trainable_delta, accuracy, save_csv)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--data-seed',type=int,default=42)
    p.add_argument('--train-size',type=int,default=1000)
    p.add_argument('--calibration-size',type=int,default=300)
    p.add_argument('--val-size',type=int,default=200)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--rounds',type=int,default=2)
    p.add_argument('--local-epochs',type=int,default=2)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--ridge',type=float,default=1.)
    p.add_argument('--teacher-checkpoint',type=Path,default=Path('experiment6_5k_seed42_source_final.pt'))
    p.add_argument('--prefix',default='qnn_paired_seed42')
    p.add_argument('--tolerance',type=float,default=2e-5)
    a=p.parse_args()
    if min(a.train_size,a.calibration_size,a.val_size,a.batch_size,a.rounds,a.local_epochs)>0 and a.train_size%5==0 and a.calibration_size<=a.train_size and a.lr>0 and a.ridge>0 and a.tolerance>0:
        pass
    else: p.error('Invalid sizes, rounds, epochs, learning rate or tolerance')
    if not a.teacher_checkpoint.is_file(): p.error(f'Missing teacher: {a.teacher_checkpoint}')
    torch.set_num_threads(2)
    seed_all(a.seed)
    train,val_loader,_,_=datasets(a.data_seed,a.train_size,a.val_size,a.batch_size)
    teacher=ClassicalCNN()
    teacher.load_state_dict(torch.load(a.teacher_checkpoint,map_location='cpu',weights_only=True))
    teacher.eval()
    for param in teacher.parameters(): param.requires_grad_(False)
    calibration=Subset(train,list(range(a.calibration_size)))
    zcal,hcal=teacher_cache(teacher,calibration,a.batch_size)
    zall,_=teacher_cache(teacher,train,a.batch_size)
    mu=zall.mean(0)
    angles=math.pi*torch.tanh(teacher.hidden.weight.detach()@mu+teacher.hidden.bias.detach())
    seed_all(a.seed+10000)
    base=TeacherGuidedQNN(teacher)
    model=base.clone_for_client()
    with torch.no_grad():
        model.quantum.weights.copy_(angles.reshape_as(model.quantum.weights))
        model.head.load_state_dict(teacher.classifier.state_dict())
    mse=calibrate_adapter(model,zcal,hcal,a.batch_size,a.ridge)
    plain=model.clone_for_client()
    secure=model.clone_for_client()
    spec=trainable_spec(secure)
    length=sum(n for _,_,_,n in spec)
    initial=accuracy(model,val_loader)
    print(f'Round 0 mapped: validation={initial:.2f}% calibration_mse={mse:.6f}; '
          f'train={len(train)} calibration_overlap={a.calibration_size}; trainable={length}',flush=True)
    partitions=np.array_split(np.arange(len(train)),5)
    counts=[len(x) for x in partitions]
    he=Pyfhel()
    he.contextGen(scheme='CKKS',n=CKKS_POLY_MODULUS_DEGREE,
                  scale=2**CKKS_SCALE_BITS,qi_sizes=CKKS_QI_SIZES)
    he.keyGen()
    coordinator=UntrustedCoordinator()
    signers={cid:ML_DSA_65.keygen() for cid in range(1,6)}
    verifier=TrustedVerifier(he,{cid:kp[0] for cid,kp in signers.items()},range(1,6))
    history=[]; attacks=[]; previous_honest=None
    for rnd in range(1,a.rounds+1):
        started=time.perf_counter()
        secure_state=OrderedDict((k,v.detach().cpu().clone()) for k,v in secure.state_dict().items())
        global_vec=flatten_trainable(secure_state,spec)
        plain_vec=flatten_trainable(plain.state_dict(),spec)
        drift_before=float(np.max(np.abs(plain_vec-global_vec)))
        # Both aggregators use the EXACT SAME local training results each round.
        # This isolates aggregation error; it does not measure independent-run variance.
        updates=[]; submissions=[]
        encrypt_seconds=sign_seconds=0.; transmitted_bytes=0
        for cid,indices in enumerate(partitions,1):
            gen=torch.Generator().manual_seed(a.seed*100000+rnd*100+cid)
            loader=DataLoader(Subset(train,indices.tolist()),batch_size=a.batch_size,
                              shuffle=True,generator=gen,num_workers=0)
            client=QNNClient(cid,loader,learning_rate=a.lr,local_epochs=a.local_epochs)
            result=client.train(secure,torch.device('cpu'))
            if result['client_id']!=cid or result['number_of_samples']!=counts[cid-1]:
                raise RuntimeError('Unexpected client identity/count')
            update=flatten_trainable(result['model_parameters'],spec)-global_vec
            updates.append(update)
            t=time.perf_counter(); chunks=encrypt_vector(he,update)
            encrypt_seconds+=time.perf_counter()-t
            serialized=[c.to_bytes() for c in chunks]
            msg=canonical_message(cid,rnd,rnd-1,counts[cid-1],serialized)
            t=time.perf_counter(); sig=ML_DSA_65.sign(signers[cid][1],msg)
            sign_seconds+=time.perf_counter()-t
            transmitted_bytes+=sum(map(len,serialized))+len(sig)
            submissions.append(dict(client_id=cid,round=rnd,model_version=rnd-1,
                                    count=counts[cid-1],ciphertexts=chunks,serialized=serialized,
                                    message=msg,signature=sig))
            print(f'Round {rnd} client {cid}: loss={result["loss"]:.4f}',flush=True)
        t=time.perf_counter(); verifier.validate_submissions(submissions,rnd,rnd-1)
        auth_seconds=time.perf_counter()-t
        chunks=[s['ciphertexts'] for s in submissions]
        weights=np.asarray(counts,dtype=np.float64)/sum(counts)
        honest=coordinator.aggregate(chunks,weights)
        omitted=coordinator.aggregate(chunks[:-1],weights[:-1]/weights[:-1].sum())
        dup_counts=counts+[counts[0]]
        duplicated=coordinator.aggregate(chunks+[chunks[0]],np.asarray(dup_counts)/sum(dup_counts))
        wrong=coordinator.aggregate(chunks,[.30,.20,.20,.20,.10])
        cases=[('honest',honest,True),('client_omission',omitted,False),
               ('duplicate_inclusion',duplicated,False),('incorrect_weights',wrong,False)]
        if previous_honest is not None:
            cases.append(('stale_aggregate',previous_honest,False))
        for name,candidate,expected in cases:
            t=time.perf_counter()
            accepted,deviation=verifier.verify_aggregate(submissions,candidate,length)
            passed=accepted==expected
            attacks.append(dict(round=rnd,case=name,expected_accept=expected,
                                accepted=accepted,test_pass=passed,max_absolute_deviation=deviation,
                                verification_seconds=time.perf_counter()-t))
            print(f'Round {rnd} {name}: accepted={accepted}, deviation={deviation:.3e}, '
                  f'{"PASS" if passed else "FAIL"}',flush=True)
        save_csv(Path(a.prefix+'_attacks.csv'),attacks)
        if not all(r['test_pass'] for r in attacks):
            raise RuntimeError('Attack verification failed; models not updated')
        decrypted=np.concatenate([np.asarray(he.decryptFrac(c)) for c in honest])[:length]
        plaintext=np.average(np.stack(updates),axis=0,weights=counts)
        ckks_error=float(np.max(np.abs(decrypted-plaintext)))
        if not np.isfinite(ckks_error) or ckks_error>a.tolerance:
            raise RuntimeError(f'CKKS numerical error exceeds tolerance: {ckks_error}')
        # Reference plaintext update uses same client deltas as encrypted run.
        apply_trainable_delta(plain,secure_state,plaintext,spec)
        apply_trainable_delta(secure,secure_state,decrypted,spec)
        diff=float(np.max(np.abs(flatten_trainable(plain.state_dict(),spec)-
                                     flatten_trainable(secure.state_dict(),spec))))
        plain_acc=accuracy(plain,val_loader)
        secure_acc=accuracy(secure,val_loader)
        history.append(dict(round=rnd,plaintext_val_accuracy=plain_acc,
                            ckks_val_accuracy=secure_acc,
                            accuracy_difference_pp=secure_acc-plain_acc,
                            max_abs_model_difference=diff,
                            ckks_plaintext_max_abs_error=ckks_error,
                            pre_round_model_difference=drift_before,
                            encryption_seconds=encrypt_seconds,signing_seconds=sign_seconds,
                            authentication_seconds=auth_seconds,transmitted_bytes=transmitted_bytes,
                            round_seconds=time.perf_counter()-started))
        save_csv(Path(a.prefix+'_history.csv'),history)
        torch.save(plain.state_dict(),a.prefix+'_plaintext.pt')
        torch.save(secure.state_dict(),a.prefix+'_ckks.pt')
        previous_honest=honest
        print(f'Round {rnd}/{a.rounds}: plaintext={plain_acc:.2f}% CKKS={secure_acc:.2f}% '
              f'model_diff={diff:.3e} CKKS_error={ckks_error:.3e}',flush=True)
    print(f'Completed {a.rounds} paired rounds; attack checks '
          f'{sum(r["test_pass"] for r in attacks)}/{len(attacks)}',flush=True)
    print('LIMITATIONS: shared local updates isolate aggregation only; '
          'single-process trusted verifier; centralized teacher; calibration overlaps training.',flush=True)

if __name__=='__main__': main()

