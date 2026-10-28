#!/usr/bin/env python3
"""Paired HQNN continuation using the existing minimal trusted CKKS coordinator.

Validation precedes exactly one encrypted FedAvg per accepted round; no independent
encrypted aggregate recomputation. The coordinator is trusted to execute its code.
This single-process demonstration does not establish deployed key isolation.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import argparse, time
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from Pyfhel import Pyfhel
from src.security.mldsa_utils import MLDSAClient
from src.security.submission import create_submission
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from federated_qnn_teacher_guided import TeacherGuidedQNN
from client_qnn import QNNClient
from config import CKKS_POLY_MODULUS_DEGREE, CKKS_QI_SIZES, CKKS_SCALE_BITS
from pq_secure_coordinator_pathmnist_demo import MinimalSecureCoordinator
from qnn_ckks_mldsa_attack_test_fixed import encrypt_vector
from qnn_ckks_mldsa_attack_test_fixed import encrypt_vector
from qnn_teacher_guided_ckks_mldsa_secure import (trainable_spec, flatten_trainable,
                                                   apply_trainable_delta, accuracy, save_csv)


class BoundSecureCoordinator(MinimalSecureCoordinator):
    """Require signed bytes to match the ciphertext objects actually aggregated."""

    def _verify_one(self, submission, expected_round, expected_model_version):
        try:
            actual = [chunk.to_bytes() for chunk in submission["encrypted_chunks"]]
            if actual != submission["serialized_chunks"]:
                return False, "encrypted objects differ from authenticated bytes", 0.0
        except (KeyError, TypeError, AttributeError, ValueError):
            return False, "invalid encrypted ciphertext chunks", 0.0
        return super()._verify_one(submission, expected_round, expected_model_version)


def test_rejections(submissions, signers, round_number, version, public_keys):
    """Each attack gets a fresh coordinator and must fail before any FedAvg."""
    cases = []
    cases.append(("client_omission", submissions[:-1]))
    cases.append(("client_duplication", submissions + [submissions[0]]))
    stale = list(submissions)
    first = submissions[0]
    stale[0] = create_submission(
        client_id=first["client_id"], round_number=round_number - 1,
        model_version=version, number_of_samples=first["number_of_samples"],
        encrypted_chunks=first["encrypted_chunks"], signer=signers[first["client_id"]])
    cases.append(("stale_round", stale))
    altered = list(submissions)
    modified = dict(first)
    blobs = list(first["serialized_chunks"])
    changed = bytearray(blobs[0])
    changed[-1] ^= 1
    blobs[0] = bytes(changed)
    modified["serialized_chunks"] = blobs
    altered[0] = modified
    cases.append(("ciphertext_tampering", altered))
    # The signed serialized chunks must bind the exact in-memory CKKS objects.
    swapped = list(submissions)
    changed_object = dict(first)
    changed_object["encrypted_chunks"] = submissions[1]["encrypted_chunks"]
    swapped[0] = changed_object
    cases.append(("ciphertext_object_substitution", swapped))
    records = []
    for name, batch in cases:
        checker = BoundSecureCoordinator(public_keys, range(1, 6))
        _, result = checker.aggregate_round(batch, round_number, version)
        passed = not result["accepted"] and checker.ckks_fedavg_calls == 0
        records.append(dict(round=round_number, case=name, expected_accept=False,
                            accepted=result["accepted"], test_pass=passed,
                            fedavg_calls=checker.ckks_fedavg_calls,
                            reason=result["reason"]))
        print(f"Round {round_number} {name}: {'PASS' if passed else 'FAIL'} "
              f"({result['reason']})", flush=True)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--initial-checkpoint',type=Path,required=True)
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
    p.add_argument('--prefix',default='qnn_lightweight_seed42')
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
    if not a.initial_checkpoint.is_file():
        p.error(f'Missing HQNN checkpoint: {a.initial_checkpoint}')
    model=TeacherGuidedQNN(teacher)
    model.load_state_dict(torch.load(a.initial_checkpoint,map_location='cpu',weights_only=True),strict=True)
    mse=float('nan')  # calibration was performed during the original warm-up run
    print(f'Loaded trained HQNN checkpoint: {a.initial_checkpoint}',flush=True)
    plain=model.clone_for_client()
    secure=model.clone_for_client()
    spec=trainable_spec(secure)
    length=sum(n for _,_,_,n in spec)
    initial=accuracy(model,val_loader)
    print(f'Round 0 pretrained: validation_subset={initial:.2f}% calibration_mse={mse:.6f}; '
          f'train={len(train)} calibration_overlap={a.calibration_size}; trainable={length}',flush=True)
    partitions=np.array_split(np.arange(len(train)),5)
    counts=[len(x) for x in partitions]
    he=Pyfhel()
    he.contextGen(scheme='CKKS',n=CKKS_POLY_MODULUS_DEGREE,
                  scale=2**CKKS_SCALE_BITS,qi_sizes=CKKS_QI_SIZES)
    he.keyGen()
    signers={cid: MLDSAClient(cid) for cid in range(1,6)}
    public_keys={cid: signer.public_key for cid, signer in signers.items()}
    coordinator=BoundSecureCoordinator(public_keys, range(1,6))
    history=[]; attacks=[]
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
            submission=create_submission(
                client_id=cid, round_number=rnd, model_version=rnd-1,
                number_of_samples=counts[cid-1], encrypted_chunks=chunks,
                signer=signers[cid])
            sign_seconds+=submission['signing_time']
            transmitted_bytes+=sum(map(len,submission['serialized_chunks']))+len(submission['signature'])
            submissions.append(submission)
            print(f'Round {rnd} client {cid}: loss={result["loss"]:.4f}',flush=True)
        attacks.extend(test_rejections(submissions, signers, rnd, rnd-1, public_keys))
        save_csv(Path(a.prefix+'_attacks.csv'),attacks)
        if not all(r['test_pass'] for r in attacks):
            raise RuntimeError('Pre-aggregation attack tests failed; models not updated')
        calls_before=coordinator.ckks_fedavg_calls
        honest, validation=coordinator.aggregate_round(submissions, rnd, rnd-1)
        if not validation['accepted'] or honest is None:
            raise RuntimeError(f"Honest round rejected: {validation['reason']}")
        calls_used=coordinator.ckks_fedavg_calls-calls_before
        if calls_used!=1:
            raise RuntimeError(f'Expected exactly one CKKS FedAvg, got {calls_used}')
        auth_seconds=validation['validation_time']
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
        print(f'Round {rnd}/{a.rounds}: plaintext={plain_acc:.2f}% CKKS={secure_acc:.2f}% '
              f'model_diff={diff:.3e} CKKS_error={ckks_error:.3e}',flush=True)
    print(f'Completed {a.rounds} paired rounds; attack checks '
          f'{sum(r["test_pass"] for r in attacks)}/{len(attacks)}',flush=True)
    print('This is a NEW continuation from the trained checkpoint, not a CKKS replay of its original ten rounds.',flush=True)
    print('LIMITATIONS: trusted coordinator; single-process key owner; '
          'shared local updates isolate aggregation only; centralized teacher; '
          'calibration overlaps training.',flush=True)

if __name__=='__main__': main()

