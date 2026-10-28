#!/usr/bin/env python3
"""Narrow, backup-preserving binding fix for SecureAggregationServer.

Before trusting encrypted_chunks, compare their actual serialized bytes with
serialized_chunks that ML-DSA authenticates. Run from the repository root.
This is a prototype integrity check, not a security audit.
"""
from pathlib import Path
import ast
import shutil

source = Path('server.py')
backup = Path('server.py.before_ciphertext_binding.bak')
if not source.exists():
    raise SystemExit('STOP: server.py not found; run from ~/medical_fl')
code = source.read_text()
if 'live_serialized_chunks = [' in code:
    print('Already contains a live ciphertext/serialization binding check; inspect before applying another patch.')
    raise SystemExit(0)
marker = '        recalculated_hash = ('
if code.count(marker) != 1 or 'class SecureAggregationServer' not in code:
    raise SystemExit('STOP: server.py differs from inspected version; no file changed')
if backup.exists():
    raise SystemExit(f'STOP: Backup exists: {backup}; no file changed')
insert = '''        # Bind the ciphertext objects USED by aggregation to the exact bytes
        # authenticated by ML-DSA. The previous check hashed only supplied
        # serialized_chunks, so it missed a swapped encrypted_chunks object.
        try:
            live_serialized_chunks = [
                chunk.to_bytes() for chunk in submission["encrypted_chunks"]
            ]
            if live_serialized_chunks != submission["serialized_chunks"]:
                return False, "Ciphertext object/bytes mismatch", 0.0
        except Exception:
            return False, "Invalid encrypted ciphertext payload", 0.0

'''
updated = code.replace(marker, insert + marker, 1)
ast.parse(updated)
shutil.copy2(source, backup)
source.write_text(updated)
print(f'PASS: Added ciphertext-to-signed-bytes binding in {source}')
print(f'Backup preserved: {backup}')
print('Note: this is a prototype integrity fix; review trust boundaries before deployment.')

