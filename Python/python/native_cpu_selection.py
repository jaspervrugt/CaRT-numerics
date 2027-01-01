"""Select a locally validated CRR library without replacing the portable build."""
import hashlib
import json
import os
import platform
import sys
from functools import lru_cache
from pathlib import Path
from native_sources import library_directory


def fingerprint():
    return dict(node=platform.node(),machine=platform.machine(),
                processor=platform.processor(),identifier=os.environ.get('PROCESSOR_IDENTIFIER',''),
                platform=sys.platform)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _selection():
    """Read once per worker. No hot switching during simulations."""
    root=library_directory().resolve()
    try:
        obj=json.loads((root/'cpu_profile_selection.json').read_text(encoding='utf-8'))
        if obj['version']!=1 or obj['machine']!=fingerprint():return {}
        # If software is rebuilt or upgraded, the old selection becomes invalid.
        for name,digest in obj['baseline'].items():
            if Path(name).name!=name or sha(root/name)!=digest:return {}
        result={}
        for kind,name in [('joint','site_crr.dll'),('named','sage_observables.dll')]:
            for model,profile in obj['selected'].get(kind,{}).items():
                if profile not in ('o3','avx2_fma','avx2_strict','native_strict'):continue
                d=root/'cpu_profiles'/profile
                files=obj['profiles'][profile]
                if any(Path(n).name!=n or sha(d/n)!=h for n,h in files.items()):continue
                if name in files:result[kind,int(model)]=d/name
        return result
    except (OSError,ValueError,TypeError,KeyError):
        return {}


def selected_library(portable,model=None,kind='joint'):
    portable=Path(portable)
    if model is None or sys.platform!='win32' or getattr(sys,'frozen',False) or os.environ.get('SAGE_PORTABLE_BACKEND','')=='1':
        return portable
    # Benchmark and externally supplied libraries must never be redirected.
    if portable.resolve().parent!=library_directory().resolve():return portable
    return _selection().get((kind,int(model)),portable)
