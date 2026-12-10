"""Atomic JSON replacement with bounded retries for Windows reader locks."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep


def atomic_json(path,value):
    path=Path(path)
    text=json.dumps(value,ensure_ascii=False,indent=2)
    # Close our own handle before replacement. Windows may still have a brief
    # reader/antivirus handle on the destination; never truncate the live file.
    with NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
                            prefix=path.name+'.',suffix='.tmp',delete=False) as f:
        f.write(text)
        temp=Path(f.name)
    try:
        for attempt in range(51):
            try:
                os.replace(temp,path)
                return
            except PermissionError:
                if attempt==50:raise
                sleep(.04)
    finally:
        temp.unlink(missing_ok=True)
