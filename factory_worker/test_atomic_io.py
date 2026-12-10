import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .atomic_io import atomic_json


class AtomicJsonTests(unittest.TestCase):
    def test_temporary_reader_lock_preserves_last_good_file_and_retries(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'status.json'
            atomic_json(path,{'episode':3})
            real_replace=os.replace
            attempts=[]
            def locked_replace(src,dst):
                attempts.append(1)
                self.assertEqual(json.loads(path.read_text()),{'episode':3})
                if len(attempts)<3:raise PermissionError('Windows reader holds the destination')
                return real_replace(src,dst)
            with patch('factory_worker.atomic_io.os.replace',side_effect=locked_replace),patch('factory_worker.atomic_io.sleep'):
                atomic_json(path,{'episode':4,'phase':'训练'})
            self.assertEqual(len(attempts),3)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['episode'],4)
            self.assertEqual(list(Path(folder).glob('*.tmp')),[])

    def test_persistent_failure_remains_visible_and_keeps_old_status(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'status.json'
            atomic_json(path,{'episode':3})
            with patch('factory_worker.atomic_io.os.replace',side_effect=PermissionError('Persistent failure')) as replace,patch('factory_worker.atomic_io.sleep'):
                with self.assertRaises(PermissionError):atomic_json(path,{'episode':4})
            self.assertEqual(replace.call_count,51)
            self.assertEqual(json.loads(path.read_text()),{'episode':3})
            self.assertEqual(list(Path(folder).glob('*.tmp')),[])


if __name__=='__main__':unittest.main()
