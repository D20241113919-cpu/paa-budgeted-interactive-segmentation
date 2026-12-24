'''Exact native atomic ownership controls, tested on local real files.'''
import os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from paaeval.atomic_native_seal import seal_no_replace

class NativeSeal(unittest.TestCase):
    def test_same_bytes_one_inode_and_no_source_deletion(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'native.part'
            b=Path(d)/'result.zip'
            body=b'unique unsealed native content'
            a.write_bytes(body)
            r=seal_no_replace(a,b)
            self.assertEqual(a.stat().st_ino,b.stat().st_ino)
            self.assertEqual(a.stat().st_nlink,2)
            self.assertEqual(a.read_bytes(),body)
            self.assertEqual(b.read_bytes(),body)
            self.assertEqual(r['hardlinked_bytes_on_device'],len(body))
            with self.assertRaises(FileExistsError):
                seal_no_replace(a,b)

    def test_existing_or_racing_case_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'native.part'
            b=Path(d)/'result.zip'
            a.write_bytes(b'not the final')
            original=os.link
            def competitor(source,destination,**kwargs):
                b.write_bytes(b'existing intact')
                return original(source,destination,**kwargs)
            with patch('paaeval.atomic_native_seal.os.link',side_effect=competitor), self.assertRaises(FileExistsError):
                seal_no_replace(a,b)
            self.assertEqual(b.read_bytes(),b'existing intact')
            self.assertEqual(a.read_bytes(),b'not the final')
