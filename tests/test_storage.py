from pathlib import Path
import os
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from dubstudio.cache import TextCache
from dubstudio.ocr import OcrEnginePool
from dubstudio.storage import clear_cache,inventory,prune_cache,save_settings


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
    def tearDown(self):
        self.temp.cleanup()
    def file(self,name,mb=.001):
        path = self.root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('wb') as output:
            output.truncate(int(mb*1048576))
        return path

    def test_explicit_cleanup_preserves_models_samples_projects_exports(self):
        cached = [self.file('data/cache/speech/test.wav'),self.file('data/cache/proxies/test.mp4'),self.file('data/cache/ocr.sqlite3')]
        keep = [self.file(name) for name in ('models/cosyvoice3/llm.pt','models/samples/reference.wav',
            'project.dub.json','exports/dub.wav','data/voice-library.json','data/cache/proxies/project.dub.json')]
        result = clear_cache(['speech','proxies','ocr'],self.root)
        self.assertEqual(result['removed'],3)
        self.assertTrue(all(not path.exists() for path in cached))
        self.assertTrue(all(path.exists() for path in keep))

    def test_lru_budget_and_age_do_not_remove_pinned_or_test_files(self):
        save_settings(32,14,self.root)
        oldest = self.file('data/cache/speech/old.wav',20)
        pinned = self.file('data/cache/proxies/active.mp4',20)
        tests = self.file('workspace/validation-upgrade/output.wav',40)
        os.utime(oldest,(time.time()-100,time.time()-100))
        prune_cache(self.root,protected=[pinned])
        self.assertFalse(oldest.exists())
        self.assertTrue(pinned.exists())
        self.assertTrue(tests.exists())
        expired = self.file('data/cache/speech/expired.wav')
        os.utime(expired,(0,0))
        prune_cache(self.root,protected=[pinned])
        self.assertFalse(expired.exists())
        clear_cache(['tests'],self.root)
        self.assertFalse(tests.exists())

    def test_link_outside_workspace_is_never_followed(self):
        with tempfile.TemporaryDirectory() as external:
            target = Path(external)/'precious.wav'
            target.write_bytes(b'keep')
            folder = self.root/'data/cache/speech'
            folder.mkdir(parents=True)
            try:
                (folder/'linked.wav').symlink_to(target)
            except OSError:
                self.skipTest('Creating symlinks is unavailable')
            self.assertEqual(inventory(self.root)['speech'],[])
            clear_cache(['speech'],self.root)
            self.assertEqual(target.read_bytes(),b'keep')

    def test_sqlite_cache_is_compacted_and_remains_readable(self):
        path = self.root/'cache.sqlite3'
        cache = TextCache(path)
        cache.max_bytes = 32768
        for index in range(100):
            cache.put(str(index),'Тестовый текст '*200,.9)
        cache.close()
        self.assertLessEqual(path.stat().st_size,32768)
        cache = TextCache(path)
        self.assertIsNotNone(cache.get('99'))
        cache.close()

    def test_model_pool_keeps_engine_until_manual_release(self):
        pool = OcrEnginePool()
        with patch('dubstudio.ocr.make_engine',side_effect=lambda mode:object()) as create:
            self.assertIs(pool.get('subtitle'),pool.get('subtitle'))
            self.assertEqual(create.call_count,1)
            pool.clear()
            pool.get('subtitle')
            self.assertEqual(create.call_count,2)


if __name__ == '__main__':
    unittest.main()
