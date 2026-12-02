from pathlib import Path
import json
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

from dubstudio.project import Cue, Project
from dubstudio.ocr import recognize
from dubstudio.samples import add_sample, export_dataset, load_library, save_library, select_reference
from dubstudio.speech import EnginePool, mixed_blocks, synthesize_cached, export_project, pcm, fit_with_reference
from dubstudio.training import validate_training_job


def tone(path, seconds=2):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1,2,24000,0,"NONE",""))
        wav.writeframes((np.sin(np.arange(int(seconds*24000))*2*np.pi*220/24000)*8000).astype("<i2").tobytes())


class CountingEngine:
    cache_identity = "test-engine-v1"
    def __init__(self):
        self.calls = 0
        self.closed = False
    def synthesize(self, text, voice, output, reference=None, style=None):
        self.calls += 1
        tone(output)
    def close(self):
        self.closed = True


class NewFeatureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cancel = threading.Event()
    def tearDown(self):
        self.temp.cleanup()

    def test_exact_ocr_cache_skips_engine_but_keeps_punctuation_and_absolute_time(self):
        calls = []
        def fake_engine(image, **kwargs):
            value = int(image[0,0,0])
            calls.append(value)
            return SimpleNamespace(txts=("Да!" if value else "Да.",), scores=(.99,),
                                   boxes=np.array([[[0,0],[20,0],[20,20],[0,20]]]))
        def stream(*args):
            for index in range(10):
                image = np.zeros((120,100,3), dtype=np.uint8)
                if index >= 5:
                    image[0,0,0] = 1  # Even one changed pixel forces a new OCR result.
                yield 10+index*.2, 12, image
        cache = self.root/"ocr.sqlite3"
        with patch("dubstudio.ocr.stream_regions", stream), patch("dubstudio.ocr.make_engine", return_value=fake_engine):
            stats = {}
            cues = recognize("not-needed", [0,0,1,1], .2, self.cancel, lambda *args:None,
                             start=10, end=12, cache_path=cache, stats=stats)
        self.assertEqual(len(calls), 2)
        self.assertEqual([cue.text for cue in cues], ["Да.","Да!"])
        self.assertEqual(cues[0].start, 10)
        self.assertEqual(cues[-1].end, 12)
        with patch("dubstudio.ocr.stream_regions", stream), patch("dubstudio.ocr.make_engine", side_effect=AssertionError("cache should avoid engine loading")):
            repeat = recognize("not-needed", [0,0,1,1], .2, self.cancel, lambda *args:None, start=10,end=12,cache_path=cache)
        self.assertEqual(cues, repeat)

    def test_speech_cache_text_and_reference_invalidation_force_and_timing_reuse(self):
        engine = CountingEngine()
        project = Project()
        cue = Cue(1,4,"Привет")
        options = dict(engine=engine,cache_dir=self.root/"cache")
        self.assertFalse(synthesize_cached(project,cue,self.root/"a.wav",self.cancel,**options))
        cue.start, cue.end = 20, 25
        self.assertTrue(synthesize_cached(project,cue,self.root/"b.wav",self.cancel,**options))
        self.assertEqual(engine.calls,1)
        cue.text = "Изменённый текст"
        self.assertFalse(synthesize_cached(project,cue,self.root/"c.wav",self.cancel,**options))
        synthesize_cached(project,cue,self.root/"d.wav",self.cancel,force=True,**options)
        self.assertEqual(engine.calls,3)

    def test_pool_keeps_models_and_closes_them_explicitly(self):
        pool = EnginePool()
        engine = CountingEngine()
        with patch("dubstudio.speech.create_engine", return_value=engine) as create:
            self.assertIs(pool.get("piper",Project(),self.cancel), pool.get("piper",Project(),self.cancel))
            self.assertEqual(create.call_count,1)
        pool.close()
        self.assertTrue(engine.closed)

    def test_sample_library_roundtrip_and_training_export(self):
        source = self.root/"source.wav"
        tone(source)
        sample = add_sample("Тест",source,"Точная расшифровка",self.cancel,lambda *args:None,
                            end=2, verified=True, library_root=self.root/"samples")
        project = Project(voice_samples={"Тест":[sample]})
        library = self.root/"library.json"
        save_library(project,library)
        loaded = Project()
        load_library(loaded,library)
        self.assertEqual(project.voice_samples,loaded.voice_samples)
        ref = select_reference(loaded,"Тест","Привет!","f5")
        self.assertEqual(ref["text"],"Точная расшифровка")
        dataset = export_dataset(loaded,"Тест",self.root/"dataset",self.cancel,lambda *args:None)
        manifest = json.loads((dataset/"manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["samples"]),1)
        self.assertTrue(Path(manifest["samples"][0]["audio_path"]).is_file())
        with wave.open(manifest["samples"][0]["audio_path"]) as wav:
            self.assertEqual((wav.getframerate(),wav.getnchannels(),wav.getsampwidth()),(24000,1,2))
        with self.assertRaises(ValueError):
            export_dataset(loaded,"Тест",dataset,self.cancel,lambda *args:None)

    def test_reference_selection_excludes_unverified_and_respects_emotion_and_manual_choice(self):
        source = self.root/"source.wav"
        tone(source)
        base = dict(path=str(source),text="Тест",enabled=True,verified=True,quality=3,duration=3)
        project = Project(voice_samples={"Тест":[dict(base,id="one",emotion="neutral"),
            dict(base,id="two",emotion="question"),dict(base,id="bad",quality=5,verified=False)]})
        self.assertEqual(select_reference(project,"Тест","Как дела?","f5")["id"],"two")
        project.sample_selection["Тест"] = "one"
        self.assertEqual(select_reference(project,"Тест","Как дела?","f5")["id"],"one")
        self.assertEqual(select_reference(project,"Тест","Да","xtts"),[str(source)])

    def test_mixer_has_bounded_blocks_for_multi_hour_timeline(self):
        blocks = mixed_blocks([],12*3600*48000,self.cancel,block_size=4800)
        for _ in range(3):
            self.assertEqual(next(blocks).nbytes,4800*4)
        blocks.close()

    def test_training_rejects_vulkan_inference_artifact(self):
        for name in ("python.exe","model.tmod","vocab.txt"):
            (self.root/name).touch()
        job = dict(python=str(self.root/"python.exe"),checkpoint=str(self.root/"model.tmod"),vocab=str(self.root/"vocab.txt"))
        with self.assertRaisesRegex(ValueError,".pt/.safetensors"):
            validate_training_job(job)

    def test_compact_export_does_not_render_multi_hour_silence(self):
        project = Project(duration=36000,cues=[Cue(18000,18003,"Привет")])
        result = export_project(project,self.root/"compact",self.cancel,lambda *args:None,
                                engine=CountingEngine(),stems=False,selection=(18000,18005))
        self.assertEqual(len(pcm(result/"dub.wav")),5*48000)
        metadata = json.loads((result/"export.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["timeline_start"],18000)
        with self.assertRaisesRegex(ValueError,"пересекает"):
            export_project(project,self.root/"partial",self.cancel,lambda *args:None,
                           engine=CountingEngine(),selection=(18001,18005))

    def test_reference_fit_preserves_source_leading_pause(self):
        raw = self.root/'raw.wav'
        source = self.root/'reference.wav'
        tone(raw, seconds=1)
        tone(source, seconds=1)
        with wave.open(str(source),'rb') as wav:
            data = wav.readframes(wav.getnframes())
        with wave.open(str(source),'wb') as wav:
            wav.setparams((1,2,24000,0,'NONE',''))
            wav.writeframes(bytes(24000*2)+data+bytes(24000*2))
        fitted,factor,offset,gain = fit_with_reference(raw,self.root/'fit.wav',3,2,self.cancel,source)
        self.assertAlmostEqual(offset,.96,places=2)
        self.assertGreater(len(fitted),24000)
        self.assertLessEqual(offset+len(fitted)/48000,3)
        self.assertTrue(.5 <= gain <= 2)

    def test_cosyvoice_reference_priority_and_manual_override(self):
        folder = self.root/'models/f5-russian/voices'
        folder.mkdir(parents=True)
        original = folder/'profile.wav'
        tone(original)
        (folder/'profile.json').write_text(json.dumps({'audio':'profile.wav','text':'Исходный текст'}),encoding='utf-8')
        project = Project(f5_source=str(self.root),f5_voices={'Тест':'profile'},references={'Тест':str(original)})
        selected = select_reference(project,'Тест','Привет','cosyvoice')
        self.assertEqual(selected['text'],'Исходный текст')
        manual = self.root/'manual.wav'
        tone(manual)
        project.references['Тест'] = str(manual)
        with self.assertRaisesRegex(ValueError,'язык'):
            select_reference(project,'Тест','Привет','cosyvoice')
        project.allow_cross_language_reference=True
        self.assertEqual(select_reference(project,'Тест','Привет','cosyvoice'),str(manual))
        project.voice_samples['Тест'] = [dict(id='library',path=str(original),text='Проверенная запись',enabled=True,verified=True)]
        self.assertEqual(select_reference(project,'Тест','Привет','cosyvoice')['id'],'library')


if __name__ == "__main__":
    unittest.main()
