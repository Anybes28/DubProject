import json
from pathlib import Path
import tempfile
import threading
import unittest
import wave

import numpy as np

from dubstudio.project import Cue,Project
from dubstudio.speech import compact_long_pauses,export_project,fit_with_reference,pcm,speech_window
from tests.test_new_features import CountingEngine,tone


class NaturalTimingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.cancel=threading.Event()
    def tearDown(self):
        self.temp.cleanup()

    def test_borrowing_gap_does_not_move_later_starts(self):
        p=Project(duration=20,cues=[Cue(1,1.4,'Коротко.'),Cue(4,5,'Следующая.')])
        slot,next_start=speech_window(p,p.cues[0])
        self.assertAlmostEqual(slot,2.4)
        self.assertEqual(next_start,4)
        self.assertEqual(p.cues[1].start,4)
        p.natural_timing=False
        self.assertAlmostEqual(speech_window(p,p.cues[0])[0],.4)

    def test_short_subtitle_exports_all_speech_and_keeps_absolute_next_start(self):
        p=Project(duration=5,cues=[Cue(1,1.4,'Длинная фраза.'),Cue(1.8,2.8,'Ответ.')])
        result=export_project(p,self.root/'result',self.cancel,lambda *a:None,engine=CountingEngine(),stems=False)
        import csv
        with (result/'timing.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f,delimiter=';'))
        self.assertLessEqual(float(rows[0]['speed']),1.35)
        self.assertGreater(float(rows[0]['overlap_next_seconds']),0)
        self.assertAlmostEqual(float(rows[1]['audio_start']),1.8)
        self.assertEqual(len(pcm(result/'dub.wav')),5*48000)

    def test_reference_activity_does_not_force_compression_in_natural_mode(self):
        raw=self.root/'raw.wav'; ref=self.root/'ref.wav'
        tone(raw,seconds=2);tone(ref,seconds=.5)
        with wave.open(str(ref),'rb') as w: data=w.readframes(w.getnframes())
        with wave.open(str(ref),'wb') as w:
            w.setparams((1,2,24000,0,'NONE',''));w.writeframes(bytes(24000*2)+data+bytes(24000*2))
        fitted,factor,offset,gain=fit_with_reference(raw,self.root/'fit.wav',3.5,1.6,self.cancel,ref,natural=True)
        self.assertAlmostEqual(factor,1)
        self.assertAlmostEqual(offset,.96,places=2)
        self.assertGreater(len(fitted)/48000,1.8)

    def test_only_long_silent_gaps_are_compacted(self):
        sound=np.ones(48000,dtype=np.float32)*.1
        audio=np.r_[sound,np.zeros(48000),sound]
        shortened,saved=compact_long_pauses(audio,48000,2.3)
        self.assertGreater(saved,.6)
        self.assertGreaterEqual(len(shortened),2.18*48000)
        self.assertEqual(np.count_nonzero(shortened),np.count_nonzero(audio))
        unchanged,saved=compact_long_pauses(audio,48000,4)
        self.assertEqual(saved,0)
        self.assertEqual(len(unchanged),len(audio))

    def test_full_export_extends_final_wav_instead_of_cutting_words(self):
        p=Project(duration=1,cues=[Cue(.6,1,'Длинная реплика.')])
        result=export_project(p,self.root/'tail',self.cancel,lambda *a:None,engine=CountingEngine(),stems=False)
        self.assertGreater(len(pcm(result/'dub.wav')),48000)
        metadata=json.loads((result/'export.json').read_text(encoding='utf-8'))
        self.assertGreater(metadata['duration'],1)

    def test_selected_range_is_never_silently_truncated(self):
        p=Project(duration=10,cues=[Cue(1,1.4,'Длинная реплика.')])
        with self.assertRaisesRegex(ValueError,'Расширьте'):
            export_project(p,self.root/'selection',self.cancel,lambda *a:None,engine=CountingEngine(),stems=False,selection=(1,1.4))
        self.assertFalse((self.root/'selection').exists())


if __name__=='__main__':unittest.main()
