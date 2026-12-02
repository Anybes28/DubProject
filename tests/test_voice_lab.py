import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from dubstudio.project import Cue, Project
from dubstudio.samples import audio_metrics, eligible_samples, save_library, save_voice_profiles, sync_shared_library
from tests.test_new_features import tone
from voice_lab.service import candidate_segments, collect_bank, make_variants, profile_id, similarity_scores
from voice_lab.service import russian_reference
from types import SimpleNamespace
import shutil
from dubstudio.samples import select_reference
from voice_lab.cleanup_worker import spectrum,waveform
import numpy as np


class VoiceLabTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.cancel=threading.Event()
    def tearDown(self):
        self.temp.cleanup()

    def test_collection_avoids_mixed_turns_and_low_confidence(self):
        p=Project(cues=[Cue(0,4,'a','A'),Cue(2,5,'b','B'),Cue(6,9,'c','A'),Cue(10,13,'d','A',confidence=.4)])
        self.assertEqual([r['start'] for r in candidate_segments(p)], [6])

    def test_speaker_cluster_uses_verified_anchors(self):
        rows=[{'embedding':[1,0]},{'embedding':[0,1]}]
        scores=similarity_scores(rows,[{'verified':True,'embedding':[1,0]}])
        self.assertEqual(scores,[1,0])

    def collect(self, *, count=2):
        video=self.root/'source.mkv';video.touch()
        p=Project(video=str(video),cues=[Cue(n*5,n*5+3,'Русский перевод','A') for n in range(count)])
        def extract(source,track,path,cancel,start,duration,**kw):tone(path,2+start/100)
        def analyze(items,*args,**kw):
            return [dict(id=i['id'],text='Actual English words.',language='en',language_probability=.99,
                         avg_logprob=-.2,no_speech_prob=.01,speech_ratio=.9,embedding=[1.,0.]) for i in items]
        with patch('voice_lab.service.extract_reference',side_effect=extract):
            result=collect_bank(p,self.cancel,lambda *a:None,analyzer=analyze,cleanup=False,library_root=self.root/'samples')
        return p,result,extract,analyze

    def test_collection_keeps_real_transcript_and_deduplicates(self):
        p,r,extract,analyze=self.collect()
        self.assertEqual(r.report['automatic'],2)
        self.assertTrue(all(s['text']=='Actual English words.' and s['verified'] for s in r.samples['A']))
        self.assertTrue(all(s['source_subtitle']=='Русский перевод' for s in r.samples['A']))
        p.voice_samples=r.samples
        with patch('voice_lab.service.extract_reference',side_effect=extract):
            again=collect_bank(p,self.cancel,lambda *a:None,analyzer=analyze,cleanup=False,library_root=self.root/'samples')
        self.assertEqual(again.report['added'],0)
        self.assertEqual(again.report['duplicates'],2)

    def test_single_unanchored_clip_is_pending(self):
        _,r,_,_=self.collect(count=1)
        self.assertEqual(r.report['pending'],1)
        self.assertFalse(r.samples['A'][0]['enabled'])

    def test_variant_preserves_duration_and_skips_duplicate_variant(self):
        p,r,_,_=self.collect(count=1);p.voice_samples=r.samples
        original=r.samples['A'][0]
        variant=make_variants(p,'A',2,1,self.cancel,lambda *a:None,library_root=self.root/'samples')
        self.assertEqual(len(variant.samples['A']),1)
        row=variant.samples['A'][0]
        self.assertLess(abs(audio_metrics(row['path'])['duration']-original['duration']),.12)
        self.assertEqual(row['text'],original['text'])
        p.voice_samples['A'].extend(variant.samples['A'])
        again=make_variants(p,'A',2,1,self.cancel,lambda *a:None,library_root=self.root/'samples')
        self.assertEqual(again.report['added'],0)

    def test_saved_removals_and_active_variants_sync_to_dubbing(self):
        wav=self.root/'ref.wav';tone(wav)
        a=dict(id='old',path=str(wav),verified=True,enabled=True)
        b=dict(id='new',path=str(wav),verified=True,enabled=True,variant_profile=profile_id(2,1))
        saved=Project(voice_samples={'A':[b]},voice_variant_selection={'A':b['variant_profile']})
        bank=self.root/'bank.json';profiles=self.root/'profiles.json'
        save_library(saved,bank);save_voice_profiles(saved,['A'],profiles)
        p=Project(voice_samples={'A':[a]},sample_selection={'A':'old'})
        self.assertEqual(sync_shared_library(p,bank,profiles),['A'])
        self.assertEqual(p.sample_selection['A'],'auto')
        self.assertEqual(eligible_samples(p,'A'),[b])
        saved.voice_samples['A']=[];save_library(saved,bank)
        sync_shared_library(p,bank,profiles)
        self.assertEqual(eligible_samples(p,'A'),[])

    def test_cancel_does_not_leave_audio_files(self):
        self.cancel.set()
        with self.assertRaises(Exception):self.collect()
        self.assertEqual(list((self.root/'samples').glob('*.wav')),[])

    def test_russian_selection_excludes_foreign_and_unknown_samples(self):
        wav=self.root/'ref.wav';tone(wav)
        base=dict(path=str(wav),verified=True,enabled=True,quality=5)
        p=Project(voice_samples={'A':[dict(base,id='en',language='en',text='Hello!'),
                                    dict(base,id='ru',language='ru',text='Привет!',quality=2)]})
        self.assertEqual(select_reference(p,'A','Как дела?','f5')['id'],'ru')
        p.sample_selection['A']='en'
        with self.assertRaisesRegex(ValueError,'другой язык'):select_reference(p,'A','Как дела?','f5')
        p.allow_cross_language_reference=True
        self.assertEqual(select_reference(p,'A','Как дела?','f5')['id'],'en')

    def test_cleanup_stft_preserves_stereo_phase_and_amplitude(self):
        rng=np.random.default_rng(42)
        audio=rng.normal(0,.1,(2,8192)).astype(np.float32)
        restored=waveform(spectrum(audio),8192)
        np.testing.assert_allclose(restored,audio,atol=2e-6)

    def test_russian_conversion_keeps_original_and_requires_review(self):
        target=self.root/'english.wav';tone(target,3)
        sample=dict(id='english',path=str(target),text='Hello there',language='en',enabled=True,verified=True,
                    cleanup='mdx-kim2-gtcrn-v1',variant_profile='variant')
        p=Project(f5_source=str(self.root/'missing'),voice_samples={'A':[sample]})
        calls=[]
        def synth(base,cue,path,*args,**kw):
            self.assertNotIn('A',base.voice_samples)
            self.assertFalse(base.allow_cross_language_reference)
            calls.append(cue.text);tone(path,3)
        converter=SimpleNamespace(convert_voice=lambda src,ref,out:shutil.copyfile(src,out))
        pool=SimpleNamespace(get=lambda *args:converter,speech_verifier=lambda:SimpleNamespace(check=lambda *args:dict(ok=True,heard='Русская фраза')))
        with patch('dubstudio.speech.synthesize_cached',side_effect=synth):
            result=russian_reference(p,'A','Проверяем русское произношение!',self.cancel,lambda *a:None,pool=pool,library_root=self.root/'samples')
        row=result.samples['A'][0]
        self.assertEqual(row['language'],'ru')
        self.assertEqual(row['text'],calls[0])
        self.assertFalse(row['enabled']);self.assertFalse(row['verified'])
        self.assertEqual(row['conversion_parent'],'english')
        self.assertEqual(p.voice_samples,{'A':[sample]})
        self.assertTrue(target.is_file())

    def test_raw_source_style_is_not_reintroduced_for_russian_synthesis(self):
        from dubstudio.speech import synthesize_cached
        styles=[]
        def synth(text,voice,out,reference=None,style=None):
            styles.append(style);tone(out)
        engine=SimpleNamespace(synthesize=synth)
        raw=self.root/'foreign.wav';tone(raw)
        p=Project()
        synthesize_cached(p,Cue(0,4,'Русская фраза.'),self.root/'out.wav',self.cancel,
                          engine_name='xtts',engine=engine,style=raw,cache_dir=self.root/'cache')
        self.assertEqual(styles,[None])


if __name__=='__main__':unittest.main()
