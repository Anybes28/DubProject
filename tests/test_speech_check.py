import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import wave

import numpy as np
from dubstudio.project import Cue,Project
from dubstudio.speech import XttsEngine,synthesize_cached,fit_clip,SAMPLE_RATE,compact_long_pauses,audible_vocalization,export_project,pcm
from dubstudio.speech_check import coverage,sentence_parts
from dubstudio.speech_words import question_blocks
from dubstudio.cosyvoice_runtime import effective_delivery
from tests.test_new_features import tone


class SpeechCheckTests(unittest.TestCase):
    def test_silent_cached_audio_is_regenerated_despite_asr_success(self):
        class FakeEngine(XttsEngine):
            def __init__(self):self.attempts=[]
            def synthesize(self,text,voice,output,reference=None,**kw):
                self.attempts.append(kw['attempt']);tone(output)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);engine=FakeEngine();cancel=threading.Event()
            verifier=SimpleNamespace(check=lambda path,text,cancel:coverage(text,text))
            options=dict(engine=engine,pool=SimpleNamespace(speech_verifier=lambda:verifier),cache_dir=root/'cache')
            project=Project();cue=Cue(0,3,'Угу...')
            synthesize_cached(project,cue,root/'out.wav',cancel,**options)
            cache=next((root/'cache').glob('*.wav'))
            with wave.open(str(cache),'wb') as wav:
                wav.setparams((1,2,24000,0,'NONE',''));wav.writeframes(b'\x00'*48000)
            hit=synthesize_cached(project,cue,root/'out.wav',cancel,**options)
            self.assertFalse(hit)
            self.assertEqual(engine.attempts,[0,0])
            self.assertGreater(float(np.max(np.abs(pcm(root/'out.wav')))),.05)

    def test_quiet_voice_is_not_mistaken_for_silence_during_fitting(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with wave.open(str(root/'quiet.wav'),'wb') as wav:
                wav.setparams((1,2,24000,0,'NONE',''))
                audio=np.sin(np.arange(12000)*2*np.pi*220/24000)*.001
                wav.writeframes((audio*32767).astype('<i2').tobytes())
            fitted,_=fit_clip(root/'quiet.wav',root/'fit.wav',1,1.6,threading.Event())
            self.assertGreater(len(fitted),1000)
            self.assertGreater(float(np.max(np.abs(fitted))),.0005)

    def test_silent_cue_does_not_discard_rest_of_export(self):
        class FakeEngine(XttsEngine):
            def __init__(self):self.attempts=[];self.process=None
            def close(self):pass
            def synthesize(self,text,voice,output,reference=None,**kw):
                self.attempts.append((text,kw['attempt']))
                if text=='Угу...':
                    with wave.open(str(output),'wb') as wav:
                        wav.setparams((1,2,24000,0,'NONE',''));wav.writeframes(b'\x00'*48000)
                else:tone(output,seconds=.5)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);engine=FakeEngine()
            project=Project(duration=4,verify_speech=False,cues=[Cue(0,1,'Угу...'),Cue(2,3,'Привет!')])
            with patch('dubstudio.speech.CACHE_DIR',root/'cache'):
                export_project(project,root/'out',threading.Event(),lambda *args:None,
                               engine=engine,stems=False)
            summary=json.loads((root/'out/export.json').read_text(encoding='utf-8'))
            self.assertFalse(summary['complete'])
            self.assertEqual(summary['missing_speech_count'],1)
            self.assertIn('Угу...',(root/'out/missing-speech.srt').read_text(encoding='utf-8-sig'))
            self.assertEqual(engine.attempts[:3],[('Угу...',i) for i in range(3)])
            audio=pcm(root/'out/dub.wav')
            self.assertFalse(np.any(audio[:48000]))
            self.assertGreater(float(np.max(np.abs(audio[2*48000:3*48000]))),.05)

    def test_fallback_requires_sustained_audio(self):
        self.assertFalse(audible_vocalization(np.zeros(48000),48000))
        click=np.zeros(48000);click[100]=1
        self.assertFalse(audible_vocalization(click,48000))
        self.assertTrue(audible_vocalization(np.ones(4800)*.05,48000))

    def test_asr_vocalization_mismatch_can_be_exported_with_audit(self):
        class FakeEngine(XttsEngine):
            def __init__(self):pass
            def synthesize(self,text,voice,output,reference=None,**kw):tone(output)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cancel=threading.Event()
            verifier=SimpleNamespace(check=lambda path,text,cancel:coverage(text,'Ха-ха!'))
            pool=SimpleNamespace(speech_verifier=lambda:verifier)
            audit={}
            synthesize_cached(Project(),Cue(0,1,'Угу.'),root/'out.wav',cancel,
                              engine_name='cosyvoice',engine=FakeEngine(),pool=pool,cache_dir=root/'cache',
                              allow_unverified=True,verification=audit)
            self.assertTrue((root/'out.wav').is_file())
            self.assertFalse(audit['attempts'][-1]['ok'])
            self.assertTrue(audit['warning'])
            self.assertFalse(list((root/'cache').glob('*.wav')))

    def test_export_continues_with_best_take_and_review_report(self):
        class FakeEngine(XttsEngine):
            def __init__(self):self.attempts=[]
            def synthesize(self,text,voice,output,reference=None,**kw):
                attempt=kw['attempt'];self.attempts.append(attempt)
                tone(output,seconds=1+attempt*.2)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);engine=FakeEngine();cancel=threading.Event()
            results=[coverage('Где яхта?',heard) for heard in ['Где?','Яхта.','Ха-ха.']]
            verifier=SimpleNamespace(check=Mock(side_effect=results))
            pool=SimpleNamespace(speech_verifier=lambda:verifier)
            project=Project(duration=4,cues=[Cue(0,3,'Где яхта?')])
            with patch('dubstudio.speech.CACHE_DIR',root/'cache'):
                export_project(project,root/'out',cancel,lambda *args:None,
                               engine=engine,pool=pool,stems=False)
            self.assertTrue((root/'out/dub.wav').is_file())
            reviews=json.loads((root/'out/speech-review.json').read_text(encoding='utf-8'))
            self.assertEqual(reviews[0]['selected_attempt'],0)
            self.assertEqual(reviews[0]['start'],0)
            self.assertEqual(len(reviews[0]['attempts']),3)
            self.assertIn('ASR',(root/'out/timing.csv').read_text(encoding='utf-8-sig'))
            self.assertFalse(list((root/'cache').rglob('*.wav')))
            self.assertFalse(list(root.rglob('*.best.wav')))

    def test_unverified_silence_still_fails_without_output(self):
        class SilentEngine(XttsEngine):
            def __init__(self):pass
            def synthesize(self,text,voice,output,reference=None,**kw):
                with wave.open(str(output),'wb') as wav:
                    wav.setparams((1,2,24000,0,'NONE',''));wav.writeframes(b'\x00'*48000)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            verifier=SimpleNamespace(check=lambda *args:coverage('Где яхта?',''))
            with self.assertRaises(ValueError):
                synthesize_cached(Project(),Cue(0,3,'Где яхта?'),root/'out.wav',threading.Event(),
                    engine=SilentEngine(),pool=SimpleNamespace(speech_verifier=lambda:verifier),
                    allow_unverified=True,cache_dir=root/'cache')
            self.assertFalse((root/'out.wav').exists())

    def test_questions_are_separated_from_neighbouring_declarations(self):
        text='Я здесь. Шары? Да! Ты уверен?! Идём.'
        self.assertEqual(question_blocks(text,lambda value:[value]),
                         ['Я здесь.','Шары?','Да!','Ты уверен?!','Идём.'])
        self.assertEqual(question_blocks('Да. Идём!',lambda value:[value]),['Да. Идём!'])

    def test_neutral_cosyvoice_questions_get_explicit_delivery(self):
        self.assertEqual(effective_delivery('Шары?','neutral'),'question')
        self.assertEqual(effective_delivery('Ты уверен?','angry'),'angry')
        self.assertEqual(effective_delivery('Идём.','neutral'),'neutral')

    def test_short_asr_variant_passes_without_accepting_missing_words(self):
        self.assertTrue(coverage('Шары?', 'Шарри.')['ok'])
        self.assertFalse(coverage('Шары?', '')['ok'])
        self.assertFalse(coverage('Шары?', 'Привет.')['ok'])
        self.assertFalse(coverage('Осторожно, фургон!', 'Осторожно')['ok'])

    def test_short_asr_variant_does_not_block_synthesis(self):
        class FakeEngine(XttsEngine):
            def __init__(self):self.attempts=[]
            def synthesize(self,text,voice,output,reference=None,**kw):
                self.attempts.append(kw['attempt']);tone(output)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);engine=FakeEngine();cancel=threading.Event()
            verifier=SimpleNamespace(check=lambda path,text,cancel:coverage(text,'Шарри.'))
            pool=SimpleNamespace(speech_verifier=lambda:verifier)
            synthesize_cached(Project(),Cue(0,1,'Шары?'),root/'out.wav',cancel,
                              engine_name='xtts',engine=engine,pool=pool,cache_dir=root/'cache')
            self.assertTrue((root/'out.wav').is_file())
            self.assertEqual(engine.attempts,[0])

    def test_missing_last_word_is_rejected_even_with_high_total_coverage(self):
        result=coverage('Привет! Проверяем голос. Как дела? Осторожно, фургон!',
                        'Привет проверяем голос как дела осторожно')
        self.assertFalse(result['ok'])
        self.assertIn('фургон',result['missing'])
        self.assertTrue(coverage('Осторожно, фургон!','Осторожно фогон')['ok'])

    def test_one_spoken_occurrence_cannot_satisfy_repeated_words(self):
        self.assertFalse(coverage('Сюда! Сюда! Сюда!','Сюда')['ok'])
        self.assertTrue(coverage('Сюда! Сюда! Сюда!','Сюда сюда сюда')['ok'])

    def test_sentence_splitting_never_loses_text(self):
        text='Привет! Проверяем голос. Как дела? Осторожно, фургон!'
        self.assertEqual(' '.join(sentence_parts(text)),text)

    def test_incomplete_synthesis_retries_and_only_verified_audio_is_cached(self):
        class FakeEngine(XttsEngine):
            def __init__(self):self.attempts=[]
            def synthesize(self,text,voice,output,reference=None,**kw):
                self.attempts.append(kw['attempt']);tone(output)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);engine=FakeEngine();cancel=threading.Event()
            verifier=SimpleNamespace(check=Mock(side_effect=[dict(ok=False,missing=['фургон'],heard='Осторожно'),dict(ok=True,missing=[],heard='Осторожно фургон')]))
            pool=SimpleNamespace(speech_verifier=lambda:verifier)
            options=dict(engine_name='xtts',engine=engine,pool=pool,cache_dir=root/'cache')
            p=Project();cue=Cue(0,4,'Осторожно, фургон!')
            self.assertFalse(synthesize_cached(p,cue,root/'out.wav',cancel,**options))
            self.assertEqual(engine.attempts,[0,1])
            audit=json.loads(next((root/'cache').glob('*.check.json')).read_text(encoding='utf-8'))
            self.assertEqual(len(audit['attempts']),2)
            self.assertTrue(synthesize_cached(p,cue,root/'cached.wav',cancel,**options))
            self.assertEqual(engine.attempts,[0,1])
            verifier.check=Mock(return_value=dict(ok=False,missing=['фургон'],heard='Осторожно'))
            with self.assertRaisesRegex(ValueError,'не подтверждён'):
                synthesize_cached(p,Cue(0,4,'Привет, фургон!'),root/'bad.wav',cancel,**options)
            self.assertFalse((root/'bad.wav').exists())
            self.assertEqual(len(list((root/'cache').glob('*.wav'))),1)

    def test_quiet_final_phonemes_are_not_trimmed_by_rms(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            audio=np.r_[np.ones(48000)*.2,np.ones(14400)*.0005].astype('<f4')
            with wave.open(str(root/'raw.wav'),'wb') as out:
                out.setparams((1,2,SAMPLE_RATE,0,'NONE',''))
                out.writeframes((audio*32767).astype('<i2').tobytes())
            fitted,_=fit_clip(root/'raw.wav',root/'fit.wav',3,1.6,threading.Event(),natural=True)
            self.assertGreaterEqual(len(fitted),len(audio)-100)
            self.assertGreater(float(np.max(np.abs(fitted[-2400:-400]))),.0003)
            compacted,saved=compact_long_pauses(np.r_[audio[:48000],np.ones(24000)*.0005,audio[:48000]],SAMPLE_RATE,1)
            self.assertEqual(saved,0)


if __name__=='__main__':unittest.main()
