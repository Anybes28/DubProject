import copy
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from dubstudio.dialogue import key
from dubstudio.project import Cue,Project
from tests.test_new_features import tone
from voice_lab.autobuild import Registry,atomic,read,run_project,canonical_project,new_video
from voice_lab.service import BankResult


class AutoBuildTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.registry=Registry(self.root)
        self.video=self.root/'video.mkv';self.video.touch()
        self.project=Project(video=str(self.video),duration=30,f5_source=str(self.root/'old-engine'),
            voices={'A':'ru_RU-denis-medium','B':'ru_RU-irina-medium'},f5_voices={'A':'a','B':'b'},
            cues=[Cue(0,3,'Раз','A'),Cue(4,7,'Два','A'),Cue(10,13,'Три','B'),Cue(15,18,'Четыре','B')])
        self.registry.samples.mkdir(parents=True)
        self.old=self.registry.samples/'old.wav';tone(self.old)
        self.old_row=dict(id='old',path=str(self.old),text='Исходная речь',language='ru',enabled=True,verified=True)
        atomic(self.registry.bank,{'A':[self.old_row],'B':[self.old_row]})
        atomic(self.registry.profiles,{'A':'original','B':'original'})
        self.calls=[];self.fail={'B'}
    def tearDown(self):self.temp.cleanup()

    def collect(self,project,cancel,progress,**options):
        name=options['speakers'][0];self.calls.append(name)
        self.assertTrue(options['cleanup']);self.assertFalse(project.voice_samples)
        folder=Path(options['library_root']);folder.mkdir(parents=True)
        rows=[]
        for n in range(2):
            wav=folder/f'english-{n}.wav';tone(wav)
            rows.append(dict(id=f'en-{n}',path=str(wav),text='Actual English',language='en',enabled=True,verified=True,
                             start=n*4,end=n*4+3,cleanup='mdx',source_subtitle='Русский перевод'))
        return BankResult({name:rows},{},'source')

    def convert(self,project,name,phrase,cancel,progress,**options):
        if name in self.fail:raise ValueError('Не подтверждено последнее слово')
        self.assertTrue(project.verify_speech)
        folder=Path(options['library_root']);folder.mkdir(parents=True)
        identifier=uuid.uuid4().hex;wav=folder/f'{identifier}.wav';tone(wav,3)
        row=dict(id=identifier,path=str(wav),text=phrase,language='ru',enabled=False,verified=False,
                 conversion_parent='en-0',speech_checks=[dict(ok=True)],variant_profile='source')
        return BankResult({name:[row]},{},'source')

    def run_build(self,project=None,**options):
        return run_project(project or self.project,'input.dub.json',registry=self.registry,collector=self.collect,
                           converter=self.convert,progress=lambda m:None,**options)

    def test_backup_replacement_incremental_retry_and_no_english_persistence(self):
        original=copy.deepcopy(self.project)
        first=self.run_build()
        self.assertEqual(first['updated'],['A']);self.assertEqual(first['failed'][0]['speaker'],'B')
        self.assertEqual(self.project,original)
        bank=read(self.registry.bank)
        self.assertEqual(len(bank['A']),1);self.assertEqual(bank['A'][0]['language'],'ru')
        self.assertNotEqual(bank['A'][0]['id'],'old')
        self.assertEqual(bank['B'],[self.old_row])
        self.assertTrue(self.old.exists())  # B still references the shared original.
        self.assertEqual(set(self.registry.completed()),{key('A')})
        backup=Path(first['backup']);manifest=read(backup/'manifest.json')
        self.assertTrue(any(f['source']==str(self.old.resolve()) for f in manifest['files']))
        self.assertFalse(list(backup.glob('auto-voice-*')))
        self.assertFalse(list(backup.rglob('english-*.wav')))
        self.fail.clear();self.calls.clear()
        second_project=copy.deepcopy(self.project);second_project.video=str(self.root/'video2.mkv');Path(second_project.video).touch()
        second=self.run_build(second_project)
        self.assertEqual(self.calls,['B']);self.assertEqual(second['updated'],['B'])
        self.assertEqual(set(self.registry.completed()),{key('A'),key('B')})
        self.assertFalse(self.old.exists())
        self.calls.clear();self.run_build(second_project)
        self.assertFalse(self.calls)

    def test_restore_recovers_original_samples_and_incremental_state(self):
        self.fail.clear();result=self.run_build()
        self.assertFalse(self.old.exists())
        self.registry.restore(result['backup'])
        self.assertTrue(self.old.exists())
        self.assertEqual(read(self.registry.bank),{'A':[self.old_row],'B':[self.old_row]})
        self.assertFalse(self.registry.completed())

    def test_interrupted_commit_rolls_forward_from_journal(self):
        backup=self.registry.backup(self.project)
        wav=self.registry.samples/'new.wav';tone(wav)
        row=dict(id='new',path=str(wav),text='Русская речь',language='ru',enabled=True,verified=True,
                 speech_checks=[dict(ok=True)],variant_profile='new')
        real_atomic=atomic
        def interrupted(path,value):
            if Path(path)==self.registry.profiles:raise OSError('simulated crash')
            real_atomic(path,value)
        with patch('voice_lab.autobuild.atomic',side_effect=interrupted):
            with self.assertRaises(OSError):self.registry.commit('A',row,backup,'project',self.video,0)
        self.assertTrue(self.registry.transaction.exists());self.assertTrue(wav.exists())
        self.registry.recover()
        self.assertFalse(self.registry.transaction.exists())
        self.assertEqual(read(self.registry.bank)['A'],[row])
        self.assertEqual(self.registry.completed()[key('A')]['sample_id'],'new')

    def test_failed_or_foreign_conversion_never_replaces_voice(self):
        self.fail.clear()
        def foreign(*args,**kw):
            result=self.convert(*args,**kw);result.samples[args[1]][0]['language']='en';return result
        report=run_project(self.project,'project',registry=self.registry,collector=self.collect,converter=foreign,progress=lambda m:None)
        self.assertFalse(report['updated']);self.assertEqual(len(report['failed']),2)
        self.assertEqual(read(self.registry.bank)['A'],[self.old_row]);self.assertFalse(self.registry.completed())

    def test_aliases_and_ocr_lookalikes_share_one_character(self):
        p=Project(cues=[Cue(0,3,'a','Джейсон Дюваль'),Cue(4,7,'b','Мaттиa'),Cue(8,11,'c','VRil Донни')])
        result=canonical_project(p)
        self.assertEqual([c.speaker for c in result.cues],['Джейсон','Маттиа','Донни'])
        self.assertEqual(p.cues[1].speaker,'Мaттиa')

    def test_new_video_uses_its_own_ocr_cues(self):
        capture=SimpleNamespace(isOpened=lambda:True,get=lambda prop:30,release=lambda:None)
        with patch('cv2.VideoCapture',return_value=capture),patch('voice_lab.autobuild.audio_tracks',return_value=['Dialogue']),patch('dubstudio.ocr.recognize',return_value=[Cue(2,5,'A: Новый текст','Диктор',.99,'A: Новый текст')]):
            result=new_video(self.project,self.video,threading.Event(),lambda m:None)
        self.assertEqual(len(result.cues),1);self.assertEqual(result.cues[0].text,'Новый текст')
        self.assertEqual(len(self.project.cues),4)

    def test_bad_f5_pronunciation_can_retry_with_piper_without_changing_assignments(self):
        self.fail.clear();seen=[]
        def needs_piper(project,name,*args,**kwargs):
            seen.append((name,name in project.f5_voices))
            if name in project.f5_voices:raise ValueError('Неполная русская речь')
            return self.convert(project,name,*args,**kwargs)
        report=run_project(self.project,'project',registry=self.registry,collector=self.collect,
                           converter=needs_piper,progress=lambda m:None,only=['A'])
        self.assertEqual(report['updated'],['A'])
        self.assertEqual(seen,[('A',True),('A',False)])
        self.assertEqual(self.project.f5_voices['A'],'a')


if __name__=='__main__':unittest.main()
