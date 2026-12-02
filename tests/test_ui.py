from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dubstudio.app import Studio
from dubstudio.project import Cue


class EditorTests(unittest.TestCase):
    def test_autobuild_launch_captures_unsaved_text_and_selected_track(self):
        self.app.project.video='current-video.mkv'
        self.app.project.audio_track=1
        self.app.project.cues=[Cue(4,7,'Несохранённая новая реплика','Джейсон')]
        with patch('voice_lab.autobuild.launch') as launch:
            self.app.auto_build_voices()
        snapshot=launch.call_args.args[0]
        self.assertEqual(snapshot.video,'current-video.mkv')
        self.assertEqual(snapshot.audio_track,1)
        self.assertEqual(snapshot.cues[0].text,'Несохранённая новая реплика')
        self.assertIsNot(snapshot,self.app.project)

    def test_lab_results_are_private_until_explicit_save(self):
        from voice_lab.ui import VoiceLab
        from voice_lab.service import BankResult
        from dubstudio.project import Project
        self.app.project=Project(cues=[Cue(0,3,'Тест','A')])
        lab=VoiceLab(self.app)
        sample=dict(id='new',path='test.wav',text='Hello',language='en',verified=True,enabled=True)
        result=BankResult({'A':[sample]},dict(pitch=0,duplicates=0,rejected=[],added=1,automatic=1,pending=0),'variant')
        try:
            with patch('voice_lab.service.save_library') as automatic:
                lab.done(result)
                automatic.assert_not_called()
            self.assertNotIn('A',self.app.project.voice_samples)
            self.assertEqual(lab.project.voice_samples['A'],[sample])
            with patch('voice_lab.ui.save_library') as save,patch('voice_lab.ui.save_voice_profiles'),patch('voice_lab.ui.sync_shared_library'):
                lab.save_voices()
                self.assertEqual(save.call_args.args[0].voice_samples,{'A':[sample]})
            self.assertFalse(lab.pending)
        finally:lab.destroy()

    def test_sample_editor_in_lab_does_not_autosave_shared_bank(self):
        from voice_lab.ui import VoiceLab,DraftHost
        from dubstudio.sample_ui import SampleLibrary
        lab=VoiceLab(self.app)
        dialog=SampleLibrary(DraftHost(lab),'A',autosave=False,on_change=lab.mark_pending)
        try:
            with patch('dubstudio.sample_ui.save_library') as save:
                dialog.persist()
                save.assert_not_called()
            self.assertIn('A',lab.pending)
            self.assertNotIn('A',self.app.project.voice_samples)
        finally:dialog.destroy();lab.destroy()

    def setUp(self):
        self.app = Studio()
        self.app.withdraw()
        self.app.update()

    def tearDown(self):
        self.app.scratch.cleanup()
        self.app.destroy()

    def test_profile_roundtrip_keeps_video_track_and_range(self):
        self.app.project.video = "example.mp4"
        self.app.project.duration = 120
        self.app.project.audio_track = 2
        self.app.range_start.set(20)
        self.app.range_end.set(30)
        self.app.project.crop = [.1, .6, .9, .95]
        self.app.pattern.set("Жёлтые субтитры")
        self.app.text_pattern.set("[А-Яа-яЁё]")
        with tempfile.TemporaryDirectory() as temp, patch("dubstudio.app.ROOT", Path(temp)), patch("dubstudio.app.simpledialog.askstring", return_value="Игра"):
            self.app.save_profile()
            self.assertTrue((Path(temp)/"data"/"ocr-profiles.json").is_file())
            self.app.project.crop = [0, 0, 1, 1]
            self.app.pattern.set("Без фильтра")
            self.app.apply_profile()
            self.assertEqual(self.app.project.crop, [.1, .6, .9, .95])
            self.assertEqual(self.app.pattern.get(), "Жёлтые субтитры")
            self.assertEqual(self.app.project.audio_track, 2)
            self.assertEqual(self.app.range_start.get(), 20)
            self.assertEqual(self.app.range_end.get(), 30)

    def test_editor_commits_when_changing_selection(self):
        self.app.project.cues = [Cue(0, 2, "Первый", source_text="Диктор: Первый"), Cue(3, 5, "Второй")]
        self.app.refresh_table(0)
        self.app.update()
        self.app.text.delete("1.0", "end")
        self.app.text.insert("1.0", "Исправленный текст")
        self.app.table.selection_set("1")
        self.app.update()
        self.assertEqual(self.app.project.cues[0].text, "Исправленный текст")
        self.assertEqual(self.app.project.cues[0].source_text, "Диктор: Первый")
        self.assertEqual(self.app.current_index, 1)

    def test_cosyvoice_selection_persists_in_project(self):
        self.assertIn('CosyVoice',self.app.engine['values'][3])
        self.app.engine.current(3)
        self.app.sync_settings()
        self.assertEqual(self.app.project.engine,'cosyvoice')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'project.dub.json'
            self.app.project.save(path)
            from dubstudio.project import Project
            loaded = Project.load(path)
            self.assertEqual(loaded.engine,'cosyvoice')

    def test_editor_preserves_llm_metadata_and_review_can_be_undone(self):
        from dataclasses import replace
        from dubstudio.llm import Proposal, fingerprint
        from dubstudio.llm_ui import ReviewDialog
        cue = Cue(1,3,'Привет!',delivery='happy',delivery_note='Радостная подача',llm_note='Правка OCR')
        self.app.project.cues = [cue]
        self.app.refresh_table(0)
        self.app.update()
        self.app.commit_editor()
        self.assertEqual(self.app.project.cues[0].llm_note,'Правка OCR')
        proposal = Proposal(0,cue,replace(cue,text='Привет, друг!'),False,.9,'Тест')
        dialog = ReviewDialog(self.app,[proposal],fingerprint(self.app.project))
        dialog.update()
        dialog.apply()
        self.app.update()
        self.assertEqual(self.app.project.cues[0].text,'Привет, друг!')
        self.app.undo_llm()
        self.app.update()
        self.assertEqual(self.app.project.cues[0],cue)

    def test_existing_duplicates_and_llm_duplicates_can_be_undone(self):
        from dataclasses import replace
        from dubstudio.llm import Proposal, fingerprint
        from dubstudio.llm_ui import ReviewDialog
        from tests.test_duplicates import DuplicateTests
        self.app.deiconify()
        self.app.geometry('1180x800')
        self.app.update()
        button = next(b for b in self.app.buttons if b.cget('text') == 'Схлопнуть дубли')
        parent = button.master
        bottom = button.winfo_rooty() + button.winfo_height()
        while parent is not None:
            self.assertLessEqual(bottom, parent.winfo_rooty() + parent.winfo_height())
            parent = parent.master
        original = DuplicateTests().example()
        self.app.project.cues = original
        self.app.refresh_table(0)
        self.app.update()
        self.app.collapse_cues()
        self.app.update()
        self.assertEqual(len(self.app.project.cues), 3)
        self.assertIn('3', self.app.status.get())
        self.app.undo_llm()
        self.app.update()
        self.assertEqual(self.app.project.cues, original)
        proposals = [Proposal(i, cue, replace(cue), False, .99, '')
                     for i, cue in enumerate(original)]
        dialog = ReviewDialog(self.app, proposals, fingerprint(self.app.project))
        dialog.update()
        self.assertTrue(dialog.merge_duplicates.get())
        self.assertLessEqual(dialog.info.winfo_rooty()+dialog.info.winfo_height(),
                             dialog.winfo_rooty()+dialog.winfo_height())
        dialog.apply()
        self.app.update()
        self.assertEqual(len(self.app.project.cues), 3)
        self.app.undo_llm()
        self.app.update()
        self.assertEqual(self.app.project.cues, original)

    def test_partial_llm_response_has_diff_and_explicit_deletion(self):
        from dubstudio.llm import fingerprint, validate_reply
        from dubstudio.llm_ui import ReviewDialog
        from tests.test_llm import reply
        original = [Cue(1,2,'Пoра идти.'),Cue(2,3,'Пора идти.'),Cue(3,4,'Ответ')]
        self.app.project.cues = original
        self.app.refresh_table(0)
        self.app.update()
        rows = [{**reply(0,original[0]),'text':'Пора идти.','end':3},
                {**reply(2,original[2]),'text':'Ответ.'}]
        proposals = validate_reply(rows,[0,1,2],self.app.project,{},False)
        dialog = ReviewDialog(self.app,proposals,fingerprint(self.app.project))
        dialog.update()
        self.assertIn('3 → 2',dialog.info.cget('text'))
        self.assertTrue(dialog.before_text.tag_ranges('removed'))
        self.assertTrue(dialog.text.tag_ranges('added'))
        self.assertTrue(all(not p.selected for p in proposals))
        self.assertEqual(dialog.table.item('1')['values'][2],'Пропущена')
        for item in proposals:
            item.selected = True
        dialog.apply()
        self.app.update()
        self.assertEqual(len(self.app.project.cues),2)
        self.assertEqual(self.app.project.cues[0].end,3)
        self.assertEqual(self.app.project.cues[-1].text,'Ответ.')
        self.app.undo_llm()
        self.app.update()
        self.assertEqual(self.app.project.cues,original)

    def test_invalid_llm_row_requires_manual_repair_before_enabling(self):
        from dubstudio.llm import fingerprint, validate_reply
        from dubstudio.llm_ui import ReviewDialog
        from tests.test_llm import reply
        cue = Cue(1,2,'Привет.')
        self.app.project.cues = [cue]
        self.app.refresh_table(0)
        self.app.update()
        proposals = validate_reply([{**reply(0,cue),'start':-10}],[0],self.app.project,{},False)
        dialog = ReviewDialog(self.app,proposals,fingerprint(self.app.project))
        dialog.update()
        with self.assertRaises(ValueError):
            dialog.toggle()
        dialog.text.delete('1.0','end')
        dialog.text.insert('1.0','Привет!')
        dialog.save()
        self.assertFalse(proposals[0].error)
        self.assertTrue(proposals[0].selected)
        dialog.apply()
        self.app.update()
        self.assertEqual(self.app.project.cues[0].text,'Привет!')

    def test_cleanup_dialog_uses_custom_interval_and_gap(self):
        from dubstudio.duplicates_ui import DuplicateDialog
        original = [Cue(0,1,'Да.'),Cue(1.3,2,'Да.'),Cue(5,6,'Нет.'),Cue(6.3,7,'Нет.')]
        self.app.project.cues = original
        self.app.refresh_table(0)
        self.app.update()
        dialog = DuplicateDialog(self.app)
        dialog.update()
        dialog.scope.set('Указанный интервал')
        dialog.start.set('00:00:05,000')
        dialog.end.set('00:00:07,000')
        dialog.gap.set('0,5')
        dialog.apply()
        self.app.update()
        self.assertEqual(len(self.app.project.cues),3)
        self.assertEqual(self.app.project.cues[:2],original[:2])
        self.assertEqual(self.app.project.duplicate_gap,.5)
        self.app.undo_llm()
        self.app.update()
        self.assertEqual(self.app.project.cues,original)
        self.app.range_start.set(0)
        self.app.range_end.set(2)
        dialog = DuplicateDialog(self.app)
        dialog.scope.set('Диапазон маркеров видео')
        dialog.apply()
        self.app.update()
        self.assertEqual(len(self.app.project.cues),3)
        self.assertEqual(self.app.project.cues[-2:],original[-2:])

    def test_final_auto_apply_has_undo_and_persistent_journal(self):
        from dubstudio.finalize import FinalResult
        from dubstudio.final_ui import apply_final_result
        from dubstudio.llm import fingerprint
        original = [Cue(0,1,'Сюда.'),Cue(1,2,'Сюда')]
        self.app.project.cues = original
        self.app.refresh_table(0)
        self.app.update()
        report = dict(source_fingerprint=fingerprint(self.app.project),before_count=2,after_count=1,
                      changes=[],frames_sent=0,skipped=[],warnings=[],new_speakers=[],model='test')
        result = FinalResult([Cue(0,2,'Сюда.')],report)
        apply_final_result(self.app,result)
        self.app.update()
        self.assertEqual(len(self.app.project.cues),1)
        self.assertEqual(self.app.project.llm_final_log['after_count'],1)
        self.app.undo_llm()
        self.app.update()
        self.assertEqual(self.app.project.cues,original)
        self.assertTrue(self.app.project.llm_final_log['undone'])

    def test_llm_settings_default_final_mode_can_be_saved_without_running(self):
        from dubstudio.llm_ui import LlmDialog
        dialog = LlmDialog(self.app)
        dialog.update()
        self.assertTrue(dialog.final_mode.get())
        self.assertTrue(dialog.after_ocr.get())
        dialog.use_frames.set(False)
        dialog.translate_foreign.set(False)
        dialog.save_settings()
        self.assertFalse(self.app.project.llm_use_frames)
        self.assertFalse(self.app.project.llm_translate_foreign)
        dialog.destroy()

    def test_ocr_runs_final_stage_only_when_enabled(self):
        import threading
        self.app.project.video = 'fake.mp4'
        self.app.project.duration = 10
        self.app.range_end.set(10)
        def synchronous(operation, done, **kwargs):
            done(operation(threading.Event(),lambda *args:None))
        with patch.object(self.app,'task',side_effect=synchronous), \
             patch('dubstudio.app.recognize',return_value=[Cue(1,2,'Джейсон: Привет!')]), \
             patch('dubstudio.app.messagebox.askyesno',return_value=True), \
             patch.object(self.app,'start_final_llm') as final:
            self.app.project.llm_after_ocr = True
            self.app.start_ocr()
            self.assertEqual(len(self.app.project.cues),1)
            final.assert_called_once_with([0])
            final.reset_mock()
            self.app.project.llm_after_ocr = False
            self.app.start_ocr()
            final.assert_not_called()


if __name__ == "__main__":
    unittest.main()
