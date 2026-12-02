from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import threading
import unittest

from dubstudio.finalize import finalize_subtitles, make_batches, speaker_names, validate_groups
from dubstudio.llm import fingerprint
from dubstudio.media import Cancelled
from dubstudio.project import Cue, Project


def output(cue, **changes):
    return dict(start=cue.start,end=cue.end,text=cue.text,speaker=cue.speaker,
                delivery=cue.delivery,delivery_note=cue.delivery_note,**changes)


def group(ids, outputs, confidence=.95):
    return dict(source_ids=ids,outputs=outputs,confidence=confidence,reason='Проверенная правка')


class FakeClient:
    def __init__(self, groups):
        self.groups = groups
        self.requests = []

    def models(self,cancel):
        return ['test-local']

    def request(self,method,route,cancel,payload):
        self.requests.append(payload)
        groups = [] if 'Сейчас отдельная проверка перевода' in payload['messages'][0]['content'] else self.groups
        return {'choices':[{'message':{'content':json.dumps({'groups':groups})}}]}


class FinalizeTests(unittest.TestCase):
    def setUp(self):
        self.cancel = threading.Event()
        self.project = Project(llm_use_frames=False,cues=[Cue(0,1,'Бrатан!'),Cue(1,2,'Братан!'),Cue(3,5,'Attenzione, фургон!')])

    def test_explicit_groups_merge_and_translate_without_mutation(self):
        p = self.project
        groups = [group([0,1],[{**output(p.cues[0]),'end':2,'text':'Братан!'}]),
                  group([2],[{**output(p.cues[2]),'text':'Осторожно, фургон!'}])]
        before = fingerprint(p)
        result = finalize_subtitles(p,[0,1,2],self.cancel,lambda *a:None,client=FakeClient(groups))
        self.assertEqual(len(result.cues),2)
        self.assertEqual(result.cues[0].end,2)
        self.assertEqual(result.cues[1].text,'Осторожно, фургон!')
        self.assertEqual(fingerprint(p),before)
        self.assertEqual(len(result.report['changes']),2)

    def test_omitted_rows_are_kept_and_invalid_neighbors_do_not_drop_valid_edits(self):
        p = self.project
        groups = [group([99],[output(p.cues[0])]),group([2],[{**output(p.cues[2]),'text':'Осторожно, фургон!'}])]
        result = finalize_subtitles(p,[0,1,2],self.cancel,lambda *a:None,client=FakeClient(groups))
        self.assertEqual(result.cues[:2],p.cues[:2])
        self.assertEqual(len(result.report['skipped']),1)
        self.assertEqual(result.cues[-1].text,'Осторожно, фургон!')

    def test_empty_deletions_overlap_conflicts_and_unconfirmed_times_are_rejected(self):
        p = self.project
        cases = [[group([2],[])],
                 [group([2],[output(p.cues[2])]),group([2],[output(p.cues[2])])],
                 [group([2],[{**output(p.cues[2]),'end':9}])],
                 [group([2],[{**output(p.cues[2]),'start':float('nan')}])]]
        for groups in cases:
            accepted,skipped = validate_groups(groups,[0,1,2],p,['Диктор'])
            self.assertFalse(accepted)
            self.assertEqual(len(skipped),len(groups))

    def test_different_people_and_intervening_dialogue_cannot_be_collapsed(self):
        p = Project(cues=[Cue(0,1,'Привет!','А'),Cue(1,2,'Привет!','Б')],voices={'А':'x','Б':'y'})
        accepted,_ = validate_groups([group([0,1],[{**output(p.cues[0]),'end':2}])],[0,1],p,['А','Б'])
        self.assertFalse(accepted)
        p = Project(duplicate_gap=2,cues=[Cue(0,1,'Привет!'),Cue(1,2,'Ответ.'),Cue(2,3,'Привет!')])
        accepted,_ = validate_groups([group([0,2],[{**output(p.cues[0]),'end':3}])],[0,2],p,['Диктор'])
        self.assertFalse(accepted)

    def test_second_label_is_preserved_instead_of_deleted_with_duplicate(self):
        p = Project(cues=[Cue(0,1,'Где они?','Донни'),Cue(1,2,'Где они? Контакт «Дюжины»: Они в пути.','Донни',source_text='Донни: Где они?\nКонтакт «Дюжины»: Они в пути.')],voices={'Донни':'x'})
        names = speaker_names(p,[0,1])
        self.assertIn('Контакт «Дюжины»',names)
        accepted,_ = validate_groups([group([0,1],[{**output(p.cues[0]),'end':2}])],[0,1],p,names)
        self.assertFalse(accepted)
        outputs = [{**output(p.cues[0]),'end':2},{**output(p.cues[1]),'text':'Они в пути.','speaker':'Контакт «Дюжины»'}]
        accepted,skipped = validate_groups([group([0,1],outputs)],[0,1],p,names)
        self.assertEqual(len(accepted),1)
        self.assertFalse(skipped)

    def test_simultaneous_split_with_zero_length_uses_observed_interval(self):
        p = Project(cues=[Cue(1,1.2,'Первая. Второй: Вторая.','Первый',source_text='Первый: Первая.\nВторой: Вторая.')],voices={'Первый':'x','Второй':'y'})
        outputs = [{**output(p.cues[0]),'text':'Первая.'},
                   {**output(p.cues[0]),'start':1.2,'end':1.2,'text':'Второй: Вторая.','speaker':'Второй'}]
        accepted,skipped = validate_groups([group([0],outputs)],[0],p,['Первый','Второй'])
        self.assertFalse(skipped)
        result = accepted[0][1]
        self.assertEqual(result[1].text,'Вторая.')
        self.assertEqual((result[1].start,result[1].end),(1,1.2))
        self.assertLessEqual(result[1].confidence,.7)

    def test_low_confidence_is_retained_and_journal_survives_save(self):
        p = self.project
        client = FakeClient([group([2],[{**output(p.cues[2]),'text':'Опасность!'}],confidence=.5)])
        result = finalize_subtitles(p,[2],self.cancel,lambda *a:None,client=client)
        self.assertEqual(result.cues,p.cues)
        self.assertEqual(len(result.report['skipped']),1)
        p.llm_final_log = result.report
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'project.dub.json'
            p.save(path)
            restored = Project.load(path)
            self.assertEqual(restored.llm_final_log,p.llm_final_log)

    def test_vision_rejection_falls_back_to_text_and_reports_it(self):
        p = self.project
        p.video = 'fake.mp4'
        p.llm_use_frames = True
        class NoVision(FakeClient):
            def request(self,method,route,cancel,payload):
                if isinstance(payload['messages'][1]['content'],list):
                    raise ValueError('LM Studio HTTP 400: image input unsupported')
                return super().request(method,route,cancel,payload)
        client = NoVision([])
        result = finalize_subtitles(p,[0,1,2],self.cancel,lambda *a:None,client=client,
                                   frame_provider=lambda *args:'data:image/jpeg;base64,test')
        self.assertEqual(result.report['frames_sent'],0)
        self.assertIn('только по тексту',result.report['warnings'][0])
        self.assertIsInstance(client.requests[0]['messages'][1]['content'],str)

    def test_images_are_bounded_and_only_for_suspect_rows(self):
        p = self.project
        p.video = 'fake.mp4'
        p.llm_use_frames = True
        client = FakeClient([])
        result = finalize_subtitles(p,[0,1,2],self.cancel,lambda *a:None,client=client,
                                   frame_provider=lambda *args:'data:image/jpeg;base64,test')
        self.assertLessEqual(result.report['frames_sent'],2)
        self.assertGreater(result.report['frames_sent'],0)
        self.assertIsInstance(client.requests[0]['messages'][1]['content'],list)

    def test_batches_keep_duplicate_cluster_together_and_bound_context(self):
        p = Project(cues=[Cue(i*3,i*3+2,f'Разная фраза номер {i}') for i in range(25)])
        batches = make_batches(p,list(range(25)))
        self.assertEqual(sum(map(len,batches)),25)
        self.assertLessEqual(max(map(len,batches)),18)
        client = FakeClient([])
        finalize_subtitles(p,list(range(25)),self.cancel,lambda *a:None,client=client)
        for payload in client.requests:
            data = json.loads(payload['messages'][1]['content'])
            self.assertLessEqual(len(data['context']),4)
            self.assertTrue(data['translate_foreign'])

    def test_cancellation_never_applies_partial_output(self):
        self.cancel.set()
        with self.assertRaises(Cancelled):
            finalize_subtitles(self.project,[0],self.cancel,lambda *a:None,client=FakeClient([]))


if __name__ == '__main__':
    unittest.main()
