from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from dubstudio.llm import LocalClient, apply_proposals, fingerprint, local_endpoint, review_subtitles, validate_reply
from dubstudio.media import Cancelled
from dubstudio.project import Cue, Project
from dubstudio.speech import synthesize_cached
from tests.test_new_features import CountingEngine, tone


def reply(index,cue,**changes):
    return dict(id=index,text=cue.text,speaker=cue.speaker,start=cue.start,end=cue.end,remove=False,
                delivery='neutral',delivery_note='',note='',confidence=.95,**changes)


class LocalLlmTests(unittest.TestCase):
    def setUp(self):
        self.project = Project(cues=[Cue(1,3,'Привет!')])
        self.cancel = threading.Event()

    def test_only_loopback_endpoints_are_allowed(self):
        self.assertEqual(local_endpoint('http://localhost:1234/v1'),('127.0.0.1',1234,'/v1'))
        self.assertEqual(local_endpoint('http://[::1]:1234/v1')[0],'::1')
        for url in ('https://api.openai.com/v1','http://192.168.1.1:1234/v1','http://127.0.0.1.example.com/v1',
                    'http://user:pass@127.0.0.1:1234/v1','http://127.0.0.1:1234/v1?redirect=x'):
            with self.assertRaises(ValueError):
                local_endpoint(url)

    def test_structural_changes_are_reviewable_without_automatic_application(self):
        original = self.project.cues[0]
        for rows in ([reply(1,original)],[reply(0,original),reply(0,original)],[],
                     [{**reply(0,original),'start':.5}], [{**reply(0,original),'speaker':'Выдуманный'}]):
            proposals = validate_reply(rows,[0],self.project,{},False)
            self.assertTrue(proposals)
            self.assertTrue(all(not item.selected for item in proposals))
            self.assertEqual(apply_proposals(self.project,proposals,fingerprint(self.project)),[original])
        self.assertEqual(self.project.cues[0],original)

    def test_missing_and_extra_rows_have_explicit_apply_semantics(self):
        project = Project(cues=[Cue(1,2,'Пора идти.'),Cue(2,3,'Пора идти.')])
        rows = [{**reply(0,project.cues[0]),'end':3}]
        proposals = validate_reply(rows,[0,1],project,{},False)
        merged,missing = proposals
        self.assertEqual(missing.action,'missing')
        self.assertFalse(merged.error)
        self.assertEqual(merged.after.end,3)
        digest = fingerprint(project)
        self.assertEqual(len(apply_proposals(project,proposals,digest,merge_duplicates=False)),2)
        merged.selected = True
        self.assertEqual(len(apply_proposals(project,proposals,digest,merge_duplicates=False)),2)
        missing.selected = True
        result = apply_proposals(project,proposals,digest,merge_duplicates=False)
        self.assertEqual(len(result),1)
        self.assertEqual((result[0].start,result[0].end),(1,3))
        extra_rows = [reply(0,project.cues[0]), reply(1,project.cues[1]),
                      {**reply(99,project.cues[1]),'text':'Дополнительная фраза.'}]
        proposals = validate_reply(extra_rows,[0,1],project,{},False)
        added = next(item for item in proposals if item.action == 'add')
        self.assertFalse(added.selected)
        added.selected = True
        self.assertEqual(len(apply_proposals(project,proposals,digest,merge_duplicates=False)),3)
        self.assertEqual(fingerprint(project),digest)

    def test_invalid_row_does_not_discard_valid_neighbor(self):
        project = Project(cues=[Cue(1,2,'Привeт.'),Cue(3,4,'Ответ.')])
        rows = [{**reply(0,project.cues[0]),'text':'Привет.'},
                {**reply(1,project.cues[1]),'start':float('nan')}]
        proposals = validate_reply(rows,[0,1],project,{},False)
        self.assertTrue(proposals[0].selected)
        self.assertTrue(proposals[1].error)
        self.assertIn('NaN',proposals[1].raw_response)
        digest = fingerprint(project)
        result = apply_proposals(project,proposals,digest)
        self.assertEqual(result[0].text,'Привет.')
        self.assertEqual(result[1],project.cues[1])
        proposals[1].selected = True
        with self.assertRaises(ValueError):
            apply_proposals(project,proposals,digest)

    def test_duplicate_ids_and_shifted_numbering_require_review(self):
        project = Project(cues=[Cue(1,2,'Первая.'),Cue(3,4,'Вторая.')])
        for rows in ([reply(0,project.cues[0]),reply(0,project.cues[1])],
                     [reply(1,project.cues[0]),reply(2,project.cues[1])]):
            proposals = validate_reply(rows,[0,1],project,{},False)
            self.assertTrue(all(not item.selected for item in proposals))
            self.assertTrue(any(item.action == 'add' for item in proposals))
            self.assertTrue(any(item.action == 'missing' for item in proposals))

    def test_audio_timing_and_deletions_require_explicit_selection(self):
        cue = self.project.cues[0]
        row = {**reply(0,cue),'start':1.2}
        proposal = validate_reply([row],[0],self.project,{0:{'audio_start':1.2}},True)[0]
        self.assertFalse(proposal.selected)
        deleted = validate_reply([{**reply(0,cue),'remove':True}],[0],self.project,{},False)[0]
        self.assertFalse(deleted.selected)

    def test_apply_is_transactional_and_preserves_original_ocr(self):
        cue = replace(self.project.cues[0],source_text='Диктор: Привeт')
        self.project.cues = [cue]
        digest = fingerprint(self.project)
        proposal = validate_reply([{**reply(0,cue),'text':'Привет!','delivery':'happy'}],[0],self.project,{},False)
        result = apply_proposals(self.project,proposal,digest)
        self.assertEqual(self.project.cues,[cue])
        self.assertEqual(result[0].source_text,cue.source_text)
        self.assertEqual(result[0].delivery,'happy')
        self.project.cues[0] = replace(cue,text='Другая реплика')
        with self.assertRaisesRegex(ValueError,'изменились'):
            apply_proposals(self.project,proposal,digest)

    def test_batches_do_not_send_full_giant_project(self):
        project = Project(cues=[Cue(index*3,index*3+2,'Привет') for index in range(1000)])
        requests = []
        class FakeClient:
            def models(self,cancel): return ['local-test']
            def request(self,method,route,cancel,payload):
                requests.append(payload)
                data = json.loads(payload['messages'][1]['content'])
                rows = [reply(row['id'],project.cues[row['id']]) for row in data['subtitles']]
                return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'cues':rows})}}]}
        proposals = review_subtitles(project,list(range(10,24)),self.cancel,lambda *args:None,client=FakeClient())
        self.assertEqual(len(proposals),14)
        self.assertEqual(len(requests),3)
        for request in requests:
            data = json.loads(request['messages'][1]['content'])
            self.assertLessEqual(len(data['subtitles']),6)
            self.assertLessEqual(len(data['context']),4)
            self.assertEqual(request['reasoning_effort'],'none')

    def test_partial_batch_does_not_discard_other_batches(self):
        project = Project(cues=[Cue(i*3,i*3+2,'Привeт.') for i in range(8)])
        requests = []
        class FakeClient:
            def models(self,cancel): return ['local-test']
            def request(self,method,route,cancel,payload):
                data = json.loads(payload['messages'][1]['content'])
                indices = [row['id'] for row in data['subtitles']]
                requests.append(indices)
                if len(requests) == 1:
                    indices = indices[:-1]
                rows = [{**reply(i,project.cues[i]),'text':'Привет.'} for i in indices]
                return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'cues':rows})}}]}
        proposals = review_subtitles(project,list(range(8)),self.cancel,lambda *args:None,client=FakeClient())
        self.assertEqual(len(requests),2)
        self.assertEqual(len(proposals),8)
        self.assertTrue(all(not p.selected for p in proposals[:6]))
        self.assertTrue(all(p.selected for p in proposals[6:]))
        self.assertEqual(proposals[5].action,'missing')
        result = apply_proposals(project,proposals,fingerprint(project))
        self.assertEqual(len(result),8)
        self.assertEqual(result[0].text,'Привeт.')
        self.assertEqual(result[-1].text,'Привет.')

    def test_real_http_client_and_prompt_cancellation(self):
        entered = threading.Event()
        release = threading.Event()
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_GET(self):
                entered.set()
                if self.path.endswith('/chat/completions'):
                    release.wait(3)
                encoded = json.dumps({'data':[{'id':'local-model'},{'id':'text-embedding-model'}]}).encode()
                try:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(encoded)
                except (BrokenPipeError,ConnectionResetError): pass
        server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            client = LocalClient(f'http://127.0.0.1:{server.server_port}/v1')
            self.assertEqual(client.models(self.cancel),['local-model'])
            entered.clear()
            outcome = []
            def call():
                try: client.request('GET','/chat/completions',self.cancel)
                except Exception as error: outcome.append(error)
            caller = threading.Thread(target=call)
            caller.start()
            self.assertTrue(entered.wait(2))
            started = time.perf_counter()
            self.cancel.set()
            caller.join(timeout=1)
            self.assertFalse(caller.is_alive())
            self.assertIsInstance(outcome[0],Cancelled)
            self.assertLess(time.perf_counter()-started,1)
        finally:
            release.set()
            server.shutdown(); server.server_close()

    def test_delivery_changes_cosyvoice_cache_not_spoken_text(self):
        class DeliveryEngine(CountingEngine):
            def synthesize(self,text,voice,output,reference=None,style=None,delivery='neutral'):
                self.calls += 1
                self.last = text,delivery
                tone(output)
        engine = DeliveryEngine()
        project = Project(engine='cosyvoice')
        cue = Cue(1,3,'Привет!',delivery_note='Это не нужно произносить')
        with tempfile.TemporaryDirectory() as temp:
            options = dict(engine=engine,cache_dir=Path(temp)/'cache')
            path = Path(temp)/'out.wav'
            self.assertFalse(synthesize_cached(project,cue,path,self.cancel,**options))
            self.assertTrue(synthesize_cached(project,cue,path,self.cancel,**options))
            cue.delivery = 'happy'
            self.assertFalse(synthesize_cached(project,cue,path,self.cancel,**options))
            self.assertEqual(engine.last,('Привет!','happy'))


if __name__ == '__main__':
    unittest.main()
