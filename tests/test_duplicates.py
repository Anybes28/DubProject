from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from dubstudio.dialogue import cast_dialogue, collapse_duplicates
from dubstudio.llm import Proposal, apply_proposals, fingerprint
from dubstudio.project import Cue, Project, read_srt, write_srt


class DuplicateTests(unittest.TestCase):
    def example(self):
        text = 'А вдруг браслет сработает, пока меня нет?'
        return [Cue(587.7, 587.9, 'Сюда.', 'Маттиа'),
                *[Cue(start, end, text, 'Лусия') for start, end in
                  [(588.3, 588.5), (588.5, 588.7), (588.7, 588.9), (588.9, 589.9)]],
                Cue(590.1, 591.5, 'Да расслабься.', 'Маттиа')]

    def test_screenshot_becomes_one_interval_without_mutation(self):
        cues = self.example()
        original = [replace(cue) for cue in cues]
        result, removed = collapse_duplicates(cues)
        self.assertEqual(removed, 3)
        self.assertEqual(len(result), 3)
        self.assertEqual((result[1].start, result[1].end), (588.3, 589.9))
        self.assertEqual(cues, original)
        again, removed = collapse_duplicates(result)
        self.assertEqual(again, result)
        self.assertEqual(removed, 0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'merged.srt'
            write_srt(result, path)
            self.assertIn('00:09:48,300 --> 00:09:49,900', path.read_text(encoding='utf-8-sig'))
            self.assertEqual(len(read_srt(path)), 3)

    def test_distinct_utterances_are_preserved(self):
        cue = Cue(1, 2, 'Да?', 'Лусия')
        for other in (replace(cue, start=2.2, end=3),
                      replace(cue, start=2, end=3, speaker='Маттиа'),
                      replace(cue, start=2, end=3, text='Да!'),
                      replace(cue, start=2, end=3, delivery='whisper')):
            result, removed = collapse_duplicates([cue, other])
            self.assertEqual(result, [cue, other])
            self.assertEqual(removed, 0)
        interrupted = [cue, Cue(1.5, 1.8, 'Нет.', 'Маттиа'), replace(cue, start=2, end=3)]
        self.assertEqual(collapse_duplicates(interrupted), (interrupted, 0))

    def test_missing_full_stop_in_middle_of_screenshot_sequence(self):
        cues = [Cue(587.1,587.5,'Сюда.','Маттиа'),Cue(587.5,587.7,'Сюда','Маттиа'),
                Cue(587.7,587.9,'Сюда.','Маттиа')]
        result, removed = collapse_duplicates(cues,max_gap=2)
        self.assertEqual(removed,2)
        self.assertEqual((result[0].start,result[0].end,result[0].text),(587.1,587.9,'Сюда.'))
        self.assertEqual(cues[1].text,'Сюда')
        reversed_punctuation = [Cue(0,1,'Сюда'),Cue(1,2,'Сюда.')]
        self.assertEqual(collapse_duplicates(reversed_punctuation)[0][0].text,'Сюда.')
        for text in ('Сюда?', 'Сюда!', 'Сюда...', 'Сюда…', 'Туда.'):
            self.assertEqual(collapse_duplicates([Cue(0,1,'Сюда.'),Cue(1,2,text)])[1],0)

    def test_small_gap_overlap_and_metadata(self):
        cue = Cue(1, 2, 'Одна реплика.', 'Лусия', .9, 'Лусия: Одна реплика.')
        following = replace(cue, start=2.1, end=3, confidence=.7,
                            text='Одна  реплика.', llm_note='Исправлены пробелы')
        result, removed = collapse_duplicates([cue, following])
        self.assertEqual(removed, 1)
        self.assertEqual(result[0].end, 3)
        self.assertEqual(result[0].confidence, .7)
        self.assertEqual(result[0].source_text, cue.source_text)
        self.assertEqual(result[0].llm_note, following.llm_note)
        nested = replace(cue, start=1.5, end=1.8)
        self.assertEqual(collapse_duplicates([cue, nested])[0][0].end, 2)

    def test_user_gap_and_time_interval_preserve_other_cues(self):
        cues = [Cue(0,1,'Да.'), Cue(1.3,2,'Да.'),
                Cue(5,6,'Нет.'), Cue(6.3,7,'Нет.')]
        self.assertEqual(collapse_duplicates(cues)[1], 0)
        result, removed = collapse_duplicates(cues, max_gap=.5, time_range=(5,7))
        self.assertEqual(removed, 1)
        self.assertEqual(result[:2], cues[:2])
        self.assertEqual((result[-1].start,result[-1].end),(5,7))
        # A cue crossing a boundary must not be changed by this operation.
        self.assertEqual(collapse_duplicates(cues,max_gap=.5,time_range=(5.5,7)), (cues,0))
        for gap in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                collapse_duplicates(cues,max_gap=gap)
        with self.assertRaises(ValueError):
            collapse_duplicates(cues,time_range=(5,4))

    def test_gap_is_saved_and_used_by_llm(self):
        project = Project(duplicate_gap=.5,cues=[Cue(0,1,'Да.'),Cue(1.3,2,'Да.')])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'project.dub.json'
            project.save(path)
            project = Project.load(path)
        self.assertEqual(project.duplicate_gap,.5)
        proposals = [Proposal(i,c,replace(c),False,.9,'') for i,c in enumerate(project.cues)]
        self.assertEqual(len(apply_proposals(project,proposals,fingerprint(project))),1)
        self.assertEqual(len(apply_proposals(project,proposals,fingerprint(project),max_gap=.1)),2)

    def test_ocr_cleanup_merges_canonical_speaker_and_text(self):
        project = Project()
        project.voices['Лусия'] = next(iter(project.voices.values()))
        project.aliases['Лусия'] = ['Lucia']
        cues = [Cue(1, 1.2, 'Лусия: «Пора идти.» [шум]'),
                Cue(1.2, 2, 'Lucia: Пора идти. (тихо)')]
        result, _, stats = cast_dialogue(cues, project)
        self.assertEqual(stats['merged'], 1)
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0].start, result[0].end), (1, 2))
        self.assertEqual(result[0].speaker, 'Лусия')

    def test_llm_merges_only_approved_rows_and_can_be_disabled(self):
        project = Project(cues=self.example())
        digest = fingerprint(project)
        proposals = [Proposal(i, cue, replace(cue), False, .99, '')
                     for i, cue in enumerate(project.cues)]
        self.assertEqual(len(apply_proposals(project, proposals, digest)), 3)
        self.assertEqual(len(apply_proposals(project, proposals, digest, merge_duplicates=False)), 6)
        proposals[2].selected = False
        result = apply_proposals(project, proposals, digest)
        self.assertEqual(len(result), 5)
        self.assertEqual(result[2], project.cues[2])
        # A partial review must leave all unrelated rows untouched.
        self.assertEqual(len(apply_proposals(project, proposals[:1], digest)), 6)
        self.assertEqual(fingerprint(project), digest)


if __name__ == '__main__':
    unittest.main()
