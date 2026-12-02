import json
from pathlib import Path
import tempfile
import threading
import unittest
import wave

import numpy as np

from dubstudio.media import atempo_chain, audio_tracks, extract_reference, run_ffmpeg
from dubstudio.ocr import SubtitleCollector
from dubstudio.project import Cue, Project, read_srt, write_srt
from dubstudio.speech import activity_bounds, export_project, pcm
from dubstudio.dialogue import apply_cast, cast_dialogue, clean_text
from dubstudio.ocr import filter_image, filter_text


class ToneEngine:
    def __init__(self, seconds=0.4):
        self.seconds = seconds

    def synthesize(self, text, voice, output, reference=None, style=None):
        rate = 24000
        data = (np.sin(2*np.pi*440*np.arange(round(rate*self.seconds))/rate)*8000).astype("<i2")
        with wave.open(str(output), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(data.tobytes())


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.cancel = threading.Event()

    def tearDown(self):
        self.directory.cleanup()

    def test_srt_cp1251_multiline_and_roundtrip(self):
        path = self.root / "русский.srt"
        path.write_bytes("1\r\n00:00:01,250 --> 00:00:03,000\r\nПривет!\r\nКак дела?\r\n".encode("cp1251"))
        cues = read_srt(path)
        self.assertEqual(cues[0].text, "Привет!\nКак дела?")
        write_srt(cues, path)
        self.assertEqual(path.read_bytes()[:3], b"\xef\xbb\xbf")
        self.assertEqual(cues, read_srt(path))
        path.write_text("1\n00:00:02,000 --> 00:00:01,000\nОшибка", encoding="utf-8")
        with self.assertRaises(ValueError):
            read_srt(path)

    def test_ocr_transitions_and_repeated_caption_after_gap(self):
        collector = SubtitleCollector()
        for time, text in [(0, ""), (.2, "Привет"), (.4, "Привет"), (.6, ""), (.8, ""), (1, "Привет"), (1.2, "Привет")]:
            collector.add(time, text, .95)
        cues = collector.finish(1.4)
        self.assertEqual(len(cues), 2)
        self.assertAlmostEqual(cues[0].start, .1)
        self.assertAlmostEqual(cues[0].end, .5)
        self.assertAlmostEqual(cues[1].start, .9)

    def test_exact_timeline_overlaps_and_stems(self):
        project = Project(duration=5, voices={"А": "fake", "Б": "fake"},
                          cues=[Cue(1, 2, "Привет", "А"), Cue(1.1, 2.2, "Ответ", "Б"), Cue(3, 4, "Пока", "А")])
        result = export_project(project, self.root / "out", self.cancel, lambda *args: None, engine=ToneEngine())
        audio = pcm(result / "dub.wav")
        self.assertEqual(len(audio), 5*48000)
        self.assertTrue(np.all(audio[:48000] == 0))
        self.assertGreater(np.max(np.abs(audio[48001:60000])), .05)
        self.assertTrue(np.all(audio[round(2.3*48000):3*48000] == 0))
        self.assertTrue(np.all(audio[round(4.1*48000):] == 0))
        self.assertEqual(len(list(result.glob("voice-*.wav"))), 2)
        with wave.open(str(result / "dub.wav"), "rb") as wav:
            self.assertEqual((wav.getframerate(), wav.getsampwidth(), wav.getnchannels()), (48000, 3, 2))
        self.assertEqual(len(read_srt(result / "subtitles.ru.srt")), 3)

    def test_speed_limit_fails_without_partial_export(self):
        project = Project(natural_timing=False,cues=[Cue(1, 1.2, "Слишком длинная реплика")])
        with self.assertRaisesRegex(ValueError, "Реплика 1"):
            export_project(project, self.root / "out", self.cancel, lambda *args: None, engine=ToneEngine(2))
        self.assertFalse((self.root / "out").exists())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_time_stretch_preserves_pitch(self):
        project = Project(natural_timing=False,cues=[Cue(.5, 1.5, "Темп")])
        result = export_project(project, self.root / "out", self.cancel, lambda *args: None,
                                engine=ToneEngine(1.5), max_speed=1.8, stems=False)
        audio = pcm(result / "dub.wav")[25000:65000]
        dominant = np.argmax(abs(np.fft.rfft(audio))) * 48000 / len(audio)
        self.assertAlmostEqual(dominant, 440, delta=3)
        self.assertEqual(len(pcm(result / "dub.wav")), 72000)

    def test_selected_audio_track(self):
        path = self.root / "two-tracks.mkv"
        run_ffmpeg(["-f", "lavfi", "-i", "sine=frequency=220:duration=2", "-f", "lavfi", "-i", "sine=frequency=880:duration=2",
                    "-map", "0:a", "-map", "1:a", "-c:a", "pcm_s16le", str(path)])
        self.assertEqual(len(audio_tracks(str(path))), 2)
        output = self.root / "reference.wav"
        extract_reference(str(path), 1, output)
        data = pcm(output, rate=16000)
        dominant = np.argmax(abs(np.fft.rfft(data))) * 16000 / len(data)
        self.assertAlmostEqual(dominant, 880, delta=2)

    def test_reference_activity_keeps_outer_pauses(self):
        source = self.root / "reference.wav"
        data = np.zeros(48000, dtype="<i2")
        data[16000:32000] = (np.sin(2*np.pi*220*np.arange(16000)/16000)*10000).astype("<i2")
        with wave.open(str(source), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(data.tobytes())
        project = Project(video=str(source), duration=3, cues=[Cue(0, 3, "Пауза")])
        result = export_project(project, self.root / "out", self.cancel, lambda *args: None,
                                engine=ToneEngine(.3), follow_reference=True, stems=False)
        audio = pcm(result / "dub.wav")
        self.assertTrue(np.all(audio[:int(.94*48000)] == 0))
        self.assertGreater(np.max(np.abs(audio[48000:55000])), .01)

    def test_cancel_does_not_publish(self):
        self.cancel.set()
        project = Project(cues=[Cue(0, 1, "Отмена")])
        with self.assertRaises(Exception):
            export_project(project, self.root / "out", self.cancel, lambda *args: None, engine=ToneEngine())
        self.assertFalse((self.root / "out").exists())

    def test_project_keeps_track_voice_and_reference(self):
        project = Project(audio_track=2, engine="xtts", references={"Диктор": "пример.wav"}, cues=[Cue(0, 1, "Да")])
        path = self.root / "project.dub.json"
        project.save(path)
        self.assertEqual(project, Project.load(path))

    def test_strict_dialogue_multiline_alias_and_cleanup(self):
        project = apply_cast(Project())
        raw = [Cue(1, 3, 'Джейсон Дюваль: «Привет!» (шёпотом)\nПродолжение [шум].'),
               Cue(4, 5, 'Нажмите E, чтобы войти'), Cue(5, 6, 'текст без имени'),
               Cue(7, 9, 'ЛУСИЯ КАМИНОС: [смеётся] Всё хорошо.')]
        cues, _, stats = cast_dialogue(raw, project)
        self.assertEqual([cue.speaker for cue in cues], ["Джейсон", "Лусия"])
        self.assertEqual(cues[0].text, "Привет! Продолжение.")
        self.assertEqual(cues[1].text, "Всё хорошо.")
        self.assertEqual(stats["skipped"], 2)
        self.assertEqual(stats["unknown"], [])

    def test_nested_stage_directions_and_empty_dialogue(self):
        self.assertEqual(clean_text('Он (очень [тихо]) сказал: «Да». [музыка]'), "Он сказал: Да.")
        cues, _, _ = cast_dialogue([Cue(0, 1, 'Джейсон: (молчит) [ветер]')], apply_cast(Project()))
        self.assertEqual(cues, [])
        cues, _, _ = cast_dialogue([Cue(0, 1, 'Джейсон: Хорошо. «(Спасибо!»')], apply_cast(Project()))
        self.assertEqual(cues[0].text, "Хорошо. Спасибо!")
        self.assertLess(cues[0].confidence, .85)

    def test_unknown_character_pool_is_stable_and_gender_is_explicit(self):
        raw = [Cue(0, 1, "Незнакомая девушка: Привет!"), Cue(1, 2, "Неизвестный: Да."), Cue(3, 4, "Незнакомая девушка: Пока.")]
        cues, project, stats = cast_dialogue(raw, Project())
        other_cues, other, _ = cast_dialogue(raw, Project())
        self.assertEqual(project.voices, other.voices)
        self.assertEqual(project.genders["Незнакомая девушка"], "female")
        self.assertEqual(project.genders["Неизвестный"], "unknown")
        self.assertEqual(project.voices["Незнакомая девушка"], "ru_RU-irina-medium")
        self.assertLess(cues[1].confidence, .85)

    def test_color_mask_and_named_text_pattern(self):
        image = np.array([[[255,255,255], [0,255,255], [255,0,0]]], dtype=np.uint8)
        white = filter_image(image, "white")
        yellow = filter_image(image, "yellow")
        self.assertEqual(white[0,:,0].tolist(), [255,0,0])
        self.assertEqual((yellow[0,:,0] > 0).tolist(), [False,True,False])
        self.assertEqual(filter_text("Джейсон: Привет!", r"^Джейсон: (?P<text>.+)$"), "Привет!")
        self.assertEqual(filter_text("Нажмите E", r"^Джейсон:"), "")


if __name__ == "__main__":
    unittest.main()
