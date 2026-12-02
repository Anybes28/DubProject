"""Strict labelled-dialogue parsing and stable casting, independent of OCR engine."""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

from .project import Cue, Project

ROOT = Path(__file__).resolve().parents[2]
LABEL = re.compile(r"^\s*[«\"“„]?\s*(?P<name>[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё0-9 .’'\-—–]{0,62}?)\s*[:：]\s*(?P<text>.*)$", re.DOTALL)
QUOTES = str.maketrans("", "", '\"«»“”„‟‹›')


def key(name):
    name = unicodedata.normalize("NFC", name).casefold().replace("ё", "е")
    return re.sub(r"[\s'’‘`\"«».-]+", "", name)


def clean_text(text):
    text = re.sub(r"<[^>]*>", "", text)
    while True:
        cleaned = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", text)
        if cleaned == text:
            break
        text = cleaned
    # A spurious unmatched OCR bracket must not silently erase the rest of
    # the spoken sentence. Preserve its words and flag this cue for review.
    text = text.translate(str.maketrans("", "", "()[]")).translate(QUOTES)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([,.!?;:…])", r"\1", text)


def caption_key(text):
    text = re.sub(r"\s+", " ", unicodedata.normalize('NFC', text)).strip().casefold()
    # OCR often loses a single full stop for one frame. Keep question marks,
    # exclamations and ellipses meaningful; don't fuzzy-match short utterances.
    return text[:-1].rstrip() if text.endswith('.') and not text.endswith('..') else text


def collapse_duplicates(cues, *, allowed_indices=None, max_gap=.12, time_range=None):
    """Union consecutive equal captions after cleanup; never mutate input cues.

    Bridge gaps within the user threshold. A single missing final full stop is
    tolerated. Other punctuation, different speakers/deliveries and intervening
    captions remain separate. An
    optional index set limits cleanup to approved rows of a partial LLM review.
    """
    if not math.isfinite(max_gap) or max_gap < 0:
        raise ValueError('Допустимый разрыв должен быть неотрицательным числом секунд.')
    if time_range is not None:
        start, end = time_range
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError('Укажите диапазон: начало ≥ 0, конец больше начала.')
    result, previous_allowed, removed = [], False, 0
    for index, cue in enumerate(cues):
        allowed = allowed_indices is None or index in allowed_indices
        if time_range is not None:
            allowed = allowed and cue.start >= start-1e-6 and cue.end <= end+1e-6
        previous = result[-1] if result else None
        if (previous is not None and allowed and previous_allowed
                and previous.speaker == cue.speaker
                and previous.delivery == cue.delivery
                and caption_key(previous.text) == caption_key(cue.text)
                and previous.start <= cue.start
                and cue.start <= previous.end + max_gap + 1e-6):
            result[-1] = replace(previous, end=max(previous.end, cue.end),
                                 text=cue.text if cue.text.rstrip().endswith('.') and not previous.text.rstrip().endswith('.') else previous.text,
                                 confidence=min(previous.confidence, cue.confidence),
                                 source_text=previous.source_text or cue.source_text,
                                 delivery_note=previous.delivery_note or cue.delivery_note,
                                 llm_note=previous.llm_note or cue.llm_note)
            removed += 1
        else:
            result.append(cue)
        previous_allowed = allowed
    return result, removed


def unbalanced_brackets(text):
    stack = []
    for char in text:
        if char in "([":
            stack.append(char)
        elif char in ")]":
            if not stack or (stack.pop(), char) not in (("(", ")"), ("[", "]")):
                return True
    return bool(stack)


def guess_gender(name):
    words = key(name)
    if any(token in words for token in ("женщина", "девушка", "женский", "прохожая", "леди", "сестра")):
        return "female"
    if any(token in words for token in ("мужчина", "парень", "мужской", "прохожий", "брат")):
        return "male"
    return "unknown"


def choose(pool, name):
    if not pool:
        raise ValueError("Пул голосов пуст. Выберите хотя бы один голос.")
    return pool[int.from_bytes(hashlib.sha256(key(name).encode()).digest()[:8], "big") % len(pool)]


def assign_from_pool(project, name, gender):
    effective_gender = gender if gender in ("male", "female") else "male"
    project.voices[name] = choose(project.voice_pools[effective_gender], name)
    if project.f5_pools.get(effective_gender):
        project.f5_voices[name] = choose(project.f5_pools[effective_gender], name)
        reference = Path(project.f5_source) / "models" / "f5-russian" / "voices" / f"{project.f5_voices[name]}.wav"
        if reference.is_file():
            project.references[name] = str(reference)


def apply_cast(project, path=None):
    path = Path(path or ROOT / "data" / "cast.json")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    for item in data["characters"]:
        name, gender = item["name"], item["gender"]
        project.voices.setdefault(name, item["piper_voice"])
        project.aliases.setdefault(name, item.get("aliases", []))
        project.genders.setdefault(name, gender)
        profile = item.get("f5_profile", "")
        if profile:
            project.f5_voices.setdefault(name, profile)
            if profile not in project.f5_pools[gender]:
                project.f5_pools[gender].append(profile)
            ref = Path(project.f5_source) / "models" / "f5-russian" / "voices" / f"{profile}.wav"
            if ref.is_file():
                project.references.setdefault(name, str(ref))
    return project


def cast_dialogue(cues, project):
    """Returns a new cast and cues; never mutate project state in a worker."""
    project = copy.deepcopy(project)
    aliases = {}
    for name in project.voices:
        for alias in [name, *project.aliases.get(name, [])]:
            aliases.setdefault(key(alias), set()).add(name)
    result, skipped, unknown = [], 0, set()
    for cue in cues:
        raw = cue.source_text or cue.text
        # Only the first visual line can introduce a dialogue. Orphan UI text is ignored.
        lines = raw.splitlines()
        prepared = []
        for line in lines:
            if LABEL.match(line):
                prepared.append(line)
            elif prepared:
                prepared[-1] += "\n" + line
        if not prepared:
            skipped += 1
            if not project.dialogue_only:
                text = clean_text(raw)
                if text:
                    result.append(Cue(cue.start, cue.end, text, cue.speaker, cue.confidence, raw))
            continue
        for block in prepared:
            match = LABEL.match(block)
            label = match.group("name").strip().translate(QUOTES)
            phrase = clean_text(match.group("text"))
            if not phrase:
                skipped += 1
                continue
            matches = aliases.get(key(label), set())
            speaker = next(iter(matches)) if len(matches) == 1 else label
            confidence = cue.confidence
            if unbalanced_brackets(block):
                confidence = min(confidence, .7)
            if speaker not in project.voices:
                gender = guess_gender(speaker)
                project.genders[speaker] = gender
                assign_from_pool(project, speaker, gender)
                aliases[key(speaker)] = {speaker}
                unknown.add(speaker)
                confidence = min(confidence, .8)
            if len(prepared) > 1:
                # Simultaneous labels have no reliable internal timing. Keep exact
                # observed interval and flag them for manual separation.
                confidence = min(confidence, .8)
            result.append(Cue(cue.start, cue.end, phrase, speaker, confidence, block))
    result, merged = collapse_duplicates(result, max_gap=project.duplicate_gap)
    return result, project, {"skipped": skipped, "unknown": sorted(unknown), "merged": merged}
