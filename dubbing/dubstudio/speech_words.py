"""Dependency-free text alignment and sentence splitting for isolated workers."""
from difflib import SequenceMatcher
import re

def words(text):
    return re.findall('[а-яa-z0-9]+',text.casefold().replace('ё','е'))


def coverage(expected,heard):
    a,b=words(expected),words(heard)
    if not a:return dict(ok=False,coverage=0,missing=[],heard=heard)
    # Ordered fuzzy subsequence: a repeated word needs its own occurrence.
    score=[[0]*(len(b)+1) for _ in range(len(a)+1)]
    def matches(x,y):
        # Use the exact boundary: rounding 2/3 up to .67 rejects short
        # ASR variants such as «шары» / «шарри» (similarity is exactly 2/3).
        return x==y or min(len(x),len(y))>=3 and SequenceMatcher(None,x,y).ratio()>=2/3
    for i,x in enumerate(a,1):
        for j,y in enumerate(b,1):
            score[i][j]=max(score[i-1][j],score[i][j-1],score[i-1][j-1]+int(matches(x,y)))
    found=set();i,j=len(a),len(b)
    while i and j:
        if matches(a[i-1],b[j-1]) and score[i][j]==score[i-1][j-1]+1:
            found.add(i-1);i-=1;j-=1
        elif score[i-1][j]>=score[i][j-1]:i-=1
        else:j-=1
    content={i for i,w in enumerate(a) if len(w)>=3} or set(range(len(a)))
    fraction=len(content&found)/len(content)
    tail=max(content)
    return dict(ok=fraction>=.8 and tail in found,coverage=fraction,
                missing=[w for i,w in enumerate(a) if i in content-found],heard=heard)


def sentence_parts(text,limit=110):
    result=[]
    for sentence in re.split(r'(?<=[.!?…])\s+',text.strip()):
        current=''
        for word in sentence.split():
            if current and len(current)+len(word)+1>limit:
                result.append(current);current=''
            current=(current+' '+word).strip()
        if current:result.append(current)
    return result


def question_blocks(text, splitter):
    """Keep a short question out of a neighbouring declarative F5 block."""
    if '?' not in text:
        return splitter(text)
    result=[];pending=[]
    for match in re.finditer(r'[^.!?…]+[.!?…]*',text):
        sentence=match.group().strip()
        if '?' in sentence:
            if pending:result.extend(splitter(' '.join(pending)));pending=[]
            result.extend(splitter(sentence))
        elif sentence:pending.append(sentence)
    if pending:result.extend(splitter(' '.join(pending)))
    return result


