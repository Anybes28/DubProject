"""Compare existing min-side resizing with subtitle-specific detector geometry."""
from datetime import datetime
import json
from pathlib import Path
import threading
import time

from dubstudio.ocr import make_engine, stream_regions


def main():
    root = Path(__file__).resolve().parent.parent
    out = root/'workspace/validation-upgrade'/('ocr-speed-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True)
    frames = []
    for position,end,image in stream_regions(str(root/'workspace/validation-game/test-two-tracks.mp4'),[.05,.75,.95,.98],.4,1.2,6.8,threading.Event()):
        frames.append(image)
    results = {}
    for mode in ('original','subtitle'):
        engine = make_engine('legacy' if mode == 'original' else 'subtitle')
        started = time.perf_counter()
        texts = []
        for image in frames:
            result = engine(image,use_cls=False)
            texts.append(list(result.txts) if result.txts is not None else [])
        elapsed = time.perf_counter()-started
        results[mode] = dict(seconds=elapsed,texts=texts,
            detector_input=engine.text_det.preprocess_op.resize(frames[0]).shape if hasattr(engine.text_det,'preprocess_op') else None)
        print(mode,elapsed,texts,flush=True)
    (out/'report.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print('RESULT',out,flush=True)


if __name__ == '__main__':
    main()
