"""One real character, private registry; never publish to the user's voice bank."""
from datetime import datetime
import json
from pathlib import Path

from dubstudio.project import Project
from voice_lab.autobuild import Registry,run_project,read


def main():
    root=Path(__file__).resolve().parents[1]
    output=root/'workspace/validation-upgrade'/('autobuild-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    registry=Registry(output/'sandbox')
    project=Project.load(Path('F:/Recording/GTA6/gta6_6.dub.json'))
    first=run_project(project,'F:/Recording/GTA6/gta6_6.dub.json',registry=registry,
                      only=['Брайан'],limit=4,progress=lambda m:print(m,flush=True))
    assert first['updated']==['Брайан'],first
    rows=read(registry.bank)['Брайан']
    assert len(rows)==1 and rows[0]['language']=='ru' and rows[0]['verified']
    assert rows[0]['speech_checks'][-1]['ok']
    assert not list(Path(first['backup']).glob('auto-voice-*'))
    before=rows[0]['id']
    second=run_project(project,'F:/Recording/GTA6/gta6_6.dub.json',registry=registry,
                       only=['Брайан'],limit=4,progress=lambda m:print(m,flush=True))
    assert not second['updated'] and second['backup'] is None
    assert read(registry.bank)['Брайан'][0]['id']==before
    output.mkdir(parents=True,exist_ok=True)
    (output/'report.json').write_text(json.dumps({'first':first,'second':second,'sample':rows[0]},ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: Russian-only publication, automatic verification, incremental skip; shared user bank untouched.',flush=True)


if __name__=='__main__':main()
