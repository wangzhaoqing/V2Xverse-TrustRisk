import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E

HERE = Path(__file__).resolve().parent
PPT = HERE.parents[1]/'项目资料/丰田决策1030_量化评测.pptx'
RUNTIME = Path('/home/wangzhaoqing/.cache/codex-runtimes/codex-primary-runtime/dependencies')
TOOLS = Path('/home/wangzhaoqing/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations/container_tools')
ns = {
    'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'rel': 'http://schemas.openxmlformats.org/package/2006/relationships',
    'ct': 'http://schemas.openxmlformats.org/package/2006/content-types',
    'app': 'http://schemas.openxmlformats.org/officeDocument/2006/extended-properties',
    'vt': 'http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes',
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
}

def q(prefix, name):
    return '{'+ns[prefix]+'}'+name

def xml(node):
    return E.tostring(node, encoding='UTF-8', xml_declaration=True, standalone=True)


def append(source, donor, output):
    with ZipFile(source) as original, ZipFile(donor) as extra:
        package_index = {name:E.fromstring(original.read(name)) for name in [
            'ppt/presentation.xml', 'ppt/_rels/presentation.xml.rels', '[Content_Types].xml','docProps/app.xml']}
        slide_index = package_index['ppt/presentation.xml'].find('p:sldIdLst',ns)
        prs_rel = package_index['ppt/_rels/presentation.xml.rels']
        ct = package_index['[Content_Types].xml']
        used = {v.get('Id') for v in prs_rel}
        last = max(int(v.get('id')) for v in slide_index)
        original_count = len(slide_index)
        if original_count != 18:
            raise ValueError("Expected the 18-slide project deck")
        additions = {}
        app = package_index['docProps/app.xml']
        title_vector = app.find('app:TitlesOfParts/vt:vector',ns)
        for i in range(1,2):
            j = original_count + i
            rid = next(f'rId{n}' for n in range(1,100) if f'rId{n}' not in used)
            used.add(rid)
            E.SubElement(slide_index,q('p','sldId'),{'id':str(last+i),q('r','id'):rid})
            E.SubElement(prs_rel,q('rel','Relationship'),Id=rid, Type=ns['r']+'/slide',Target=f'slides/slide{j}.xml')
            for kind, folder in [('slide','slides'),('notesSlide','notesSlides')]:
                old_file=f'ppt/{folder}/{kind}{i}.xml'
                new_file=f'ppt/{folder}/{kind}{j}.xml'
                assert new_file not in original.namelist()
                additions[new_file]=extra.read(old_file)
                E.SubElement(ct,q('ct','Override'),PartName='/'+new_file,
                             ContentType=f'application/vnd.openxmlformats-officedocument.presentationml.{kind}+xml')
                rel=E.fromstring(extra.read(f'ppt/{folder}/_rels/{kind}{i}.xml.rels'))
                for item in rel:
                    relkind=item.get('Type').split('/')[-1]
                    assert relkind in {'slideLayout','notesSlide','notesMaster','slide'}, relkind
                    item.set('Target',{'slideLayout':'../slideLayouts/slideLayout6.xml',
                                      'notesMaster':'../notesMasters/notesMaster1.xml',
                                      'notesSlide':f'../notesSlides/notesSlide{j}.xml','slide':f'../slides/slide{j}.xml'}[relkind])
                additions[f'ppt/{folder}/_rels/{kind}{j}.xml.rels']=xml(rel)
            tree=E.fromstring(additions[f'ppt/slides/slide{j}.xml'])
            title=next(sp for sp in tree.findall('.//p:sp',ns) if sp.find('p:nvSpPr/p:cNvPr',ns).get('name')=='title')
            E.SubElement(title_vector,q('vt','lpstr')).text=''.join(title.xpath('.//a:t/text()',namespaces=ns))
        for tag in ('Slides','Notes'):
            app.find('app:'+tag,ns).text='19'
        heading=app.find('app:HeadingPairs/vt:vector',ns)
        heading[-1][0].text='19'
        title_vector.set('size',str(len(title_vector)))
        with ZipFile(output,'w',compression=ZIP_DEFLATED) as out:
            for name in original.namelist():
                out.writestr(name,xml(package_index[name]) if name in package_index else original.read(name))
            for name, content in additions.items():
                out.writestr(name,content)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description='Publish the completed 32-condition paired test')
    parser.add_argument('--preview-report', type=Path)
    args=parser.parse_args()
    receipt=HERE/'paired_ppt_receipt.json'
    if args.preview_report is None:
        if receipt.exists() and json.loads(receipt.read_text())['ppt_sha256']==sha(PPT):
            return
        if json.loads((HERE/'state.json').read_text())['stage']!='PAIRED_COMPLETE':
            raise ValueError('Paired queue has not completed')
    report=args.preview_report or HERE/'report.json'
    with tempfile.TemporaryDirectory(prefix='.ppt-', dir=str(HERE)) as scratch:
        stage=Path(scratch)
        donor,output=stage/'donor.pptx',stage/'expanded.pptx'
        source_hash=sha(PPT)
        subprocess.run([str(RUNTIME/'node/bin/node'),str(HERE/'build_paired_slide.mjs'),
                        str(report),str(donor)],check=True)
        append(PPT,donor,output)
        for app,extra in [
            ('inspect_presentation_package_integrity.py',[]),
            ('inspect_presentation_layout_geometry.py',
             ['--expected-slide-size-emu','12192000,6858000','--expected-slide-count','19',
              '--require-native-table-slide','19'])]:
            subprocess.run([str(RUNTIME/'python/bin/python3'),str(TOOLS/app),str(output),
                            '--fail-on-findings',*extra],check=True,stdout=subprocess.DEVNULL)
        subprocess.run(['/usr/bin/libreoffice','-env:UserInstallation='+(stage/'lo').as_uri(),
                        '--headless','--convert-to','pdf','--outdir',str(stage),str(output)],check=True)
        subprocess.run(['/usr/bin/pdftoppm','-png','-f','19','-l','19','-scale-to','1280',
                        str(stage/'expanded.pdf'),str(stage/'slide')],check=True)
        if args.preview_report:
            (HERE/'preview.png').write_bytes((stage/'slide-19.png').read_bytes())
            return
        if sha(PPT)!=source_hash:
            raise RuntimeError('Project PPT changed during render; preserve newer file')
        snapshot = HERE/'paired_report.json'
        if snapshot.exists() and sha(snapshot) != sha(report):
            raise RuntimeError('The sealed pairing report differs from the publication input')
        if not snapshot.exists():
            (stage/'paired_report.json').write_bytes(report.read_bytes())
            (stage/'paired_report.json').replace(snapshot)
        (stage/'slide-19.png').replace(HERE/'paired_slide_19.png')
        (HERE/'pre_expansion_ppt.pptx').write_bytes(PPT.read_bytes())
        updated=dict(ppt_sha256=sha(output), report_sha256=sha(report),pairs=32, slide=19)
        (stage/'receipt.json').write_text(json.dumps(updated,indent=2))
        os.replace(output,PPT)
        (stage/'receipt.json').replace(receipt)


if __name__=='__main__':
    main()
