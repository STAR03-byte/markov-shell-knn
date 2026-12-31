"""Read-only inventory of evidence for the formal LCC and Zhang experiments."""
import csv
import json
from hashlib import sha256
from pathlib import Path
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from msni import datasets, splits


def main():
    manifest=json.loads((ROOT/'data/phase2/manifest.json').read_text())
    print(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),file=sys.stderr)
    for key in manifest['dataset_order']:
        d=datasets.load_verified_dataset(key, ROOT/'data/phase2')
        fa,_=splits.load_verified_splits(key,ROOT/'data/phase2')
        assert fa.shape==(10,len(d.y))
        assert len(list(splits.iter_folds(fa)))==50
        print(key,len(d.y),fa.shape, file=sys.stderr)
    w=csv.writer(sys.stdout)
    w.writerow(['path','bytes','sha256','rows','columns','models','paired_comparisons'])
    for sub in ['results','data','docs','src','experiments','tests']:
        for f in sorted((ROOT/sub).rglob('*')):
            if not f.is_file() or '__pycache__' in f.parts:
                continue
            head,models,pairs,n=[],set(),set(),None
            if f.suffix=='.csv':
                with f.open(encoding='utf-8-sig') as fh:
                    rd=csv.DictReader(fh)
                    head=rd.fieldnames or []
                    n=0
                    for r in rd:
                        n+=1
                        if 'model' in r:
                            models.add(r['model'] or '')
                        if 'cand_model' in r and 'ref_model' in r:
                            pairs.add(r['cand_model']+' vs '+r['ref_model'])
            h=sha256()
            with f.open('rb') as fh:
                for chunk in iter(lambda:fh.read(1048576),b''):
                    h.update(chunk)
            w.writerow([f.relative_to(ROOT),f.stat().st_size,h.hexdigest(),n,
                        '|'.join(head),'|'.join(sorted(models)),'|'.join(sorted(pairs))])


if __name__=='__main__':
    main()
