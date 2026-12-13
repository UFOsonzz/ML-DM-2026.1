"""Refresh the compact comparison from retained, frozen metrics."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    names = [('improved','Sliding HOG/SVM',3), ('roi','ROI + HOG/SVM',3),
             ('enhanced','Enhanced ROI + HOG/HSV/LBP',3),
             ('hybrid_hog','Neural head + HOG/SVM',0),
             ('hybrid_rich','Neural head + HOG/HSV/LBP',0)]
    text = ['# Frozen baseline comparison', '',
            'Same 688 test images, 897 annotated heads. Test previously inspected; exploratory comparison.', '',
            '| Model | Max boxes | Head precision | Head recall | Head F1 | mAP50 | mAP50:95 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for name, label, cap in names:
        folder, suffix = ('hybrid','_'+name.removeprefix('hybrid_')) if name.startswith('hybrid_') else (name,'')
        m = json.loads((ROOT/'reports'/folder/('metrics_test'+suffix+'.json')).read_text())
        h = m['head']
        text.append('| '+label+' | '+str(cap or 'unlimited')+' | '+' | '.join(f'{v:.2%}' for v in [h['precision'],h['recall'],h['f1'],m['map50'],m['map50_95']])+' |')
    text += ['', 'Classical models train on the <=3-head subset (4,708 images; ROI uses 1,600). The neural head trains on all 5,924 train images with ImageNet pretraining. Output caps and training scope differ. Hybrid rich is a descriptor ablation, not a separately trained head.', '',
             'Hybrid improves recall and mAP50 here, but no-helmet AP and localization at stricter IoU remain weak. Crop accuracy is not full-image detection accuracy.', '',
             'Each baseline directory retains its original PDF, Markdown, examples, metrics and compressed test predictions. Historical reports refer to the original build/scripts and packaging; use the root README for current commands. No models were retrained during cleanup.', '']
    (ROOT/'reports/comparison.md').write_text('\n'.join(text))
    print('Saved reports/comparison.md')


if __name__ == '__main__':
    main()
