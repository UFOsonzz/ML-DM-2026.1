"""Versioned HOG/HSV/LBP, size experts and learned motorcycle context; no test tuning."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
import numpy as np
from PIL import Image,ImageDraw
from improve import dump,sampled
from pipeline import invoke,evaluate,ap_metrics
from preprocess import parse_yolo,overlap

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/processed_top3'
RAW=ROOT/'data/raw/hello-og-helmet-safety'
OUT=ROOT/'artifacts/enhanced'
CLI=ROOT/'build/release/enhanced_cli'
SCHEMA='ENHANCED_FEATURES_V1_spatial_hog_hsv_uniform_lbp'
_HASHES={}


def digest(path):
    path=Path(path);st=path.stat();key=(str(path),st.st_size,st.st_mtime_ns)
    if key not in _HASHES:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1<<20),b''):h.update(b)
        _HASHES[key]=h.hexdigest()
    return _HASHES[key]


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    bounded=json.loads((DATA/'dataset.json').read_text());all_records=json.loads((ROOT/'data/processed/dataset.json').read_text())
    records=[r for r in bounded if r['split']!='test']+[r for r in all_records if r['split']=='test']
    def audit_one(r):
        r=dict(r);source=RAW/r['source'];label=source.parent.parent/'labels'/(source.stem+'.txt')
        text=label.read_text();bikes=[]
        for line in text.splitlines():
            if not line.strip():continue
            cls,cx,cy,w,h,*_=parse_yolo(line)
            if cls==0:
                x0=max(0,(cx-w/2)*r['width']);y0=max(0,(cy-h/2)*r['height']);x1=min(r['width'],(cx+w/2)*r['width']);y1=min(r['height'],(cy+h/2)*r['height'])
                if x1>x0 and y1>y0:bikes.append([x0,y0,x1-x0,y1-y0])
        r['bikes']=bikes
        image_hash=hashlib.sha256(source.read_bytes()).hexdigest();s=(DATA/r['image']).stat()
        signature={'image':r['image'],'source_sha256':image_hash,'raw_label_sha256':hashlib.sha256(text.encode()).hexdigest(),'pgm_size':s.st_size,'pgm_mtime_ns':s.st_mtime_ns}
        return r,signature
    print('Audit source labels and image identities',len(records),flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:audited=list(pool.map(audit_one,records))
    records=[r for r,_ in audited];signatures=[s for _,s in audited]
    bysplit={s:[r for r in records if r['split']==s] for s in ['train','val','test']}
    groups={s:{r['group'] for r in rs} for s,rs in bysplit.items()}
    assert not(groups['train']&groups['val'] or groups['train']&groups['test'] or groups['val']&groups['test'])
    flags=[];counts={}
    for split,rs in bysplit.items():
        sizes=Counter();labels=Counter();context=0
        for r in rs:
            for i,o in enumerate(r['objects']):
                w,h=o['box'][2:];sizes['small_lt32' if max(w,h)<32 else 'medium_32_96' if max(w,h)<96 else 'large_ge96']+=1;labels[str(o['label'])]+=1
                if w/h<.25 or w/h>1.8:flags.append({'image':r['image'],'split':split,'object':i,'reason':'extreme_aspect','box':o['box'],'label':o['label']})
                for j,p in enumerate(r['objects'][:i]):
                    if p['label']!=o['label'] and overlap(p['box'],o['box'])>=.5:flags.append({'image':r['image'],'split':split,'object':i,'other':j,'reason':'contradictory_overlap','box':o['box'],'label':o['label']})
                x,y,w,h=o['box'];cx=x+w/2;cy=y+h/2
                context+=any(bx-.3*bw<=cx<=bx+1.3*bw and by-.9*bh<=cy<=by+.4*bh for bx,by,bw,bh in r['bikes'])
        counts[split]={'images':len(rs),'heads':sum(sizes.values()),'sizes':dict(sizes),'helmet_classes':dict(labels),'bike_annotations':sum(len(r['bikes']) for r in rs),'images_with_bike_annotations':sum(bool(r['bikes']) for r in rs),'heads_with_gt_bike_geometry_support':context}
    dump(OUT/'records.json',records);dump(OUT/'input_identities.json',signatures)
    dump(OUT/'label_audit.json',{'counts':counts,'flags':flags,'policy':'Flag extreme aspect; exclude extreme-aspect and contradictory overlapping labels from classifier training only. No automatic semantic relabeling. Test annotations untouched. Bike annotations only train/validation scoring targets, never inference inputs.','group_overlap':False,'scene_split_verified':False,'feature_schema':SCHEMA})
    for split,rs in bysplit.items():write_manifest(rs,OUT/f'{split}.frames')
    # Round robin over source groups within size strata, then cycle strata.
    strata=defaultdict(list)
    for r in bysplit['train']:
        sizes=[max(o['box'][2:]) for o in r['objects']]
        key='small' if any(s<32 for s in sizes) else 'medium' if any(s<96 for s in sizes) else 'large'
        strata[key].append(r)
    pools=[sampled(strata[k],len(strata[k]),42+i) for i,k in enumerate(sorted(strata))]
    for round_id in [1,2]:
        chosen=[];offset=(round_id-1)*220
        for i in range(640):
            pool=pools[i%len(pools)]
            if pool:chosen.append(pool[(offset+i//len(pools))%len(pool)])
        unique={r['image']:r for r in chosen};write_manifest(list(unique.values()),OUT/f'mining{round_id}.frames')
    # Geometry/label review sheet is diagnostic; labels are never inferred from it.
    sheet=Image.new('RGB',(800,600),'white');draw=ImageDraw.Draw(sheet)
    for i,flag in enumerate(flags[:12]):
        r=next(r for r in records if r['image']==flag['image'])
        with Image.open(RAW/r['source']) as im:thumb=im.convert('RGB').resize((200,175))
        x,y,w,h=flag['box'];d=ImageDraw.Draw(thumb);d.rectangle([x*200/r['width'],y*175/r['height'],(x+w)*200/r['width'],(y+h)*175/r['height']],outline='red',width=2)
        xx=i%4*200;yy=i//4*200;sheet.paste(thumb,(xx,yy));draw.text((xx,yy+176),flag['reason'],fill='black')
    sheet.save(OUT/'label_audit_examples.jpg',quality=90)
    print('DATA READY',counts,flush=True)
    return records


def write_manifest(records,path):
    rows=[]
    for r in records:
        row=[json.dumps(str(DATA/r['image'])),json.dumps(str(RAW/r['source'])),str(len(r['objects']))]
        row.extend(str(v) for o in r['objects'] for v in [*o['box'],o['label']]);row.append(str(len(r['bikes'])));row.extend(str(v) for b in r['bikes'] for v in b)
        rows.append(' '.join(row)+'\n')
    path.write_text(''.join(rows))


def run_extract(frames,folder,bank=None):
    folder.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256((''.join(digest(p) for p in [CLI,frames,OUT/'input_identities.json'])+(model_bank_digest(bank) if bank else '')+SCHEMA).encode()).hexdigest()
    receipt=folder/'receipt.json'
    files=[folder/f'{name}.hog' for name in ['global','small','helmet','bike']]
    if receipt.exists() and all(p.exists() for p in files) and json.loads(receipt.read_text()).get('identity')==key:return json.loads(receipt.read_text())['statistics']
    args=[CLI,'mine' if bank else 'extract',frames,folder,*([bank] if bank else [])]
    print('EXTRACT',folder,flush=True);start=time.monotonic()
    with (folder/'statistics.tmp').open('w') as stdout,(folder/'progress.log').open('w') as stderr:
        subprocess.run(list(map(str,args)),stdout=stdout,stderr=stderr,check=True)
    stats=json.loads((folder/'statistics.tmp').read_text());stats['seconds']=time.monotonic()-start;dump(receipt,{'identity':key,'statistics':stats,'binary_sha256':digest(CLI)});print('EXTRACT COMPLETE',stats,flush=True);return stats


def bank_file(models,path):
    lines=[f'{m["role"]} {json.dumps(m["id"])} {m["offset"]} {m["dim"]} {json.dumps(Path(m["path"]).name if path.name=="deployment.bank" else str(m["path"]))}\n' for m in models]
    path.write_text(''.join(lines));return path


def model_bank_digest(path):
    import shlex
    files=[Path(shlex.split(line)[4]) for line in path.read_text().splitlines() if line.strip()]
    return hashlib.sha256((path.read_text()+''.join(digest(p if p.is_absolute() else path.parent/p) for p in files)).encode()).hexdigest()


def fit_model(cache,role,stage,index,cost,offset=0,dim=1764,kind=''):
    identifier=f'{role}_{kind+"_" if kind else ""}s{stage}_c{index}';model=OUT/(identifier+'.svm');receipt=model.with_suffix('.fit.json')
    identity=hashlib.sha256((digest(CLI)+digest(cache)+f'{offset}/{dim}/{cost}/1000/{SCHEMA}').encode()).hexdigest()
    if model.exists() and receipt.exists() and (r:=json.loads(receipt.read_text())).get('identity')==identity and r.get('model_sha256')==digest(model):stats=r['statistics']
    else:
        print('FIT',identifier,cost,flush=True);start=time.monotonic();stats=json.loads(invoke(CLI,'fit',cache,model,offset,dim,cost,1000))
        if not stats['converged']:
            print('Retry solver up to 5000 epochs',identifier,flush=True);stats=json.loads(invoke(CLI,'fit',cache,model,offset,dim,cost,5000))
        stats['seconds']=time.monotonic()-start;dump(receipt,{'identity':identity,'statistics':stats,'model_sha256':digest(model)});print('FIT DONE',identifier,stats,flush=True)
    return {'id':identifier,'role':role,'stage':stage,'index':index,'C':cost,'path':str(model),'offset':offset,'dim':dim,'kind':kind,'fit':stats}


def merge_features(base,mined,target):
    identity=digest(base)+digest(mined);receipt=target.with_suffix('.merge.json')
    if target.exists() and receipt.exists() and json.loads(receipt.read_text()).get('identity')==identity:return
    parts=[]
    for path in [base,mined]:
        with path.open('rb') as f:magic,n,d=struct.unpack('QQQ',f.read(24))
        assert magic==0x454e48414e434531
        if n:
            y=np.memmap(path,np.int32,mode='r',offset=24,shape=(n,));x=np.memmap(path,np.float32,mode='r',offset=24+n*4,shape=(n,d))
            ids=np.arange(n) if path==base else np.flatnonzero(y==-1);parts.append((y,x,ids))
    n=sum(len(ids) for _,_,ids in parts)
    with target.with_suffix('.tmp').open('wb') as f:
        f.write(struct.pack('QQQ',magic,n,d))
        for y,_,ids in parts:f.write(y[ids].tobytes())
        for _,x,ids in parts:
            for start in range(0,len(ids),128):f.write(x[ids[start:start+128]].tobytes())
    target.with_suffix('.tmp').replace(target);dump(receipt,{'identity':identity,'samples':n,'dimensions':d})


def scan(records,models,name,hires=True):
    bank=bank_file(models,OUT/f'{name}.bank');frames=OUT/f'{name}.frames';write_manifest(records,frames);target=OUT/f'{name}.tsv';receipt=target.with_suffix('.scan.json')
    identity=hashlib.sha256((digest(CLI)+digest(frames)+model_bank_digest(bank)+digest(OUT/'input_identities.json')+('' if hires else ':coarse-only')).encode()).hexdigest()
    if not(target.exists() and receipt.exists() and json.loads(receipt.read_text()).get('identity')==identity):
        print('SCAN',name,len(records),'frames',flush=True);start=time.monotonic()
        with (OUT/f'{name}.progress.log').open('w') as log:subprocess.run(list(map(str,[CLI,'scan',frames,bank,target.with_suffix('.tmp'),int(hires)])),stdout=log,stderr=log,check=True)
        target.with_suffix('.tmp').replace(target);dump(receipt,{'identity':identity,'seconds':time.monotonic()-start,'frames':len(records)});print('SCAN DONE',name,flush=True)
    return load_scan(records,target,models)


def load_scan(records,path,models):
    nh=sum(m['role'] in ['global','small'] for m in models);nc=sum(m['role']=='helmet' for m in models);nb=sum(m['role']=='bike' for m in models)
    data=[{'head_rows':[],'head_masks':[],'bike_rows':[],'oracle_rows':[],'coverage':[]} for _ in records]
    with path.open() as f:
        for line in f:
            values=line.split();kind=values[0];frame=data[int(values[1])]
            if kind=='G':frame['coverage']=list(map(int,values[2:]))
            elif kind=='H':
                frame['head_rows'].append([float(v) for v in values[2:8]+values[10:]])
                frame['head_masks'].append([int(values[8]),int(values[9])])
            elif kind=='B':frame['bike_rows'].append([float(v) for v in values[2:]])
            elif kind=='O':frame['oracle_rows'].append([float(v) for v in values[2:]])
    for frame in data:
        rows=np.asarray(frame.pop('head_rows'),np.float32).reshape(-1,6+nh+nc)
        masks=np.asarray(frame.pop('head_masks'),np.uint64).reshape(-1,2)
        frame.update(boxes=rows[:,:4],small=rows[:,4]>0,fine=rows[:,5]>0,all_mask=masks[:,0],coarse_mask=masks[:,1],head_scores=rows[:,6:6+nh],helmet_scores=rows[:,6+nh:])
        bikes=np.asarray(frame.pop('bike_rows'),np.float32).reshape(-1,4+nb);frame.update(bike_boxes=bikes[:,:4],bike_scores=bikes[:,4:])
        oracle=np.asarray(frame.pop('oracle_rows'),np.float32).reshape(-1,2+nc);frame.update(oracle_y=oracle[:,1].astype(int),oracle_scores=oracle[:,2:])
    return data


def indices(models,role):return [m for m in models if m['role']==role]
def role_index(models,role):return {m['id']:i for i,m in enumerate(m for m in models if (m['role'] in ['global','small'] if role=='head' else m['role']==role))}


def keep_indices(boxes,scores,eligible,cap=3):
    order=np.flatnonzero(eligible);order=order[np.argsort(-scores[order],kind='stable')];kept=[]
    for index in order:
        if kept:
            b=boxes[kept];a=boxes[index];xy=np.maximum(a[:2],b[:,:2]);end=np.minimum(a[:2]+a[2:],b[:,:2]+b[:,2:]);intersection=np.prod(np.maximum(np.float32(0),end-xy),axis=1)
            union=a[2]*a[3]+b[:,2]*b[:,3]-intersection
            if np.any(intersection/np.maximum(union,np.float32(1e-12))>np.float32(.3)):continue
        kept.append(int(index))
        if len(kept)==cap:break
    return kept


def support(frame,bike_index,threshold):
    scores=frame['bike_scores'][:,bike_index]
    selected=keep_indices(frame['bike_boxes'],scores,scores>=np.float32(threshold),10)
    bikes=frame['bike_boxes'][selected]
    if not len(bikes):return np.zeros(len(frame['boxes']),bool)
    boxes=frame['boxes'];cx=boxes[:,0]+boxes[:,2]/np.float32(2);cy=boxes[:,1]+boxes[:,3]/np.float32(2)
    return np.any((cx[:,None]>=bikes[None,:,0]-.3*bikes[None,:,2])&(cx[:,None]<=bikes[None,:,0]+1.3*bikes[None,:,2])&(cy[:,None]>=bikes[None,:,1]-.9*bikes[None,:,3])&(cy[:,None]<=bikes[None,:,1]+.4*bikes[None,:,3]),axis=1)


def predict_rows(records,data,models,setting,classifier=None,return_indices=False):
    headids=role_index(models,'head');gi=headids[setting['global_id']];use_small=setting.get('small_enabled',False);si=headids[setting['small_id']] if use_small else gi
    bikeids=role_index(models,'bike');penalty=np.float32(setting.get('context_penalty',0));bi=bikeids.get(setting.get('bike_id',''),0)
    ci=role_index(models,'helmet').get(classifier['id'],0) if classifier else 0;threshold=np.float32(classifier.get('threshold',0)) if classifier else 0
    result={};chosen=[]
    for record,frame in zip(records,data):
        small=frame['small']&use_small;columns=np.where(small,si,gi);thresholds=np.where(small,np.float32(setting.get('small_threshold',0)),np.float32(setting['global_threshold']))
        score=(frame['head_scores'][np.arange(len(columns)),columns]-thresholds).astype(np.float32)
        mask=frame['all_mask'] if setting['hires'] else frame['coarse_mask'];eligible=(mask&(np.uint64(1)<<columns.astype(np.uint64)))!=0
        if penalty>0:score=(score-penalty*(~support(frame,bi,setting['bike_threshold']))).astype(np.float32)
        selected=keep_indices(frame['boxes'],score,eligible&(score>=0));chosen.append(selected)
        ds=[]
        for i in selected:
            value=float(frame['helmet_scores'][i,ci]) if classifier else 0
            ds.append({'box':frame['boxes'][i].tolist(),'head_score':float(score[i]),'helmet_score':value,'label':(1 if value>=threshold else -1) if classifier else 0})
        result[record['image']]=ds
    return (result,chosen) if return_indices else result


def threshold_grid(values,count=31):
    values=np.asarray(values,np.float32)
    if not len(values):return [np.float32(0)]
    return np.unique(np.asarray([*np.quantile(values,np.linspace(0,1,count)),0,float(values.max())+.001],np.float32)).tolist()


def choose_single(records,data,models,model,hires,size=None):
    column=role_index(models,'head')[model['id']];raw={};scores=[]
    for record,frame in zip(records,data):
        mask=frame['all_mask'] if hires else frame['coarse_mask'];eligible=(mask&(np.uint64(1)<<np.uint64(column)))!=0
        if size is not None:eligible&=frame['small'] if model['role']=='small' else ~frame['small']
        selected=keep_indices(frame['boxes'],frame['head_scores'][:,column],eligible)
        ds=[{'box':frame['boxes'][i].tolist(),'head_score':float(frame['head_scores'][i,column]),'label':0} for i in selected];raw[record['image']]=ds;scores.extend(d['head_score'] for d in ds)
    best=None
    for threshold in threshold_grid(scores):
        pred={k:[d for d in ds if np.float32(d['head_score'])>=np.float32(threshold)] for k,ds in raw.items()};metric=ap_metrics(records,pred,size=size)
        row={'id':model['id'],'threshold':threshold,**metric}
        if best is None or (row['f1'],row['precision'])>(best['f1'],best['precision']):best=row
    return best,threshold_grid(scores,21)


def choose_heads(records,data,models):
    all_rows=[];best=None
    for hires in [False,True]:
        print('SELECT HEADS: high-resolution proposals =',hires,flush=True)
        global_choices={};global_grids={}
        for m in indices(models,'global'):
            row,grid=choose_single(records,data,models,m,hires);global_choices[m['id']]=row;global_grids[m['id']]=grid
            setting={'global_id':m['id'],'small_id':'','small_enabled':False,'hires':hires,'global_threshold':row['threshold'],'small_threshold':0,'context_penalty':0}
            all_rows.append({**setting,'head':{k:row[k] for k in ['f1','precision','recall','tp','fp','fn']}})
        large_choices={};small_choices={};small_grids={}
        for m in indices(models,'global'):
            large_choices[m['id']],_=choose_single(records,data,models,m,hires,(96.00001,float('inf')))
        for m in indices(models,'small'):
            small_choices[m['id']],small_grids[m['id']]=choose_single(records,data,models,m,hires,(0,96.00001))
        joint=[]
        for gid,g in large_choices.items():
            for sid,s in small_choices.items():
                setting={'global_id':gid,'small_id':sid,'small_enabled':True,'hires':hires,'global_threshold':g['threshold'],'small_threshold':s['threshold'],'context_penalty':0}
                metric=ap_metrics(records,predict_rows(records,data,models,setting));joint.append({**setting,'head':metric})
        if joint:
            winner=max(joint,key=lambda r:(r['head']['f1'],r['head']['precision']))
            for _ in range(2):
                for name,grid in [('global_threshold',global_grids[winner['global_id']]),('small_threshold',small_grids[winner['small_id']])]:
                    for threshold in grid:
                        setting={k:v for k,v in winner.items() if k!='head'};setting[name]=threshold;metric=ap_metrics(records,predict_rows(records,data,models,setting))
                        if (metric['f1'],metric['precision'])>(winner['head']['f1'],winner['head']['precision']):winner={**setting,'head':metric}
            all_rows.extend(joint);all_rows.append(winner)
    best=max(all_rows,key=lambda r:(r['head']['f1'],r['head']['precision']))
    dump(OUT/'head_validation_selection.json',all_rows);print('HEAD SELECTED',best,flush=True);return best,all_rows


def bike_prediction(records,data,models,model,threshold):
    column=role_index(models,'bike')[model['id']];out={}
    for r,frame in zip(records,data):
        score=frame['bike_scores'][:,column];ids=keep_indices(frame['bike_boxes'],score,score>=np.float32(threshold),10)
        out[r['image']]=[{'box':frame['bike_boxes'][i].tolist(),'head_score':float(score[i]),'label':1} for i in ids]
    return out


def choose_bike(records,data,models):
    # Bike labels are incomplete; do not treat unlabeled frames as bike negatives.
    targets=[{**r,'objects':[{'box':b,'label':1} for b in r['bikes']]} for r in records if r['bikes']]
    selected=[f for r,f in zip(records,data) if r['bikes']];best=None;curve=[]
    for model in indices(models,'bike'):
        column=role_index(models,'bike')[model['id']];scores=np.concatenate([f['bike_scores'][:,column] for f in selected])
        for threshold in threshold_grid(scores,21):
            metric=ap_metrics(targets,bike_prediction(targets,selected,models,model,threshold));row={'id':model['id'],'threshold':threshold,**metric};curve.append(row)
            if best is None or (metric['f1'],metric['precision'])>(best['f1'],best['precision']):best=row
    dump(OUT/'bike_validation_selection.json',{'scope':'Only frames with bike annotations; annotations may still be incomplete. No bike test AP claim.','curve':curve,'selected':best});return best


def choose_context(records,data,models,head,bike):
    baseline={k:v for k,v in head.items() if k!='head'};best={**baseline,'bike_id':bike['id'],'bike_threshold':bike['threshold'],'head':head['head']};curve=[best]
    for penalty in [.25,.5,1.,2.]:
        for threshold in sorted(set([bike['threshold'],-.5,0,.5,1.])):
            setting={**baseline,'context_penalty':penalty,'bike_id':bike['id'],'bike_threshold':threshold};metric=ap_metrics(records,predict_rows(records,data,models,setting));row={**setting,'head':metric};curve.append(row)
            if (metric['f1'],metric['precision'])>(best['head']['f1'],best['head']['precision']):best=row
    dump(OUT/'context_validation_selection.json',curve);return best


def classification_metrics(y,score,threshold):
    y=np.asarray(y)>0;pred=np.asarray(score)>=np.float32(threshold);tp=int((y&pred).sum());tn=int((~y&~pred).sum());fp=int((~y&pred).sum());fn=int((y&~pred).sum())
    return {'accuracy':float((y==pred).mean()) if len(y) else 0,'balanced_accuracy':.5*(tp/max(1,tp+fn)+tn/max(1,tn+fp)),'macro_f1':.5*(2*tp/max(1,2*tp+fp+fn)+2*tn/max(1,2*tn+fp+fn)),'samples':len(y),'tp':tp,'tn':tn,'fp':fp,'fn':fn,'threshold':float(np.float32(threshold))}


def choose_classifier(records,data,models,head):
    y=np.concatenate([f['oracle_y'] for f in data]);oracle=np.concatenate([f['oracle_scores'] for f in data]);base,chosen=predict_rows(records,data,models,head,return_indices=True)
    ids=role_index(models,'helmet');curve=[];best=None;oracle_best={}
    for model in indices(models,'helmet'):
        col=ids[model['id']];scores=oracle[:,col];thresholds=threshold_grid(scores,21);oracle_rows=[classification_metrics(y,scores,t) for t in thresholds];oracle_best[model['id']]=max(oracle_rows,key=lambda r:(r['macro_f1'],r['balanced_accuracy']))
        for threshold in thresholds:
            predictions={}
            for r,f,selected in zip(records,data,chosen):
                predictions[r['image']]=[{**d,'helmet_score':float(f['helmet_scores'][i,col]),'label':1 if f['helmet_scores'][i,col]>=np.float32(threshold) else -1} for d,i in zip(base[r['image']],selected)]
            helmet=ap_metrics(records,predictions,1);bare=ap_metrics(records,predictions,-1);macro=.5*(helmet['f1']+bare['f1']);map50=.5*(helmet['ap']+bare['ap'])
            row={'id':model['id'],'kind':model['kind'],'C':model['C'],'threshold':float(np.float32(threshold)),'detection_macro_f1':macro,'map50':map50,'oracle':classification_metrics(y,scores,threshold)};curve.append(row)
            if best is None or (macro,map50)>(best['detection_macro_f1'],best['map50']):best=row
    dump(OUT/'classifier_validation_selection.json',{'curve':curve,'oracle_best_by_model':oracle_best,'selected':best});print('CLASSIFIER SELECTED',best,flush=True);return best


def coverage_summary(records,data):
    hit=coarse=hit75=total=0;counts=[];sizes={k:[0,0] for k in ['small_lt32','medium_32_96','large_ge96']}
    for r,f in zip(records,data):
        values=f['coverage'];counts.append(values[0]);assert values[2]==len(r['objects'])
        for j,o in enumerate(r['objects']):
            a,b,c=values[3+j*3:6+j*3];hit+=a;hit75+=b;coarse+=c;total+=1;size=max(o['box'][2:]);key='small_lt32' if size<32 else 'medium_32_96' if size<96 else 'large_ge96';sizes[key][0]+=a;sizes[key][1]+=1
    return {'gt':total,'gt_covered_iou50':hit,'gt_covered_iou75':hit75,'coarse_only_gt_covered_iou50':coarse,'recall_iou50':hit/max(1,total),'coarse_only_recall_iou50':coarse/max(1,total),'proposals_mean':float(np.mean(counts)),'proposals_max':max(counts),'by_size_hits_total':sizes,'definition':'Geometric coverage of all proposals, before SVM and candidate cap; not detector recall'}


def train():
    OUT.mkdir(parents=True,exist_ok=True);os.environ.update(OMP_NUM_THREADS='4',OMP_DYNAMIC='FALSE')
    records=prepare();train_records=[r for r in records if r['split']=='train'];val=[r for r in records if r['split']=='val'];test=[r for r in records if r['split']=='test']
    protocol={'schema':SCHEMA,'train_frames':len(train_records),'validation_frames':len(val),'test_frames':len(test),'train_policy':'All4708trainframes. Ground-truth anchors + actual region positives IoU>=.55; classifier ROI IoU>=.6; negatives IoU<.2. GT tiny-head positive jitter8x; matching tiny-head positives weighted4x. Semantic classifier GT flip and brightness augmentations, train only. Skip contradictory overlap and extreme aspect for classifier. No bike-negative samples from frames lacking bike annotations.','models':'Head global and dedicated <=96px expert; HOG32/4cell for <=96px, HOG64/8cell otherwise. Spatial bilinear cell voting; legacy HOG remains default for old models. Helmet ablations legacy HOG, spatial HOG, spatial+HSV, spatial+HSV+uniformLBP. Group-normalized features.','proposals':'Coarse RGB320 graph/region hierarchy + RGB640 small connected regions and adjacent pairs, k100/minsize8; no HOG sliding-window search. Coarse-only ablation from same scan.','head_costs':[.001,.01,.1],'helmet_costs':[.1,1.,10.],'mining_rounds':2,'mining_C':.01,'mining_policy':'Fixed middle C for train-only mining, not selected on 128 validation images. All checkpoints and all C selected on full880val after two rounds.','selection':'Full880validation for every head checkpoint/cost, high-resolution and size-expert enablement, bike model, soft context penalty, helmet descriptor/cost/threshold. Head F1 then precision; classifier mean class detection F1 then mAP50. Also report balanced accuracy and macroF1 on GT crops.','max_detections':3,'test_policy':'Freeze configuration before test. Existing test has been seen in prior runs; exploratory, not a new independent test. Preserve all old baselines.','baseline':'models/SHA256.json','scene_split_verified':False,'dataset_sha256':digest(DATA/'dataset.json'),'input_identity_sha256':digest(OUT/'input_identities.json'),'codec':'libjpeg only decodes JPEG pixels; all region/HOG/HSV/LBP/SVM/resize/NMS algorithms manually implemented C++23. Pillow for report and Python orchestration.'}
    dump(OUT/'protocol.json',protocol);logs=[];stats=run_extract(OUT/'train.frames',OUT/'features');logs.append({'stage':'initial_extract','statistics':stats});dump(OUT/'training_log.json',logs)
    models=[];headcosts=protocol['head_costs']
    for role in ['global','small','bike']:
        for index,cost in enumerate(headcosts):models.append(fit_model(OUT/'features'/f'{role}.hog',role,0,index,cost))
    for kind,offset,dim in [('legacy',0,1764),('hog',1764,1764),('color',1764,1828),('lbp',1764,2064)]:
        for index,cost in enumerate(protocol['helmet_costs']):models.append(fit_model(OUT/'features/helmet.hog','helmet',0,index,cost,offset,dim,kind))
    dump(OUT/'models.json',models)
    previous=OUT/'features'
    for round_id in [1,2]:
        middle=[m for m in models if m['role'] in ['global','small','bike'] and m['stage']==round_id-1 and m['index']==1]
        bank=bank_file(middle,OUT/f'mining{round_id}.bank');folder=OUT/f'mined{round_id}';stats=run_extract(OUT/f'mining{round_id}.frames',folder,bank);logs.append({'stage':f'mining{round_id}','statistics':stats});dump(OUT/'training_log.json',logs)
        merged=OUT/f'augmented{round_id}';merged.mkdir(exist_ok=True)
        for role in ['global','small','bike']:
            merge_features(previous/f'{role}.hog',folder/f'{role}.hog',merged/f'{role}.hog')
            for index,cost in enumerate(headcosts):models.append(fit_model(merged/f'{role}.hog',role,round_id,index,cost))
        previous=merged;dump(OUT/'models.json',models)
    valid_models=[m for m in models if m['fit']['converged']]
    if len(valid_models)<len(models):dump(OUT/'unconverged_candidates.json',[m for m in models if not m['fit']['converged']])
    data=scan(val,valid_models,'validation');dump(OUT/'coverage_val.json',coverage_summary(val,data))
    head,ablation=choose_heads(val,data,valid_models);bike=choose_bike(val,data,valid_models);context=choose_context(val,data,valid_models,head,bike);classifier=choose_classifier(val,data,valid_models,context)
    selected={context['global_id'],classifier['id']}
    if context['small_enabled']:selected.add(context['small_id'])
    if context['context_penalty']>0:selected.add(context['bike_id'])
    deployed=[m for m in valid_models if m['id'] in selected];bank_file(deployed,OUT/'deployment.bank')
    config={'schema':5,'enhanced':True,'feature_schema':SCHEMA,'max_detections':3,'proposal_side':640,'head':{k:v for k,v in context.items() if k!='head'},'classifier':classifier,'validation_head_f1':context['head']['f1'],'dataset_sha256':digest(DATA/'dataset.json'),'binary_sha256':digest(CLI),'scene_split_verified':False}
    dump(OUT/'config.json',config);valpred=predict_rows(val,data,valid_models,config['head'],classifier);dump(OUT/'metrics_val.json',evaluate(val,valpred));dump(OUT/'predictions_val.json',valpred)
    dump(OUT/'validation_selection_frozen.json',{'config_sha256':digest(OUT/'config.json'),'deployment_bank_sha256':model_bank_digest(OUT/'deployment.bank'),'selected_model_sha256':{m['id']:digest(m['path']) for m in deployed},'selection_scope':'880 validation images only; no test metrics used'})
    print('FROZEN',config,flush=True)
    # Run only the deployment bank on test: exact selected proposal prefixes and scores.
    data=scan(test,deployed,'test_final',hires=config['head']['hires']);pred=predict_rows(test,data,deployed,config['head'],classifier)
    dump(OUT/'coverage_all_test.json',coverage_summary(test,data));dump(OUT/'predictions_all_test_plain.json',pred)
    bounded=[r for r in test if len(r['objects'])<=3];keys={r['image'] for r in bounded};boundedpred={k:v for k,v in pred.items() if k in keys}
    dump(OUT/'predictions_test_plain.json',boundedpred);metrics=evaluate(bounded,boundedpred);allmetrics=evaluate(test,pred);dump(OUT/'metrics_test.json',metrics);dump(OUT/'metrics_all_test.json',allmetrics)
    oracle_y=np.concatenate([f['oracle_y'] for f in data]);oracle_scores=np.concatenate([f['oracle_scores'] for f in data]);dump(OUT/'oracle_classification_test.json',classification_metrics(oracle_y,oracle_scores[:,0],classifier['threshold']))
    bounded_data=[f for r,f in zip(test,data) if r['image'] in keys]
    by=np.concatenate([f['oracle_y'] for f in bounded_data]);bs=np.concatenate([f['oracle_scores'] for f in bounded_data])
    dump(OUT/'oracle_classification_bounded_test.json',classification_metrics(by,bs[:,0],classifier['threshold']))
    old_all=json.loads((ROOT/'reports/roi/comparison_all_test.json').read_text());comparison={'improved':json.loads((ROOT/'reports/improved/metrics_test.json').read_text()),'roi':json.loads((ROOT/'reports/roi/metrics_test.json').read_text()),'enhanced':metrics,'box_histogram':dict(Counter(map(len,boundedpred.values())))}
    dump(OUT/'comparison.json',comparison);dump(OUT/'comparison_all_test.json',{**{k:old_all[k] for k in ['improved','roi']},'enhanced':allmetrics})
    # Context ablation is evaluated under the same frozen weights and thresholds.
    if config['head']['context_penalty']>0:
        without={**config['head'],'context_penalty':0};dump(OUT/'context_off_test.json',evaluate(bounded,{k:v for k,v in predict_rows(test,data,deployed,without,classifier).items() if k in keys}))
    print('COMPLETE',json.dumps(metrics),flush=True)


def detect(binary,gray,color,models):
    config=json.loads((models/'config.json').read_text())
    if config.get('feature_schema')!=SCHEMA:raise ValueError('Unsupported enhanced feature schema')
    head=config['head'];classifier=config['classifier'];args=[binary,'detect',gray,color,models/'deployment.bank',head['global_id'],head.get('small_id','-'),classifier['id'],head.get('bike_id','-'),head['global_threshold'],head['small_threshold'],classifier['threshold'],head['context_penalty'],head.get('bike_threshold',0),int(head['small_enabled']),int(head['hires'])]
    text=invoke(*args);out=[]
    for line in text.splitlines():
        values=list(map(float,line.split()));out.append({'box':values[:4],'head_score':values[4],'helmet_score':values[5],'label':int(values[6])})
    return out


def deployed_models(folder):
    import shlex
    rows=[]
    for line in (folder/'deployment.bank').read_text().splitlines():
        if not line.strip():continue
        role,name,offset,dim,path=shlex.split(line)
        path=Path(path);path=path if path.is_absolute() else folder/path
        rows.append({'role':role,'id':name,'offset':int(offset),'dim':int(dim),'path':str(path)})
    return rows


def evaluate_config(args):
    config=json.loads((args.models/'config.json').read_text())
    if config.get('feature_schema')!=SCHEMA:raise ValueError('Unsupported enhanced feature schema')
    records=[{**r,'bikes':[]} for r in json.loads((args.data/'dataset.json').read_text()) if r['split']==args.split]
    args.output.mkdir(parents=True,exist_ok=True);manifest=args.output/f'{args.split}.frames'
    # Caller can supply a different processed root, while raw source names stay in the manifest.
    lines=[]
    for r in records:
        line=[json.dumps(str(args.data/r['image'])),json.dumps(str(RAW/r['source'])),str(len(r['objects']))]
        line.extend(str(v) for o in r['objects'] for v in [*o['box'],o['label']]);line.append('0');lines.append(' '.join(line)+'\n')
    manifest.write_text(''.join(lines));binary=args.binary if args.binary.name=='enhanced_cli' else args.binary.parent/'enhanced_cli'
    target=args.output/f'{args.split}.tsv';start=time.monotonic()
    subprocess.run(list(map(str,[binary,'scan',manifest,args.models/'deployment.bank',target,int(config['head']['hires'])])),check=True)
    models=deployed_models(args.models);data=load_scan(records,target,models);pred=predict_rows(records,data,models,config['head'],config['classifier']);metric=evaluate(records,pred)
    y=np.concatenate([f['oracle_y'] for f in data]);scores=np.concatenate([f['oracle_scores'] for f in data])
    metric['crop_classification']=classification_metrics(y,scores[:,0],config['classifier']['threshold']);metric['process_wall_seconds']=time.monotonic()-start
    dump(args.output/f'predictions_{args.split}_plain.json',pred);dump(args.output/f'metrics_{args.split}.json',{'split':args.split,'scene_split_verified':False,'metrics':{'plain':metric}});print(json.dumps(metric,indent=2))


def predict(args):
    config=json.loads((args.models/'config.json').read_text())
    with Image.open(args.image) as opened:im=opened.convert('RGB')
    scale=min(1,640/max(im.size));size=tuple(max(1,round(v*scale)) for v in im.size)
    working=im if size==im.size else im.resize(size,Image.Resampling.BILINEAR)
    with tempfile.TemporaryDirectory() as folder:
        folder=Path(folder);gray=folder/'input.pgm';working.convert('L').save(gray)
        if args.image.suffix.lower() in ['.jpg','.jpeg'] and size==im.size:color=args.image
        else:
            color=folder/'input.ppm';working.save(color)
        detections=detect(args.binary,gray,color,args.models)
    sx,sy=im.width/working.width,im.height/working.height
    detections=[{**d,'box':[v*(sx if i%2==0 else sy) for i,v in enumerate(d['box'])]} for d in detections]
    draw=ImageDraw.Draw(im)
    for d in detections:
        x,y,w,h=d['box'];draw.rectangle([x,y,x+w,y+h],outline={1:'lime',-1:'red',0:'yellow'}[d['label']],width=2)
    args.output.parent.mkdir(parents=True,exist_ok=True);im.save(args.output);dump(args.output.with_suffix('.json'),{'detections':detections,'feature_schema':SCHEMA,'context_penalty':config['head']['context_penalty']});print('Saved',args.output)


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    for name in ['prepare','extract','train']:sub.add_parser(name)
    q=sub.add_parser('predict');q.add_argument('--image',type=Path,required=True);q.add_argument('--models',type=Path,default=ROOT/'models/enhanced');q.add_argument('--binary',type=Path,default=CLI);q.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OMP_DYNAMIC','FALSE')
    if args.command=='prepare':prepare()
    elif args.command=='extract':run_extract(OUT/'train.frames',OUT/'features')
    elif args.command=='train':train()
    else:predict(args)

if __name__=='__main__':main()
