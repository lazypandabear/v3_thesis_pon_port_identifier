#!/usr/bin/env python3
"""Generate stable 2D audit-style ROI box CVAT annotations from nap_face anchors.

This is a safer corrected version for CVAT inspection:
- Uses original images and original 4-point CVAT coordinates.
- Treats nap_face as a side-face anchor only.
- Builds 24 rectangular ROI boxes that extend from the side-face strip toward
  the visible connector/FIC region using the audit ratios from app/nap_grid_axes.py:
  width = port-row-height * 3.05, height = port-row-height * 1.15.
- Avoids unstable PnP on edge-clipped/extreme-angle four-point anchors.
"""
from __future__ import annotations

import argparse, csv, json, math, re, shutil, zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.dom import minidom

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_STATUS_VALUES = ["occupied", "vacant_with_dustcap", "vacant_without_dustcap", "unknown"]
ROI_WIDTH_TO_PORT_HEIGHT_RATIO = 3.05
ROI_HEIGHT_TO_PORT_HEIGHT_RATIO = 1.15
ROW_COUNT = 12
PORTS_PER_IMAGE = 24
NS = {
    "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def add_text(parent, tag, text=None, **attrs):
    el = ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})
    if text is not None:
        el.text = str(text)
    return el


def prettify_xml(root):
    return minidom.parseString(ET.tostring(root, encoding="utf-8")).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def parse_points(s):
    pts=[]
    for pair in s.split(';'):
        x,y=pair.split(','); pts.append((float(x),float(y)))
    if len(pts)!=4: raise ValueError(f"Expected 4 points, got {len(pts)}")
    return pts


def norm(v):
    return math.hypot(v[0],v[1])


def unit(v, fallback=(1.0,0.0)):
    n=norm(v)
    if n<1e-6: return fallback
    return (v[0]/n, v[1]/n)


def dot(a,b): return a[0]*b[0]+a[1]*b[1]
def add(a,b): return (a[0]+b[0],a[1]+b[1])
def sub(a,b): return (a[0]-b[0],a[1]-b[1])
def mul(a,s): return (a[0]*s,a[1]*s)
def interp(a,b,t): return (a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t)


def order_quad_top_bottom_lr(pts):
    # Returns tl,tr,br,bl in image coordinate terms, regardless of CVAT click order.
    p=sorted(pts, key=lambda q:(q[1],q[0]))
    top=sorted(p[:2], key=lambda q:q[0])
    bot=sorted(p[2:], key=lambda q:q[0])
    tl,tr=top[0],top[1]
    bl,br=bot[0],bot[1]
    return tl,tr,br,bl


def row_axes(tl,tr,br,bl,t):
    left=interp(tl,bl,t)
    right=interp(tr,br,t)
    u=unit(sub(right,left))  # across side-face row, image-left to image-right usually
    v=unit((-(u[1]), u[0]))
    # Ensure v points generally downward by comparing row center movement.
    down=unit(sub(interp(interp(tl,bl,min(1,t+0.05)), interp(tr,br,min(1,t+0.05)), 0.5), interp(left,right,0.5)), fallback=(0,1))
    if dot(v, down)<0: v=mul(v,-1)
    return left,right,u,v


def roi_boxes_from_face(face_pts, img_w, img_h):
    tl,tr,br,bl=order_quad_top_bottom_lr(face_pts)
    boxes=[]
    # For this dataset/audit view, FIC/port ROI extends to image-right from the side-face anchor.
    # Use image +x, but align to each row's local side-face angle to keep boxes rotated/axis-bounded consistently.
    image_right=(1.0,0.0)
    for row in range(ROW_COUNT):
        r0=row/ROW_COUNT; r1=(row+1)/ROW_COUNT; rc=(row+0.5)/ROW_COUNT
        l0,r0p,u0,v0=row_axes(tl,tr,br,bl,r0)
        l1,r1p,u1,v1=row_axes(tl,tr,br,bl,r1)
        lc,rcp,u,v=row_axes(tl,tr,br,bl,rc)
        # Side row polygon and scale.
        row_pts=[l0,r0p,r1p,l1]
        proj_v=[dot(p,v) for p in row_pts]
        row_h=max(4.0, max(proj_v)-min(proj_v))
        roi_w=max(12.0, row_h*ROI_WIDTH_TO_PORT_HEIGHT_RATIO)
        roi_h=max(6.0, row_h*ROI_HEIGHT_TO_PORT_HEIGHT_RATIO)
        # Extension direction: choose local row axis sign that points most toward image-right.
        e=u if dot(u,image_right)>=0 else mul(u,-1)
        # Row center on the image-right side of nap_face; this anchors the first/near column.
        anchor=rcp if dot(sub(rcp,lc), image_right)>=0 else lc
        # Two visual columns: column 1/right is nearest side-face; column 2/left is farther outward.
        # Add small gap to separate columns but keep FIC ROI coverage.
        gap=0.12*roi_w
        centers=[add(anchor, mul(e, roi_w*0.50)), add(anchor, mul(e, roi_w*1.50 + gap))]
        for c,center in enumerate(centers):
            corners=[
                add(add(center,mul(e,-roi_w/2)),mul(v,-roi_h/2)),
                add(add(center,mul(e, roi_w/2)),mul(v,-roi_h/2)),
                add(add(center,mul(e, roi_w/2)),mul(v, roi_h/2)),
                add(add(center,mul(e,-roi_w/2)),mul(v, roi_h/2)),
            ]
            xs=[p[0] for p in corners]; ys=[p[1] for p in corners]
            raw_xtl, raw_ytl, raw_xbr, raw_ybr = min(xs), min(ys), max(xs), max(ys)
            # Preserve ROI size near image boundaries by shifting the rectangle
            # back into frame instead of clipping both sides to the same edge.
            bw = min(max(4.0, raw_xbr - raw_xtl), img_w - 1.0)
            bh = min(max(4.0, raw_ybr - raw_ytl), img_h - 1.0)
            xtl = raw_xtl
            ytl = raw_ytl
            if xtl < 0: xtl = 0.0
            if ytl < 0: ytl = 0.0
            if xtl + bw > img_w - 1.0: xtl = max(0.0, img_w - 1.0 - bw)
            if ytl + bh > img_h - 1.0: ytl = max(0.0, img_h - 1.0 - bh)
            xbr = xtl + bw
            ybr = ytl + bh
            boxes.append({'row':row,'col_index':c,'xtl':xtl,'ytl':ytl,'xbr':xbr,'ybr':ybr,'poly':corners})
    # Reorder to relative port numbering: for each splitter, rows 0-3 col0 => ports 1-4, rows 0-3 col1 => ports 5-8.
    by_row_col={(b['row'],b['col_index']):b for b in boxes}
    out=[]
    for rel in range(1,25):
        splitter=(rel-1)//8
        pnum=((rel-1)%8)+1
        col=0 if pnum<=4 else 1
        row=splitter*4 + ((pnum-1)%4)
        b=dict(by_row_col[(row,col)])
        b['relative_port_number']=rel
        out.append(b)
    return out


def load_xlsx_cells(xlsx):
    with zipfile.ZipFile(xlsx) as z:
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            root=ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in root.findall('a:si',NS): shared.append(''.join(t.text or '' for t in si.findall('.//a:t',NS)))
        wb=ET.fromstring(z.read('xl/workbook.xml')); rels=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        rid_to_target={r.attrib['Id']:r.attrib['Target'] for r in rels}
        out={}
        for s in wb.findall('.//a:sheet',NS):
            name=s.attrib['name']; rid=s.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
            target=rid_to_target[rid]; path='xl/'+target.lstrip('/') if not target.startswith('xl/') else target
            root=ET.fromstring(z.read(path)); cells={}
            for c in root.findall('.//a:c',NS):
                ref=c.attrib.get('r',''); t=c.attrib.get('t'); v=c.find('a:v',NS); is_el=c.find('a:is',NS); val=''
                if t=='s' and v is not None: val=shared[int(v.text or '0')]
                elif t=='inlineStr' and is_el is not None: val=''.join(x.text or '' for x in is_el.findall('.//a:t',NS))
                elif v is not None: val=v.text or ''
                if val: cells[ref]=val
            out[name]=cells
        return out


def load_status(xlsx):
    sheet=load_xlsx_cells(xlsx).get('ThreeClass_8_8_8_Matrix')
    if not sheet: raise RuntimeError('ThreeClass_8_8_8_Matrix not found')
    m={'T1':{},'T2':{},'T3':{}}
    for r in range(2,26):
        pid=sheet.get(f'A{r}','').strip()
        if not pid: continue
        for col,cfg in [('C','T1'),('D','T2'),('E','T3')]:
            st=sheet.get(f'{col}{r}','unknown').strip()
            if st not in VALID_STATUS_VALUES: st='unknown'
            m[cfg][pid]=st
    return m


def t_config(stem):
    mm=re.match(r'T(\d+)_',stem)
    return f"T{((int(mm.group(1))-1)%3)+1}" if mm else 'T1'


def attrs_for_rel(rel,status):
    splitter=((rel-1)//8)+1; pnum=((rel-1)%8)+1; column=1 if pnum<=4 else 2; pid=f'NP{splitter}_P{pnum}'
    return {'status':status,'column':str(column),'splitter':str(splitter),'splitter_number':str(splitter),'splitter_port':str(pnum),'port_number':str(pnum),'relative_port_number':str(rel),'port_id':pid}


def build_root(task_name,n):
    root=ET.Element('annotations'); add_text(root,'version','1.1'); meta=add_text(root,'meta'); task=add_text(meta,'task')
    now=datetime.now().isoformat(timespec='seconds')
    for k,v in [('id','0'),('name',task_name),('size',n),('mode','annotation'),('overlap','0'),('bugtracker',''),('created',now),('updated',now),('subset','Train'),('start_frame','0'),('stop_frame',max(0,n-1)),('frame_filter','')]: add_text(task,k,v)
    labels=add_text(task,'labels'); lab=add_text(labels,'label'); add_text(lab,'name','port'); add_text(lab,'color','#ff6b6b'); add_text(lab,'type','rectangle'); attrs=add_text(lab,'attributes')
    defs=[('status','select','\n'.join(VALID_STATUS_VALUES)),('column','select','1\n2'),('splitter','select','1\n2\n3'),('splitter_number','select','1\n2\n3'),('splitter_port','select','\n'.join(map(str,range(1,9)))),('port_number','select','\n'.join(map(str,range(1,9)))),('relative_port_number','select','\n'.join(map(str,range(1,25)))),('port_id','text','')]
    for name,it,vals in defs:
        a=add_text(attrs,'attribute'); add_text(a,'name',name); add_text(a,'mutable','False'); add_text(a,'input_type',it); add_text(a,'default_value',vals.split('\n')[0] if vals else ''); add_text(a,'values',vals)
    add_text(task,'segments'); owner=add_text(task,'owner'); add_text(owner,'username','lazypandabear'); add_text(owner,'email',''); add_text(task,'source','Stable 2D audit-style ROI boxes from nap_face anchors'); add_text(meta,'dumped',now)
    return root


def resolve_image(name, images_dir, extracted):
    base=Path(name).name
    for c in [images_dir/base, extracted/name, extracted/base]:
        if c.exists(): return c
    hits=list(PROJECT_ROOT.glob(f'**/{base}'))
    return hits[0] if hits else None


def draw_overlay(img_path, rows, out_path):
    im=Image.open(img_path).convert('RGB'); d=ImageDraw.Draw(im)
    try: font=ImageFont.truetype('DejaVuSans.ttf',28)
    except Exception: font=None
    for r in rows:
        d.rectangle([r['xtl'],r['ytl'],r['xbr'],r['ybr']], outline=(255,70,70), width=5)
        d.text((r['xtl']+5,r['ytl']+5), r['relative_port_number'], fill=(255,255,0), font=font)
    out_path.parent.mkdir(parents=True,exist_ok=True); im.save(out_path,quality=92)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--fourpoint-zip',required=True); ap.add_argument('--images-dir',default='outputs/traditional_detection_train_dataset3_1_180_20260704/images_cvat'); ap.add_argument('--xlsx',default='outputs/dataset_planning/NAP_Port_Status_Dataset_Configuration_Matrix.xlsx'); ap.add_argument('--output-dir',default='outputs/traditional_detection_train_dataset3_1_180_roi_boxes_2d_20260704'); ap.add_argument('--task-name',default='TRAIN SET FOR TRADITIONAL DETECTION'); ap.add_argument('--overlay-count',type=int,default=24); args=ap.parse_args()
    zpath=Path(args.fourpoint_zip); zpath=zpath if zpath.is_absolute() else PROJECT_ROOT/zpath
    images_dir=PROJECT_ROOT/args.images_dir; xlsx=PROJECT_ROOT/args.xlsx; out_dir=PROJECT_ROOT/args.output_dir; out_imgs=out_dir/'images_cvat'; out_ov=out_dir/'qa_overlays'; ext=out_dir/'_fourpoint_source'
    if out_dir.exists(): shutil.rmtree(out_dir)
    out_imgs.mkdir(parents=True); out_ov.mkdir(parents=True); ext.mkdir(parents=True)
    with zipfile.ZipFile(zpath) as z: z.extractall(ext)
    ann_candidates=sorted(ext.rglob('annotations.xml'))
    if not ann_candidates:
        raise FileNotFoundError(f'No annotations.xml found after extracting {zpath}')
    src_ann=ann_candidates[0]
    for cand in ann_candidates:
        try:
            cand_root=ET.parse(cand).getroot()
            if cand_root.find(".//polygon[@label='nap_face']") is not None:
                src_ann=cand
                break
        except Exception:
            continue
    src_root=ET.parse(src_ann).getroot(); src_images=src_root.findall('image')
    status_by=load_status(xlsx); root=build_root(args.task_name,len(src_images))
    rows=[]; bad=[]; status_c=Counter(); col_c=Counter(); split_c=Counter(); rel_c=Counter(); widths=[]; heights=[]
    for idx,src_im in enumerate(src_images):
        name=src_im.get('name',''); base=Path(name).name; nap=src_im.find("polygon[@label='nap_face']")
        if nap is None: bad.append((base,'missing nap_face')); continue
        img_src=resolve_image(name,images_dir,ext)
        if img_src is None: bad.append((base,'missing image')); continue
        dst=out_imgs/base; shutil.copy2(img_src,dst)
        with Image.open(dst) as img: img_w,img_h=img.size
        face=parse_points(nap.get('points',''))
        boxes=roi_boxes_from_face(face,img_w,img_h)
        im_el=add_text(root,'image',id=str(idx),name=base,width=str(img_w),height=str(img_h))
        cfg=t_config(Path(base).stem); ov_rows=[]
        for b in boxes:
            rel=b['relative_port_number']; attrs=attrs_for_rel(rel,'unknown'); attrs['status']=status_by[cfg].get(attrs['port_id'],'unknown')
            xtl,ytl,xbr,ybr=b['xtl'],b['ytl'],b['xbr'],b['ybr']
            if xbr-xtl<3 or ybr-ytl<3: bad.append((base,f'tiny/invalid rel {rel}: {(xtl,ytl,xbr,ybr)}')); continue
            bel=add_text(im_el,'box',label='port',source='manual',occluded='0',xtl=f'{xtl:.2f}',ytl=f'{ytl:.2f}',xbr=f'{xbr:.2f}',ybr=f'{ybr:.2f}',z_order='0')
            for k in ['status','column','splitter','splitter_number','splitter_port','port_number','relative_port_number','port_id']: add_text(bel,'attribute',attrs[k],name=k)
            row={'image':base,'config':cfg,**attrs,'xtl':round(xtl,2),'ytl':round(ytl,2),'xbr':round(xbr,2),'ybr':round(ybr,2),'bbox_2d':json.dumps([round(xtl,2),round(ytl,2),round(xbr-xtl,2),round(ybr-ytl,2)]),'source_nap_face_points':nap.get('points','')}
            rows.append(row); ov_rows.append(row); status_c[attrs['status']]+=1; col_c[attrs['column']]+=1; split_c[attrs['splitter']]+=1; rel_c[attrs['relative_port_number']]+=1; widths.append(xbr-xtl); heights.append(ybr-ytl)
        if idx<args.overlay_count: draw_overlay(dst,ov_rows,out_ov/f'{idx:03d}_{Path(base).stem}_roi_2d.jpg')
    if bad: raise RuntimeError(f'Bad records: {bad[:10]} total={len(bad)}')
    xml_path=out_dir/'annotations.xml'; xml_path.write_text(prettify_xml(root),encoding='utf-8')
    manifest=out_dir/'manifest.csv'; fields=['image','config','status','column','splitter','splitter_number','splitter_port','port_number','relative_port_number','port_id','xtl','ytl','xbr','ybr','bbox_2d','source_nap_face_points']
    with manifest.open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    readme=out_dir/'CVAT_IMPORT_README.md'; readme.write_text(f'''# CVAT import: TRAIN SET FOR TRADITIONAL DETECTION — stable 2D audit-style ROI boxes

This package uses the original images and the original CVAT four-point `nap_face` coordinates. The four points are used only as side-face anchors; each port is exported as a rectangular ROI box around the visible connector/FIC area using the same audit sizing ratios.

## Import steps
1. Create task: `TRAIN SET FOR TRADITIONAL DETECTION`
2. Upload images from: `{out_imgs}`
3. Create label: `port`, type: rectangle/box
4. Add attributes: `status`, `column`, `splitter`, `splitter_number`, `splitter_port`, `port_number`, `relative_port_number`, `port_id`
5. Actions → Upload annotations
6. Format: `CVAT for images 1.1`
7. Upload: `{xml_path}`

## Attribute mapping
- right column = `1`; left column = `2`
- per splitter, `port_number` = `1..8`
- `port_number` resets every splitter
- `relative_port_number` = `1..24`
''',encoding='utf-8')
    zip_path=out_dir.with_suffix('.zip')
    if zip_path.exists(): zip_path.unlink()
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p,arc in [(xml_path,'annotations.xml'),(manifest,'manifest.csv'),(readme,'CVAT_IMPORT_README.md')]: z.write(p,arc)
        for img in sorted(out_imgs.glob('*.jpg')): z.write(img,f'images_cvat/{img.name}')
        for ov in sorted(out_ov.glob('*.jpg')): z.write(ov,f'qa_overlays/{ov.name}')
    print(json.dumps({'output_dir':str(out_dir),'zip':str(zip_path),'images':len(list(out_imgs.glob('*.jpg'))),'xml_images':len(root.findall('image')),'boxes':len(root.findall('.//box[@label="port"]')),'manifest_rows':len(rows),'qa_overlays':len(list(out_ov.glob('*.jpg'))),'status_counts':dict(status_c),'column_counts':dict(col_c),'splitter_counts':dict(split_c),'relative_unique':len(rel_c),'avg_box_w':round(sum(widths)/len(widths),2),'avg_box_h':round(sum(heights)/len(heights),2),'min_box_w':round(min(widths),2),'max_box_w':round(max(widths),2),'min_box_h':round(min(heights),2),'max_box_h':round(max(heights),2)},indent=2))

if __name__=='__main__': main()
