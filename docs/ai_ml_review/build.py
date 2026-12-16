"""Build the concise, editable internal AI/ML review."""
import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
HERE=Path(__file__).resolve().parent
D=json.loads((HERE/'slides.json').read_text())
p=Presentation();p.slide_width=Inches(13.333333);p.slide_height=Inches(7.5)
navy='142538';teal='087C77';dark='203244';muted='526575';light='F0F5F5';white='FFFFFF';gray='A5B4BC'
def rgb(v):return RGBColor.from_string(v)
def shape(s,x,y,w,h,c):
 a=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h));a.fill.solid();a.fill.fore_color.rgb=rgb(c);a.line.fill.background();return a
def text(s,x,y,w,h,txt,size=18,color=dark,bold=False,align=None,link=None):
 a=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));f=a.text_frame;f.clear();f.word_wrap=True;f.margin_left=f.margin_right=f.margin_top=f.margin_bottom=Inches(0)
 for i,line in enumerate(txt.split('\n')):
  q=f.paragraphs[0] if i==0 else f.add_paragraph();q.space_after=Pt(0);q.line_spacing=1.08
  if align:q.alignment=align
  r=q.add_run();r.text=line;r.font.name='Aptos';r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=rgb(color)
  if link:r.hyperlink.address=link;r.font.color.rgb=rgb(teal);r.font.underline=True
 return a
def panel(s,x,y,w,h,label,body,size=21):
 shape(s,x,y,w,h,light);shape(s,x,y,.055,h,teal)
 text(s,x+.22,y+.21,w-.44,.35,label,13,teal,True)
 text(s,x+.22,y+.76,w-.44,h-.95,body,size)
for i,d in enumerate(D,1):
 s=p.slides.add_slide(p.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb(white)
 shape(s,0,0,13.333,.12,teal)
 text(s,.58,.29,12.15,.27,'SELF-ABSTRACTING NETWORKS   /   '+d['section'],11,teal,True)
 text(s,.58,.73,12.16,.72,d['title'],29 if len(d['title'])>55 else 32,navy,True)
 text(s,.60,1.49,12.03,.55,d['subtitle'],18,muted)
 kind=d['kind'];b=d['blocks']
 if kind in ('why','two'):
  for j,(label,body) in enumerate(b):panel(s,.6+j*6.12,2.20,5.99,3.05,label,body,22 if kind=='why' else 21)
 elif kind=='metrics':
  for j,(label,num,body) in enumerate(b):
   x=.6+j*6.12;shape(s,x,2.2,5.99,3.05,light)
   text(s,x+.22,2.41,5.55,.38,label,13,teal,True)
   text(s,x+.22,2.96,5.55,.8,num,38,navy,True)
   text(s,x+.22,3.94,5.55,1.04,body,19)
 elif kind=='math':
  for j,(num,body) in enumerate(b):
   x=.6+j*4.08;shape(s,x,2.20,3.94,3.05,light)
   text(s,x+.20,2.53,3.54,.7,num,29,teal,True)
   text(s,x+.20,3.48,3.54,1.52,body,18)
 elif kind=='flow':
  for j,(label,body) in enumerate(b):
   x=.6+(j%2)*6.12;y=2.16+(j//2)*1.59;shape(s,x,y,5.99,1.48,light)
   text(s,x+.18,y+.13,5.63,.30,label,13,teal,True)
   text(s,x+.18,y+.51,5.63,.84,body,17)
 elif kind=='results':
  for j,(label,vals) in enumerate(b):
   x=.6+j*6.12;shape(s,x,2.17,5.99,3.08,light);text(s,x+.18,2.37,5.63,.31,label,13,teal,True)
   for k,(name,v) in enumerate(vals):
    y=2.88+k*.71;text(s,x+.18,y,5.0,.27,name,15,dark,k==1);text(s,x+4.91,y,.84,.27,f'{v:.3f}',15,dark,True,PP_ALIGN.RIGHT)
    shape(s,x+.18,y+.32,5.58,.16,'D9E3E6');shape(s,x+.18,y+.32,5.58*v/.55,.16,teal if k==1 else gray)
 elif kind=='repo':
  for j,(name,body,url) in enumerate(b):
   y=2.17+j*.78
   text(s,.64,y,4.22,.42,name,17,teal,True,link=url);text(s,4.95,y,7.73,.61,body,16)
   shape(s,.62,y+.68,12.08,.012,'D2DEDF')
 shape(s,.60,5.48,12.11,.95,navy)
 text(s,.78,5.60,11.75,.23,'TAKEAWAY',10,'9CDDD5',True)
 text(s,.78,5.88,11.75,.46,d['take'],14.5,white)
 # Two or three clickable references, always visible and never silently truncated.
 refs=d['refs'];w=12.1/len(refs)
 for j,(label,url) in enumerate(refs):
  text(s,.60+j*w,6.60,w-.12,.39,label,11,teal,link=url)
 shape(s,.60,7.05,12.11,.012,'D2DEDF')
 text(s,.60,7.14,10.6,.22,'INTERNAL RESEARCH REVIEW  •  DEC 2026  •  feature / grokking / motifscan = source branches',9,muted)
 text(s,11.50,7.14,1.20,.22,f'{i} / {len(D)}',10,muted,False,PP_ALIGN.RIGHT)
p.core_properties.title='Self-abstracting networks and features-first learning'
p.core_properties.subject='Internal AI/ML review — why, what, how'
p.save(HERE/'feature_first_ai_ml_review.pptx')
