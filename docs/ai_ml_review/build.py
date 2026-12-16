"""Generate the editable internal review from the frozen slide content."""
import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
HERE=Path(__file__).resolve().parent
D=json.loads((HERE/'slides.json').read_text())
p=Presentation()
p.slide_width=Inches(13.333333);p.slide_height=Inches(7.5)
navy='142538';teal='087C77';dark='203244';muted='526575';light='F0F5F5';white='FFFFFF'
def rgb(v):return RGBColor.from_string(v)
def shape(s,x,y,w,h,c):
    a=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h));a.fill.solid();a.fill.fore_color.rgb=rgb(c);a.line.fill.background();return a
def text(s,x,y,w,h,txt,size=18,color=dark,bold=False,align=None,link=None):
    a=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));f=a.text_frame
    f.clear();f.word_wrap=True;f.margin_left=f.margin_right=Inches(0);f.margin_top=f.margin_bottom=Inches(0)
    for i,line in enumerate(txt.split('\n')):
        q=f.paragraphs[0] if i==0 else f.add_paragraph()
        if align:q.alignment=align
        q.space_after=Pt(0);q.line_spacing=1.03
        r=q.add_run();r.text=line;r.font.name='Aptos';r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=rgb(color)
        if link:r.hyperlink.address=link;r.font.color.rgb=rgb(teal)
    return a
for i,d in enumerate(D,1):
    s=p.slides.add_slide(p.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb(white)
    shape(s,0,0,13.333,0.12,teal)
    text(s,.55,.28,12.3,.26,'SELF-ABSTRACTING NETWORKS  /  '+d['section'],11,teal,True)
    title=d['title'];sz=31 if len(title)<64 else 28
    text(s,.55,.67,12.24,.65,title,sz,navy,True)
    text(s,.57,1.37,12.05,.65,d['subtitle'],17,muted)
    for j,(label,body) in enumerate(d['blocks']):
        x=.56+(j%2)*6.17;y=2.05+(j//2)*1.68
        shape(s,x,y,6.02,1.56,light)
        shape(s,x,y,.045,1.56,teal)
        text(s,x+.17,y+.10,5.69,.25,label,11,teal,True)
        text(s,x+.17,y+.40,5.69,1.12,body,16,dark)
    shape(s,.56,5.53,12.19,.86,navy)
    text(s,.73,5.61,11.85,.21,'INTERPRETATION / LIMITATION',10,'9CDDD5',True)
    text(s,.73,5.89,11.85,.44,d['take'],14.5,white)
    x=.57
    for label,url in d['refs']:
        w=min(3.2,.13*len(label)+.42)
        if x+w>12.72:break
        text(s,x,6.57,w,.30,label+' ↗',11,teal,False,link=url);x+=w+.17
    shape(s,.56,6.99,12.19,.012,'D2DEDF')
    text(s,.56,7.09,10.8,.21,'INTERNAL RESEARCH REVIEW  •  16 DEC 2026  •  SNAPSHOT e59ad59',10,muted)
    text(s,11.53,7.09,1.22,.21,f'{i} / {len(D)}',10,muted,False,PP_ALIGN.RIGHT)
p.core_properties.title='Feature-first learning and self-abstraction: research directions, discoveries and novelty'
p.core_properties.subject='Internal AI/ML research review, snapshot e59ad59'
p.save(HERE/'feature_first_ai_ml_review.pptx')
