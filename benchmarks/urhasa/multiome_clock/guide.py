from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
import json, pandas as pd,numpy as np
c=Canvas("Multiome-clock.pdf",pagesize=A4)
c.setTitle("Do RNA and chromatin tell the same time?")
c.setAuthor("OpenAI Codex")
W,H=A4
L=53; R=W-L; A=R-L
teal='#006D68'; ochre='#98581B'; ink='#1D2C3D'; slate='#42566B';wire='#222222'
def txt(x,y,t,size=11.2,font='Helvetica',color=ink,align='left'):
    c.setFillColor(HexColor(color));c.setFont(font,size)
    {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,H-y,str(t))
def line(x,y,a,b,col=wire,width=.8):
    c.setStrokeColor(HexColor(col));c.setLineWidth(width);c.line(x,H-y,a,H-b)
def p(y,t,size=11.5,font='Times-Roman',x=L,w=A,color=ink,lead=15):
    b=Paragraph(t,ParagraphStyle("t",fontName=font,fontSize=size,textColor=HexColor(color),leading=lead))
    _,h=b.wrap(w,999);b.drawOn(c,x,H-y-h);print('p',round(y),round(y+h));return y+h
def title(i,r,t):
    txt(L,48,'SELF-ABSTRACTING NETWORKS   /   PRACTICAL',10,'Helvetica-Bold',teal)
    txt(R,48,r+'   /   '+str(i),10,'Helvetica-Bold',teal,'right')
    line(L,57,R,57,teal)
    txt(L,84,t,20,'Helvetica-Bold')
def sub(y,t):txt(L,y,t,13,'Helvetica-Bold',teal)
def note(y,h,t):
    c.setFillColor(HexColor('#EAF4F3'));c.rect(L,H-y-h,A,h,stroke=0,fill=1)
    assert p(y+9,t,10.5,'Helvetica',L+10,A-20,ink,14)<=y+h-4
repo='https://github.com/jutaipal/self-abstracting-networks/tree/12266fd04922945352aa359da5dbe254302f429e/benchmarks/urhasa/multiome_clock'
geo='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE276058'
def end(label):
    line(L,775,R,775,slate,.5)
    txt(L,790,label,9.5,'Helvetica',slate)
    for x,t,url in [(L,'GSE276058',geo),(L+75,'Analysis and data tables',repo)]:
        txt(x,806,t,9.5,'Helvetica',teal);c.linkURL(url,(x,H-808,x+c.stringWidth(t,'Helvetica',9.5),H-795))
    txt(R,806,'OpenAI Codex    /    2 January 2027    /    12266fd',9.5,'Helvetica',slate,'right')
    c.showPage()
def table(y,cols,headers,rows):
    line(L,y,R,y)
    for i,row in enumerate([headers]+rows):
        yy=y+15+i*21
        for j,t in enumerate(row):
            txt(L+cols[j],yy,t,10.4,'Helvetica-Bold' if not i else 'Helvetica',ink,'right' if j else 'left')
        if not i:line(L,yy+6,R,yy+6,slate,.45)
    line(L,yy+8,R,yy+8)
def path(xs,ys,col):
    for i in range(1,len(xs)):line(xs[i-1],ys[i-1],xs[i],ys[i],col,1.4)
    for x,y in zip(xs,ys):
        c.setFillColor(HexColor(col));c.circle(x,H-y,2.45,stroke=0,fill=1)
title(1,'The question','Do RNA and chromatin tell the same time?')
p(99,'In mouse neural differentiation, both assays recovered the order of most samples. Their readings agreed much less within an individual collection. A cell’s position in time explains only part of what RNA and chromatin accessibility share.')
note(158,48,'<b>61,717 paired nuclei</b> across eight collection times from 0 hours to day 10. Each prediction excluded every nucleus collected at the time being tested.')
sub(233,'Two views of the same nuclei')
p(244,'Single-cell RNA sequencing measures transcript abundance. Single-cell ATAC sequencing measures accessible chromatin. In the multiome data, both measurements come from the same nucleus. We asked how accurately each could predict when a sample was collected.')
table(307,[0,272,382,487],['Time predictor','All visits','Interior visits','Single nuclei'],[
['Training mean','3.07','2.19','3.07'],['Sequencing depth','2.76','2.63','11.89'],['RNA','0.74','0.29','1.50'],['ATAC','0.92','0.59','3.28'],['Average of RNA and ATAC','0.79','0.42','1.89']])
p(447,'Mean absolute error in days. The first two columns score the average prediction for each sample. The last scores individual nuclei, then averages by visit. Interior visits exclude day 0 and day 10.',10.4,'Helvetica',color=slate,lead=14)
sub(510,'What can we learn from the errors?')
p(524,'RNA gave the lowest average error. The final sample was particularly difficult. When day 10 was hidden, RNA estimated day 7.15 and ATAC estimated day 6.36. Both clocks compressed the end of the trajectory. Hiding a sample bracketed by other measurements was easier.')
p(585,'Across all 40,320 permutations of the time labels, only 15 assignments gave an RNA error as small as the observed one. Reassigning whole visits preserves the cells collected together. With a single library per time, the experiment still cannot distinguish every time effect from a processing effect.')
note(661,84,'<b>What changed from the dose experiment?</b> In the previous study we tested a product of dose and time. Here the question is whether two measurements tell us the same thing about a cell. The neural series has no dose gradient. Its eight visits allow a stronger test of timing, while dose dependence remains open.')
end('Mouse neural induction from de la Porte and colleagues. RNA and ATAC accessions GSM8490462 and GSM8490463.')
title(2,'The evidence','A shared trajectory with additional variation')
p(99,'Define progress as the projection of a sample onto the line from its starting state to its final state. Each assay sets its own endpoints. Separately, hide an entire visit and ask how much variation between nuclei one assay predicts in the other.')
prog=pd.read_csv('follow/progress.tsv',sep='\t')
rank=pd.read_csv('follow/rank.tsv',sep='\t')
for x,name in [(L,'a   Progress toward day 10'),(L+253,'b   Within-visit prediction')]:
    txt(x,177,name,11.7,'Helvetica-Bold',wire)
for i,x in enumerate([L+26,L+282]):
    w=166 if i==0 else 155
    line(x,209,x,326);line(x,326,x+w,326)
    for j,t in enumerate(['0','0.5','1'] if i==0 else ['0','2','4']):
        y=326-j*54
        line(x-3,y,x,y);txt(x-6,y+3.5,t,10,'Helvetica',wire,'right')
    for j,t in enumerate(['0','5','10'] if not i else ['1','8','128']):
        u=x+w*([0,.5,1][j] if not i else [0,3/7,1][j])
        line(u,326,u,329);txt(u,342,t,10,'Helvetica',wire,'center')
    txt(x+w/2,359,'Collection day' if not i else 'Number of directions',10,'Helvetica',wire,'center')
    txt(x,197,'Relative progress' if not i else 'Variance explained (%)',10,'Helvetica',wire)
    for key,col in [('atac',ochre),('rna',teal)]:
        if not i:
            z=prog.query('strict==0 and modality==@key')
            path(x+w*z.day.to_numpy()/10,326-108*z.projection.to_numpy(),col)
            if key=='atac':txt(x+82,211,'ATAC',10,'Helvetica',col)
            else:txt(x+65,267,'RNA',10,'Helvetica',col)
        else:
            model='original' if key=='rna' else 'conditional'
            cols=['1','2','4','8','16','32','64','128']
            z=rank.query('control==@model')[cols].mean().to_numpy()
            path(x+w*np.arange(8)/7,326-2700*z,col)
            txt(x+65,224 if key=='rna' else 286,'Standard' if key=='rna' else 'Extra controls',10,'Helvetica',col)
sub(395,'Does chromatin move first?')
p(407,'At all six intermediate visits, ATAC lay further along its own endpoint axis. The mean gap was 0.14 of the endpoint separation. It rose to 0.33 under stricter filtering and fell to 0.08 with a distance-based definition. Assay sensitivity, changes in cell mixtures and curved trajectories could all produce a lead. These snapshots cannot establish which molecular event came first.')
sub(500,'How much does the pairing tell us?')
p(513,'A single direction lets every predicted feature depend on one number calculated from the source assay. More directions allow independent changes. With each visit hidden in turn, the full linear map outperformed one direction at all eight visits in both directions.')
table(578,[0,250,356,487],['Target given source','One direction','Full map','Shuffled pairing'],[
['ATAC given RNA','2.24%','3.43%','-1.50%'],['RNA given ATAC','2.36%','3.35%','-1.96%']])
p(656,'We removed within-library depth trends and shuffled partners among nuclei with similar depths. Negative values mean the model performed worse than predicting no within-library deviation. Adding both assays’ depths and numbers of detected features as controls reduced the full map to 2.15% on average. The extra directions still helped.',10.6,'Helvetica',lead=14)
end('Panel a uses endpoints only to define the axes. Panel b averages both prediction directions. The rank sweep is exploratory.')
title(3,'Student practical','Reproduce the comparison and test the gate')
sub(115,'1   Read one prediction before fitting anything')
p(128,'Open the linked analysis directory on the <b>urhasa-single-cell-clock</b> branch. In <b>baseline/NE0_clock.tsv</b>, find MS8. Compare its RNA and ATAC estimates against day 10. Then look up MS8 in <b>baseline/NE0_maps.tsv</b>. Check whether the full map improves on one direction and on shuffled partners. Repeat with NE1, the stricter panel of 41,008 nuclei.')
sub(219,'2   Rebuild from the original matrices')
p(232,'Start at the repository root in a Linux environment with Python 3.12, GCC, curl and gzip. Use an isolated environment. Allow about 13 GB of scratch space. The script checks source hashes, constructs the panels and runs both directions. Full instructions are in the README.')
for i,t in enumerate(['d=benchmarks/urhasa/multiome_clock','nohup python3 -m pip install -r "$d/requirements.txt" > install.log 2>&1','nohup bash "$d/neural.sh" neural-data trial > run.log 2>&1 &','tail -f run.log']):txt(L+7,305+i*15,t,10.1,'Courier',ink)
sub(386,'3   Inspect a correction that the gate refused')
p(398,'In a separate test, four visits trained the maps. One more supplied examples to Semantic Composer (SC), one screened its proposal and one confirmed it. The eighth visit remained unseen. We rotated the test visit and repeated the analysis in both directions.')
p(460,'SC tried to correct the one-direction prediction using the difference between that prediction and the full map. urH-ASA translated and checked the arithmetic of the correction. H-ASA evaluated the result. The model family and genomic features were supplied by the study design.')
table(522,[0,320,487],['Predictor','RNA to ATAC','ATAC to RNA'],[
['One direction','2.36%','2.44%'],['SC before the gate','3.38%','3.36%'],['H-ASA after the gate','2.36%','2.44%'],['Full map','3.43%','3.42%']])
p(642,'SC improved on one direction in 14 of 16 held-out comparisons and tied twice. The gate flagged suppressed variation in every proposal. The full map had the highest average score.')
note(693,62,'<b>Next test.</b> Before looking at a new cohort, specify how to distinguish shrinkage caused by measurement noise from missed biological variation. Evaluate that rule in independent replicates with whole times held out and the original gate as a control.')
end('See follow/nested.tsv for scores and follow/nested.json for the graph, partitions and gate decisions. Percentages are R².')
c.save()
