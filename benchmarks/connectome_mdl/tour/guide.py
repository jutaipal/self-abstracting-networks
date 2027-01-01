"""Typeset the circuit guide with vector graphics from audited data. Run in tour/."""
import csv,json,sys,math
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

for n,s in [('R','Regular'),('B','Bold')]:
    fonts.registerFont(TTFont(n,'/usr/share/fonts/truetype/liberation/LiberationSans-'+s+'.ttf'))
W,H=620,842
L,R=44,576
D=R-L
c=Canvas(sys.argv[1],pagesize=(W,H),invariant=1)
c.setTitle('Where do counts repeat in the worm and larval fly connectomes?')
c.setAuthor('SAN research notes  /  Connectome translation')
ink,teal,blue,ochre,grey,pale='#222222','#006F6A','#3C5E91','#956215','#455253','#CBD4D4'
fs,hd=12,15
def text(x,y,s,n=fs,b=False,col=ink,align=0):
    s=str(s)
    f='B' if b else 'R'
    width=fonts.stringWidth(s,f,n)
    xx=x-width*align
    if xx<L-1 or xx+width>R+1: print('margin',pg,s,xx,xx+width)
    c.setFillColor(HexColor(col));c.setFont(f,n);c.drawString(xx,H-y,s)
def line(x,y,u,v,col=pale,w=.8):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,H-y,u,H-v)
def begin(i,section,title,lead):
    global pg,y
    pg=i
    c.bookmarkPage('p'+str(i))
    c.addOutlineEntry(title,'p'+str(i))
    text(L,38,'Connectome equations     /     '+section,fs,True,teal)
    text(R,38,'1 January 2027',fs,False,grey,1)
    line(L,51,R,51,teal,1.4)
    text(L,87,title,24,True)
    y=114
    para(lead,12.8,18,13)
def end():
    print(pg,'bottom',y)
    line(L,795,R,795)
    text(L,817,'Worm and larval fly   /   Structural model and circuit atlas',fs,False,grey)
    text(R,817,str(pg)+'   /   10',fs,True,teal,1)
    c.showPage()
def para(s,size=fs,space=16.6,pad=10,tint=ink):
    global y
    for t in simpleSplit(s,'R',size,D):
        text(L,y,t,size,False,tint);y+=space
    y+=pad
def head(s):
    global y
    y+=6;text(L,y,s,hd,True,teal);y+=23
def eq(*lines):
    global y
    line(L,y-12,L,y+19*(len(lines)-1)+4,blue,2.5)
    for s in lines:
        text(L+12,y,s,12.4,True,blue);y+=19
    y+=8
def table(titles,rows,coords,height=23,em=(),right=None):
    global y
    if right is None:right=set(range(1,len(coords)))
    for i,row in enumerate([titles]+rows):
        for k,(s,x) in enumerate(zip(row,coords,strict=True)):
            text(x,y,s,fs,i==0 or i in em,teal if i==0 else ink,int(k in right))
            if k and k in right:
                font='B' if i==0 or i in em else 'R'
                prev=coords[k-1] if k-1 in right else coords[k-1]+fonts.stringWidth(str(row[k-1]),font,fs)
                if x-fonts.stringWidth(str(s),font,fs)<prev+6:print('column',pg,i,k,row)
        line(L,y+6,R,y+6,grey if i==0 else pale,1 if i==0 else .55)
        y+=height
    y+=7
def node(x,j,name,id_,col=teal,w=138):
    c.setLineWidth(1.25);c.setStrokeColor(HexColor(col))
    c.rect(x-w/2,H-j-22,w,44,fill=0,stroke=1)
    text(x,j-3,name,fs,True,col,.5);text(x,j+13,id_,fs,False,ink,.5)
def arrow(x,j,u,v,n,dx=0,dy=0):
    a=math.atan2(v-j,u-x)
    line(x,j,u,v,ink,1)
    for z in [a+.44,a-.44]:line(u,v,u-6*math.cos(z),v-6*math.sin(z),ink,1)
    text((x+u)/2+dx,(j+v)/2+dy,n,fs,True,ochre,.5)
def data(s):return json.loads(Path('stats/'+s+'.json').read_text())
dyn=data('dynamics')
scores=list(csv.DictReader(open('stats/sensitivity.csv')))
assert len(scores)==1262 and data('distance')['unreachable']==23
for key in ('fly','worm','gap','all'):assert data(key+'_selected_hier')['wrong_entries']==0
begin(1,'Circuit guide','Where does the fly repeat a calculation?',
      'One olfactory neuron makes 79 contacts onto a projection neuron. Follow that projection into two circuits. One branch contains a precise two-to-one pattern. The other contains a set of inputs that two output neurons count equally.')
head('a    One projection neuron sends signals into two pathways')
top=y+20
node(118,top,'Olfactory input','3958234')
node(310,top,'94a/94b projection','4651929')
arrow(187,top,241,top,'79',0,-6)
node(118,top+92,'Lateral horn','3814853',blue)
node(502,top+92,'Kenyon cell','29',blue)
arrow(271,top+22,163,top+70,'6',-9,-6)
arrow(349,top+22,457,top+70,'7',9,-6)
node(118,top+177,'Pre-descending','7467027',blue)
node(310,top+177,'MB output','4230749',blue)
node(502,top+177,'MB output','7802210',blue)
arrow(118,top+114,118,top+155,'15',16,4)
arrow(458,top+114,354,top+155,'2',-8,-5)
arrow(502,top+114,502,top+155,'2',14,4)
node(118,top+262,'Descending','6125806')
node(406,top+262,'Convergence','4411542')
arrow(118,top+199,118,top+240,'14',16,4)
arrow(310,top+199,378,top+240,'12',-16,7)
arrow(502,top+199,434,top+240,'9',16,7)
y=top+312
para('Arrows give recorded axon-to-dendrite counts. Boxes give S1 neuron IDs [1]. MB means mushroom body. This is a selection of connections. The schematic shows neither spatial coordinates nor a measured sequence of responses.',tint=grey)
head('b    What the equations reproduce')
para('Give each neuron any numerical value. Multiply that value by its contact count onto each target and add the results. The graph and the nested equations agree for every target and every input vector in all four matrices. A repeated calculation can be written once or separately at each target.')
head('c    What the anatomy leaves open')
para('The sign, timing and effect of each contact remain unknown in this model. To ask whether placement matters, we simulated two possible propagation rules. The rules disagree about which computations matter most. The fly’s behaviour cannot be inferred from this test alone.')
end()

begin(2,'Fly   /   Olfactory input and lateral horn','Eight inputs arrive in the same ratio',
      'The right projection neuron 4651929 receives 144 contacts from 15 cells. Sensory neurons supply 92, including 79 from neuron 3958234. Local neurons supply the other 52. This mix gives the first operation, a weighted sum.')
head('a    A two-to-one pattern in the lateral horn')
para('The projection neuron sends six contacts to right LHN-8 and three to right LHN-16/CN-52. Seven other inputs have exactly the same ratio. These eight rows form term f21 in the selected fly program. The IDs identify where the arithmetic comes from.')
table(['Presynaptic cell','S1 ID','LHN-8','LHN-16/CN-52'],[
 ['Projection neuron 24a','8245869',4,2],
 ['Projection neuron 94a/94b','4651929',6,3],
 ['Descending to SEZ','9761454',2,1],
 ['Lateral horn neuron','11210000',4,2],
 ['Projection neuron 42b','8245692',6,3],
 ['Lateral horn neuron','8238322',6,3],
 ['Unassigned','5771934',2,1],
 ['Local neuron','17671219',8,4],
 ['Contacts in f21','',38,19],
 ['All inputs to each target','',197,188]], [L,342,432,R],22,em=(9,))
head('b    One subtotal, two different gains')
para('Multiply each source value by the count in the last column and sum the eight products to obtain f21. Let r be the contribution from every other input at that target. The complete equations are')
eq('y[3814853] = 2 × f21 + r[3814853]','y[16181377] = f21 + r[16181377]')
para('Set the projection input 4651929 to 1 and every other input to 0. The two targets receive 6 and 3. Set all eight inputs to 1 and they receive 38 and 19. With all inputs active at 1, the totals are 197 and 188. The ratio belongs to a subset of the inputs.')
head('c    A physiological prediction to test')
para('If counts act as gains, the eight sources should show the same ratio of effects on the targets after correcting for target gain. Different signs or time courses could break the pattern. SEZ denotes the subesophageal zone.')
end()

begin(3,'Fly   /   Mushroom body','Shared inputs can coexist with asymmetry',
      'Two mushroom body output neurons (MBONs) share 103 input cells. Exactly 24 supply equal contact counts to both targets. Term f7 collects those 24 inputs, including 23 Kenyon cells and one convergence neuron.')
head('a    A complete Kenyon cell equation')
para('The left Kenyon cell 16627838 receives input from just two neurons in this map. One is a 22c projection neuron, the other a local neuron labelled APL. The contact sum is')
eq('y[16627838] = 46 × x[7865652] + 2 × x[15571194]')
para('This Kenyon cell sends five contacts to each MBON. In the next table, A denotes right 4230749 (S1 pair label h1/h2) and B denotes left 7802210 (i1). A cell name in the table identifies a sender. A shared sum need not have a dedicated neuron.')
head('b    Where the two equations agree and diverge')
table(['Input or input set','A','B','Reading'],[
 ['Kenyon cell 29',2,2,'Part of f7'],
 ['Kenyon cell 16627838',5,5,'Part of f7'],
 ['Kenyon cell 4241192',8,8,'Part of f7'],
 ['All 24 equal inputs',69,69,'Exact subtotal f7'],
 ['Kenyon cell 5836163',11,10,'Near match'],
 ['DAN-i1 6611894',1,57,'Unequal inputs'],
 ['DAN-i1 7057894',4,48,'Unequal inputs'],
 ['All other inputs outside f7',401,586,'Includes unequal inputs'],
 ['All contacts',470,655,'124 and 127 senders']], [L,287,352,385],22,em=(4,9),right={1,2})
para('Rows include examples and subtotals. The 69 shared contacts account for 14.7% of A’s input and 10.5% of B’s. As a check, assigning 3 to Kenyon cell 29 and zero to every other sender gives 6 at both targets. The same test with DAN-i1 6611894 gives 3 and 171.')
head('c    What an approximation would erase')
para('Four Kenyon cells have pairs of counts (11, 10), (9, 8), (10, 11) and (8, 9). Replacing each pair by its mean preserves both column totals across the four cells. It erases which target gets the extra contact from a particular cell. An all-ones test would miss that error. A single-cell input reveals it immediately.')
end()
begin(4,'Fly   /   Convergence and descending neurons','Where the pathways meet',
      'Both mushroom body outputs on page 3 contact the same convergence neuron, CN-22. It also receives lateral horn inputs. Convergence of these pathways is consistent with published larval circuitry [3]. The factors below describe the count matrix.')
head('a    Inputs to right CN-22, cell 4411542')
para('Of 174 contacts from 46 cells, 58 come from mushroom body outputs, 35 from mushroom body feedback neurons and 19 from lateral horn neurons. The two MBONs on page 3 supply 21 of the 58 contacts.')
eq('y[4411542] = 12 × x[4230749] + 9 × x[7802210] + r[4411542]')
para('CN-22 makes 20 contacts onto pre-descending neuron 16852421. That cell sends 15 contacts to 13727202 and 12 to 13557064. Both descend to the ventral nerve cord (VNC). The lateral horn branch on page 1 also reaches a descending neuron by a shorter route. These are walks through the graph. Later steps require a rule for updating the state.')
head('b    A common input to left and right descending cells')
para('A separate pair of descending cells receives the same weighted subtotal from 12 pre-descending cells and one lateral horn neuron. The 13 sources in f2 deliver 40 contacts per target. Their shared input can be distinguished from the differences between the two sides.')
table(['Input to the pair','Left 15897280','Right 2669844'],[
 ['Pre-descending cell 16848587',9,9],
 ['Pre-descending cell 14753815',9,9],
 ['Lateral horn cell 10922020',4,4],
 ['Other ten inputs in f2',18,18],
 ['All inputs outside f2',104,106],
 ['All contacts',144,146]], [L,419,R],22,em=(6,))
eq('y[left] − y[right] = r[left] − r[right]')
para('The common contribution cancels if an observer subtracts the two unnormalised input sums. Adding the sums instead doubles it. This is a precise reason that the choice of downstream readout matters. Neither subtraction nor addition has been established as the biological readout.')
head('c    What would distinguish the two explanations?')
para('Compare the pair’s responses to shared and side-biased inputs. A response difference for a shared source could reflect unequal functional weights or simply different total input normalisation.')
end()

begin(5,'Worm   /   Sensory to motor circuits','Two ways to reach a motor neuron',
      'In the 279-cell C. elegans dataset [2], chemical synapses and gap junctions give separate equations. The same motor neuron, VA10, illustrates why their coefficients have different physiological interpretations.')
head('a    From head sensory neurons to interneurons')
para('ADLR and ASHR each supply five chemical contacts to AVDL and ten to AIAR. Write f46 = 5 × (ADLR + ASHR), using cell names for their input values. AVDL receives f46 among 70 contacts. AIAR receives twice f46 among 66. AVDL in turn makes 13 contacts onto AVAL and 19 onto AVAR.')
head('b    The AVA pair shares two sums with different gains')
eq('f22 = 7 AVBL + AVJR + 5 RICR + 6 PVDL + 2 PVPL + 7 PHBR + 7 PVCR',
   'f42 = ADLL + AQR + ADEL + SDQL + 3 PVDR',
   'y[AVAL] = f22 + 2 f42 + r[AVAL]','y[AVAR] = f22 + 3 f42 + r[AVAR]')
para('With all inputs equal to 1, f22 contributes 35 to each target. The second term contributes 14 and 21. The two full sums are 237 and 240. Subtracting them cancels f22 while retaining the gain difference in f42 and the differences between all other inputs.')
head('c    Every recorded input to VA10')
table(['Map','Complete sum'],[
 ['Chemical','5 AVAL + 4 AVAR + AVBL'],
 ['Gap junction partners','AVAL + AVAR']], [L,252],23,right=set())
para('For an assumed identical ohmic conductance g per junction, current into VA10 would be g × (V[AVAL] + V[AVAR] − 2 V[VA10]). The negative self term comes from voltage differences. The symmetric partner matrix alone supplies neither the conductance nor the voltage.')
head('d    Two complete motor equations')
eq('f0 = AVAR + AVBL + AVBR + AVDL + DB03',
   'y[AS04] = f0 + AVAL + DA03',
   'y[AS05] = f0 + 3 AVAL + AVDR + AS04 + HSNR')
para('AS04 on the right means its current input value. The sums are evaluated simultaneously. These worm factors use twice the graph price to expose common terms. At the shortest tested setting, grouping within individual cells was sufficient. Sharing between cells saved no additional bits.',tint=grey)
end()

begin(6,'Fly   /   Whole-map survey','Where are shared terms concentrated?',
      'The selected axon-to-dendrite model puts 32,686 of 234,958 contacts into 1,262 shared sums. The largest fraction among the annotated recipient classes occurs at mushroom body outputs. Most contacts there still lie outside shared sums.')
head('a    Fraction of incoming contacts in shared terms')
rows=list(csv.DictReader(open('stats/classes.csv')))
fly={r['cell_class']:r for r in rows if r['map']=='fly' and r['model']=='selected'}
x0=245;sc=5.45
for k,name in [('MBON','Mushroom body output'),('RGN','Ring gland'),('LHN','Lateral horn'),('KC','Kenyon cell'),('LN','Local neuron'),('DN-VNC','Descending to VNC'),('MB-FBN','Mushroom body feedback'),('MBIN','Mushroom body input'),('DN-SEZ','Descending to SEZ'),('CN','Convergence'),('PN','Projection neuron')]:
    a=fly[k]
    pct=100*int(a['shared_contacts'])/int(a['contacts'])
    text(L,y,name)
    c.setFillColor(HexColor(teal if k=='MBON' else blue))
    c.rect(x0,H-y-1,pct*sc,10,fill=1,stroke=0)
    text(x0+pct*sc+7,y,f'{pct:.1f}%')
    text(R,y,a['represented_cells']+' / '+a['nodes'],align=1)
    y+=19
line(x0,y-9,x0+40*sc,y-9,ink,1)
line(x0,y-19*11-12,x0,y-9,ink,1)
for v in (0,20,40):
    x=x0+sc*v
    line(x,y-9,x,y-5,ink,1);text(x,y+9,str(v)+'%',align=.5)
y+=34
para('Right column gives cells with at least one shared term divided by cells in that class. Selected classes are shown. The table in the model bundle includes all classes, including 346 IDs without a matching annotation. The 430 sensory IDs receive no inputs in this particular matrix.',tint=grey)
head('b    What survives a fixed-wiring control?')
para('Keep every connected pair. Shuffle counts within each sender and recipient class, or within each recipient and sender class. Refit the terms at the same proposal price for each of 99 draws per scheme. Each scheme preserves one set of cell totals and the class-pair count distributions.')
table(['MBON statistic','Recorded','Sender fixed','Receiver fixed'],[
 ['Contacts in shared terms','7,775','5,503 mean','5,335 mean'],
 ['Share of all shared contacts','23.79%','22.26% mean','21.43% mean'],
 ['Draws at least as high on share','—','7 of 99','3 of 99']], [L,343,455,R],22)
para('No draw matched the raw MBON count. Shuffling also reduced sharing elsewhere. After adjusting for the total shared count, the apparent concentration is less distinctive. This is a post hoc comparison. Neither scheme fixes both margins, spatial constraints or bilateral structure. Replication across animals is needed.')
end()
begin(7,'Methods   /   The complete model','What exactly has been solved?',
      'Each graph entry W[i,j] counts contacts from sender i to receiver j. The input x can vary freely over every cell, including interneurons and outputs. Each output y[j] is the contact-weighted sum at that cell. This defines a linear operator.')
head('a    Four matrices, four complete sets of outputs')
table(['Matrix','Cells','Nonzeros','Count sum','Mismatches'],[
 ['Worm chemical',279,'2,194','6,394','0 / 77,841'],
 ['Worm gap junction',279,'1,031','1,777','0 / 77,841'],
 ['Fly axon to dendrite','2,952','63,545','234,958','0 / 8,714,304'],
 ['Fly all compartments','2,952','110,677','352,611','0 / 8,714,304']], [L,268,362,458,R],24)
para('Each row covers the entire supplied matrix. The two fly matrices overlap and have different ID orders. The gap matrix counts both directions of 514 pairs plus three diagonal entries. We kept all diagonal entries, including 27 and 537 in the fly matrices. The larval S1 files contain 2,952 IDs here. Coverage is limited to those IDs and the worm’s 279 cells.')
head('b    The graph and equation descriptions')
eq('W = R + Σ u[k] v[k]ᵀ','f[k] = u[k]ᵀ x              y = Wᵀ x = Rᵀ x + Σ v[k] f[k]')
para('Both sums run over terms k. Each u[k] lists the senders and coefficients of one subtotal. Each v[k] gives its gains at the receiving cells. Their outer product accounts for a rectangular set of connections. In these models the sets do not overlap. R holds every remaining connection. A variable with a superscript T is transposed.')
para('The scalar graph-to-math writer uses F(x,z) = xᵀ W z, where z selects outputs. Its derivative with respect to z is the full vector y. Selecting cell j with a unit vector gives y[j]. Multiplication by z is bookkeeping. It supplies no evidence of a biological multiplier.')
head('c    Why the agreement extends to any input')
para('We decoded the programs, checked that every local polynomial is linear and substituted its integer coefficients back into each output. Comparing every entry includes all zeros. A discrepancy at even one edge would be exposed by setting its sender to 1 and all others to 0. The portable interpreter also passed every such input and eight random signed vectors per model.')
para('If both versions start from the same state and use the same update rule based on x and y, induction gives identical trajectories. A rule that separately needs edge-specific delays, signs or voltages needs those quantities as additional inputs. The map alone cannot determine them.')
end()

begin(8,'Methods   /   Hierarchical equations','What did H-ASA actually find?',
      'The writer can define a function that calls another function, then use both in a neuron’s equation. One example occurs at left pre-descending cell 9594273, labelled PL-20.')
head('a    A nested definition in the saved program')
eq('D(a) = 2 × a','P(a, b) = D(a) + D(b)',
   'y[9594273] = P(x[4324479], x[17360404]) + P(x[13028455], x[10473853])',
   '                       + D(x[4234559]) + f48 + f928 + q')
para('The four P arguments are pre-descending neurons. Each contributes two contacts. D on its own adds another two. Two shared terms, f48 and f928, contribute 11 each at unit input. The remaining 11 direct inputs in q contribute 43. The complete count is 75 from 28 cells. P and D are names for the decoded calls in body 1088. They need no extra cell or biological delay.')
head('b    What the search selected')
table(['Matrix','Pieces','No call','One level','Two levels'],[
 ['Worm chemical',283,219,64,0],['Worm gap junction',256,251,5,0],
 ['Fly axon to dendrite','4,848','2,658','2,168',22],
 ['Fly all compartments','9,596','6,058','3,501',37]], [L,277,366,469,R],22)
para('The native H-ASA routine accepts up to 256 lowered arithmetic nodes per search. We supplied equations in pieces of at most 24 inputs, then linked every piece to its named sources. H-ASA searched local subexpressions with up to three definitions, eight body operations and beam width one. Depth counts calls inside a piece. It excludes the outer wiring we supplied.')
head('c    How the graph price enters')
para('We supplied addition, positive gains and a search for repeated ratios. urH-ASA synthesised small arithmetic expressions. The minimum description length (MDL) search priced graph bits G against formula bits M in both orientations using wG + M. We varied w, then compared complete candidate programs at equal prices. The fly selected a proposal from w = 1.125.')
para('Within-cell grouping reduced the fly program from 2,742,862 to 2,583,823 bits. Sharing reduced it further to 2,563,341 bits, another 0.79%. For worm chemical inputs, grouping alone won at 79,102 bits. These are executable costs in the earlier codec. The hierarchy test measures representability separately. It establishes no optimum or anatomical hierarchy.')
end()

begin(9,'Functional question   /   Placement','Does the location of a term matter?',
      'Inlining a term at both targets, or computing it once and copying the result, gives identical outputs. Changing its target gains can change the graph. We asked which such changes reach descending neurons under two explicit linear rules.')
head('a    Impulse experiment on the whole larval map')
para('Activate one of 430 sensory cells at a time with a unit impulse. Start all other cells at zero. Read 182 VNC and 164 SEZ descending cells at each of eight synchronous steps. We divide by each target’s original incoming total in one rule, or each source’s original outgoing total in the other. A zero denominator becomes one. These scales stay fixed after an edit.')
eq('Target rule     A = diag(1 / incoming) Wᵀ       x(t + 1) = A x(t)',
   'Source rule    A = Wᵀ diag(1 / outgoing)       Y(t) = C Aᵗ B')
para('B inserts the sensory impulses and C selects the descending cells. Error is the norm of the change in Y divided by the original norm, pooling squared entries over all cells, impulses and steps. A step has no assigned duration. The rules have no inhibition, threshold, plasticity or behavioural labels.')
head('b    Delete each term separately, keeping the rest fixed')
def tr(t,desc):
    r=scores[t]
    return [desc,r['contacts'],f"{100*float(r['receiver_remove']):.3f}%",f"{100*float(r['sender_remove']):.3f}%"]
table(['Term and target area','Contacts','Target rule','Source rule'],[
    tr(7,'f7   Mushroom body outputs'),tr(21,'f21   Lateral horn'),tr(2,'f2   Descending to VNC'),
    tr(1178,'f1178   Includes DN-SEZ 2557644'),tr(807,'f807   Includes DN-SEZ 10865025')], [L,351,461,R],22)
para('The largest change shifts from f1178 to f807. Each includes a direct sensory-to-descending edge. In f1178 a single gustatory contact reaches a cell with just 12 recorded inputs. That edge alone carries 1/12 of a unit under the target rule. A large effect can reflect short paths and small denominators.')
head('c    The whole-map result')
para('Deletion affected 1,239 of 1,262 terms in both rules. With positive weights a deletion changes a sum exactly when a walk through a removed edge reaches an observed cell from a sensory input. All visible terms do so by step six. Of the other 23, one has no reachable source and 22 have no route from their targets to these outputs.')
para('Exchanging the two gains changes nothing for 839 equal-gain terms. Of the remaining 423, 416 changed the readout under both rules. The median deletion error across all terms was 0.0138% or 0.0074%. These are sensitivities to this choice of inputs, outputs and dynamics.')
end()

begin(10,'Interpretation   /   Tests and sources','When is an approximation good enough?',
      'Exact recovery requires keeping every deviation. How much does rounding change a particular readout? We tested the connections left outside exact shared sums.')
head('a    Keep or discard the correction')
para('Project each positive count pair w onto the observed gain ratio v, giving v × (vᵀw)/(vᵀv). Accept nonzero relative Euclidean changes up to 10% with at least two senders per term. Use each link once in stored order. The correction restores the difference.')
table(['Drop corrections on 652 links','Target rule','Source rule'],[
 ['Pooled response error','0.178%','0.085%'],
 ['95th percentile across visible stimuli','0.412%','0.448%'],
 ['Worst visible stimulus','5.82%','5.00%'],
 ['Restore corrections, pooled error','< 1e−12%','< 1e−12%']], [L,452,R],22)
para('These 108 terms change the matrix by 1.36% in Frobenius norm. Of 430 stimuli, 358 have visible baselines and 352 change by more than 1e−13 in norm. The small pooled error hides larger single-stimulus effects. The cutoff was exploratory.')
head('b    Does exact matching have special value?')
para('At f7, we shuffled weights among inputs of the same class, retaining the connected pairs. Shuffling both columns together kept the equality. Shuffling separately could break it. Across 39 draws per condition the median target-rule errors were 0.0123% and 0.0119%. This test gives no clear advantage to retaining equality. It lacks behavioural measurements.')
para('Fit signs, gains and timing to recordings. Compare tied, untied and approximate gains on held-out animals and stimuli, with class- and distance-matched controls. Measured worm responses already reveal effects missed by anatomy alone [4].')
head('c    Sources and reproducible materials')
def link(label,url):
    global y
    text(L,y,label,fs,False,blue)
    c.linkURL(url,(L,H-y-3,L+fonts.stringWidth(label,'R',fs),H-y+12),relative=0,thickness=0);y+=19
link('[1]  Winding et al.   Science (2023)   •   Larval fly, data S1   •   doi.org/10.1126/science.add9330','https://doi.org/10.1126/science.add9330')
link('[2]  Varshney et al.   PLOS Comput Biol (2011)   •   doi.org/10.1371/journal.pcbi.1001066','https://doi.org/10.1371/journal.pcbi.1001066')
link('[3]  Eschbach et al.   eLife (2021)   •   Pathway convergence   •   doi.org/10.7554/eLife.62567','https://doi.org/10.7554/eLife.62567')
link('[4]  Randi et al.   Nature (2023)   •   Propagation   •   doi.org/10.1038/s41586-023-06683-4','https://doi.org/10.1038/s41586-023-06683-4')
link('SAN project   /   urHASA-connectome-mdl   /   benchmarks/connectome_mdl/tour','https://github.com/jutaipal/self-abstracting-networks/tree/urHASA-connectome-mdl/benchmarks/connectome_mdl/tour')
y+=5
para('Use Connectome-atlas.html to inspect any cell and Connectome-models.zip to run the equations.',tint=grey)
end()
c.save()
