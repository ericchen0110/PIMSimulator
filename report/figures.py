"""Rebuild the paper's vector figures with Python 3 and Matplotlib."""
from pathlib import Path
import os, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
os.chdir(Path(__file__).resolve().parent)
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a3aeb7','axes.linewidth':.55})
ink,blue,teal,orange,muted='#182e44','#345c99','#00786e','#b24c12','#dbe3ec'
def read(name):
    with open('data/'+name+'.csv') as f: return list(csv.DictReader(f))
def save(name):
    plt.savefig('figures/'+name+'.pdf',bbox_inches='tight',pad_inches=.025)
    plt.close()
def board(h):
    fig,ax=plt.subplots(figsize=(3.32,h))
    ax.set(xlim=(0,332),ylim=(0,h*100))
    ax.axis('off')
    return ax
def label(x,y,s,c=ink,bold=False,sz=7.7,ha='center'):
    ax.text(x,y,s,color=c,va='center',ha=ha,weight='bold' if bold else 'normal',fontsize=sz)
def box(x,y,w,h,s,bg,fg=ink):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=2',facecolor=bg,edgecolor='none'))
    label(x+w/2,y+h/2,s,fg,True)
def arrow(x,y,u,v):
    ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=.9,color=ink,shrinkA=0,shrinkB=0))
ax=board(1.55)
box(0,130,332,24,'Host   /   memory controller',ink,'white')
arrow(166,129,166,115)
box(0,90,332,24,'One rank   ·   shared control',blue,'white')
for x,i in [(0,0),(115,1),(237,7)]:
    arrow(x+47,89,x+47,76)
    box(x,52,94,23,'Block '+str(i),teal,'white')
    for j in range(2):
        xx=x+j*48
        arrow(xx+23,51,xx+23,39)
        box(xx,12,46,26,'B'+str(2*i+j),muted)
label(223,62,'...',ink,True,11)
save('rank')
ax=board(1.51)
for y,title,shift in [(79,'Rank-wide lockstep',True),(1,'Independent block control',False)]:
    label(0,y+61,title,ink,True,8,'left')
    for i in range(2):
        yy=y+24*(1-i)
        label(0,yy+10,'Block '+str(i),ink,False,7.4,'left')
        x=59
        for w,s,c in [(60 if i==0 else 136,'A',blue),(76 if shift and i==0 else 0,'wait','#f2d5bb'),(128 if i==0 else 52,'B',teal)]:
            if w: box(x,yy,w-1,20,s,c,ink if s=='wait' else 'white')
            x+=w
    ax.plot([331 if shift else x-1]*2,[y-3,y+47],ls=':',lw=.7,color=ink)
label(285,140,'Time',ink,False,7.4)
arrow(306,140,330,140)
save('control')
ax=board(1.67)
for x,title,groups in [(0,'Round-robin',[(0,2),(1,3)]),(177,'Grouped rows',[(0,1),(2,3)])]:
    label(x+76,158,title,ink,True,8)
    for k,g in enumerate(groups):
        y=88-57*k
        label(x+80,y+46,'Tile 0       Tile 1',ink,False,7.5)
        for i,row in enumerate(g):
            label(x+12,y+27-i*19,'r'+str(row))
            for t in range(2):
                on=(row//2==t)
                used=any(r//2==t for r in g)
                if used: box(x+31+t*59,y+19-i*19,55,17,'MAC' if on else 'pad',teal if on else muted,'white' if on else ink)
                else: label(x+58+t*59,y+27-i*19,'–')
    label(x+76,9,('4' if x==0 else '2')+' vector MACs',teal,True,8)
ax.plot([163,163],[0,167],color=muted,lw=1)
save('grouping')
base=read('baseline')
fig,ax=plt.subplots(figsize=(3.22,1.74))
for name,legend,col,marker in [('combined','Combined',teal,'o'),('indexed-gather','Indexed gather',blue,'s'),('independent-pim-control','Independent control',orange,'^')]:
    d=read(name)
    ax.plot(range(6),[int(r['cycles'])/int(t['cycles']) for r,t in zip(base[:6],d)],marker=marker,c=col,label=legend,ms=4,lw=1.45)
ax.set(xticks=range(6),xticklabels=[1,5,10,31,51,102],yticks=[.5,1,1.5,2,2.5,3,3.5],ylim=(.4,3.6),ylabel='Speedup (×)',xlabel='Nonzeros per row')
ax.grid(axis='y',color=muted,lw=.55)
ax.axhline(1,c=ink,ls='--',lw=.75)
ax.legend(loc='upper left',frameon=False,fontsize=7,handlelength=1.35,borderpad=.05)
save('density')
fig,ax=plt.subplots(figsize=(3.23,1.74))
for idx,(name,col) in enumerate([('baseline','#6596c6'),('combined','#00594f')]):
    d=read(name)
    ax.barh([j+.16-idx*.32 for j in range(4)],[100*int(r['useful_macs'])/int(r['lane_macs']) for r in d[10:14]],height=.28,color=col,label=name.capitalize())
ax.set(yticks=range(4),yticklabels=['Random','Banded','Block','Hot columns'],xlabel='Structural lane utilization (%)',xlim=(0,101),xticks=[0,25,50,75,100])
ax.invert_yaxis()
ax.set_axisbelow(True)
ax.grid(axis='x',color=muted,lw=.55)
ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(0,1),borderaxespad=0,frameon=False,fontsize=7.6)
save('lanes')
d={r['profile']:r for r in read('real') if r['name']=='luxembourg_osm'}
profiles=['indexed-gather','independent-pim-control','skip-inactive-lane','sparse-aware-mem-scheduling','bank-aware-mapping','combined']
fig,ax=plt.subplots(figsize=(3.05,1.96))
for idx,(key,title,col) in enumerate([('cycles','Runtime','#6596c6'),('estimated_total_energy_pj','Energy','#00594f')]):
    values=[100*float(d[name][key])/float(d['baseline'][key]) for name in profiles]
    ax.barh([j-.18+idx*.36 for j in range(len(profiles))],values,height=.30,color=col,label=title)
ax.axvline(100,color=ink,lw=.8,ls='--')
ax.set(yticks=range(6),yticklabels=['Gather','Control','Predication','Scheduling','Mapping','Combined'],xticks=[0,40,80,120,160],xlabel='Relative to baseline (%)',xlim=(0,165))
ax.set_axisbelow(True)
ax.grid(axis='x',color=muted,lw=.55)
ax.invert_yaxis()
ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(0,1),borderaxespad=0,frameon=False,fontsize=8)
save('luxembourg')
