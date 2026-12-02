"""A paired paper figure in metres: recorded CARLA scene and model occupancy potential."""
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

if __package__:
    from .field import OccupancyField
else:
    from field import OccupancyField


INK = '#20323b'
MUTED = '#53646a'
PATH = '#00756c'
EGO = '#286174'
TARGET = '#b36a36'
RSU = '#67548c'
HEAT = LinearSegmentedColormap.from_list('occupancy', [
    '#faf7ee', '#f4e3ba', '#efbe79', '#e58a53', '#c95248', '#913249', '#501b39'])
NORM = Normalize(0, 1)
X = np.linspace(-10, 10, 161)
Y = np.linspace(-4, 20, 193)
XX, YY = np.meshgrid(X, Y)
CJK = FontProperties()
for font in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
             '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'):
    if Path(font).exists():
        CJK = FontProperties(fname=font)
        break


def trajectory(ax, xy, **style):
    points = np.vstack(([0., 0.], xy))
    ax.plot(points[:,0], points[:,1], **style)


def annotation(ax, position, label, color):
    x,y = position
    if not (-10 <= x <= 10 and -4 <= y <= 20):
        return
    right = x < 5
    ax.annotate(label, position, xytext=(10 if right else -10, 5 if y < 18 else -9),
                textcoords='offset points', ha='left' if right else 'right', va='center',
                fontsize=8, fontproperties=CJK, color=color, clip_on=True, zorder=9,
                bbox=dict(boxstyle='square,pad=.13', facecolor='white', edgecolor='none', alpha=.87))


class ResearchFigure:
    def __init__(self, directory):
        site = directory/'site.json'
        metadata = json.loads(site.read_text()) if site.is_file() else {}
        self.identity = ' · '.join(filter(None,[metadata.get('map'),metadata.get('candidate_id')]))
        self.fig = Figure(figsize=(7.6,4.9),dpi=100,facecolor='white')
        self.canvas = FigureCanvasAgg(self.fig)
        self.scene = self.panel(.074)
        self.field = self.panel(.548)
        self.scene.set_ylabel('前向距离 (m)',fontproperties=CJK,color=INK,fontsize=8)
        self.scene.set_title('(a)  场景与规划轨迹',fontproperties=CJK,fontsize=11,pad=7,color=INK)
        self.scale = self.fig.add_axes([.940,.25,.012,.52])
        self.colorbar = self.fig.colorbar(ScalarMappable(norm=NORM,cmap=HEAT),cax=self.scale,
                                         ticks=[0,.25,.5,.75,1])
        self.colorbar.ax.tick_params(labelsize=7,length=2,pad=2,color=MUTED,labelcolor=MUTED)
        self.colorbar.outline.set_linewidth(.4)
        self.scale.set_title('占用势 φ',fontproperties=CJK,fontsize=8,color=INK,pad=5)
        self.caption = self.fig.text(.047,.041,'',fontproperties=CJK,fontsize=8,color=MUTED,va='center')
        self.legend = self.fig.legend(handles=[
            Line2D([],[],color=PATH,ls='--',lw=1.15,label='选中路径'),
            Line2D([],[],color=PATH,lw=2.0,label='下发轨迹')],
            loc='center right',bbox_to_anchor=(.965,.041),frameon=False,ncol=2,
            prop=FontProperties(fname=CJK.get_file(),size=8),columnspacing=1.4,borderpad=0)

    def panel(self,left):
        ax = self.fig.add_axes([left,.16,.373,.775],facecolor='white')
        ax.set(xlim=(-10,10),ylim=(-4,20),aspect='equal',xticks=[-10,-5,0,5,10],yticks=[0,5,10,15,20])
        ax.set_xlabel('横向位置 (m)',fontproperties=CJK,fontsize=8,color=INK,labelpad=2)
        ax.tick_params(labelsize=7.5,length=2.5,color=MUTED,labelcolor=MUTED,pad=2)
        for s in ax.spines.values():
            s.set_color('#aab5b4')
            s.set_linewidth(.6)
        return ax

    def scene_layers(self,row,context):
        ax = self.scene
        roads, actors, rsu = context
        ax.set_facecolor('#e4e8e0' if roads is not None else '#f7f8f6')
        if roads is not None:
            polygons,boundaries = roads
            ax.add_collection(PolyCollection(polygons,facecolors='#f7f8f6',edgecolors='#f7f8f6',
                                             lw=.4,zorder=0))
            ax.add_collection(LineCollection(boundaries,colors='#a2acaa',linewidths=.85,zorder=1))
        else:
            ax.text(.03,.97,'无同帧道路底图',va='top',transform=ax.transAxes,fontproperties=CJK,
                    fontsize=7,color=MUTED)
        for role,(kind,box) in actors.items():
            color = EGO if role=='ego' else TARGET
            label = {'ego':'主车','target':'行人' if kind.startswith('walker') else '目标车',
                     'blocker':'阻挡物','occluder':'遮挡物'}[role]
            ax.add_patch(Polygon(box,closed=True,fc=color,ec='white',lw=.8,zorder=3))
            # The two front corners define a transverse heading mark.
            front = .85*box[[1,2]] + .15*box[[0,3]]
            ax.plot(front[:,0],front[:,1],color='white',alpha=.85,lw=.9,zorder=4)
            annotation(ax,box.mean(axis=0),label,color)
        if 'ego' not in actors:
            ax.plot(0,0,marker='^',color=EGO,ms=6,zorder=3)
            annotation(ax,(0,0),'主车',EGO)
        if 'target' not in actors:
            for track in row['tracks']:
                if track['source']=='fused':
                    pos = track['xy'][0]
                    ax.plot(*pos,marker='o',mfc='none',mec=TARGET,ms=5)
                    annotation(ax,pos,'融合目标',TARGET)
        if rsu is not None:
            ax.plot(*rsu,marker='D',ms=5,mec='white',mew=.7,color=RSU,zorder=5)
            annotation(ax,rsu,'RSU',RSU)

    def draw(self,row,context,seconds):
        for ax in (self.scene,self.field):
            for artist in list(ax.collections)+list(ax.lines)+list(ax.patches)+list(ax.images)+list(ax.texts):
                artist.remove()
        self.scene_layers(row,context)
        active = row['field_built']
        t = min(max(seconds,0.),row.get('horizon',2.))
        self.field.set_title('(b)  占用风险场' + ('   (+{:.1f} s)'.format(t) if active else ''),
                             fontproperties=CJK,fontsize=11,pad=7,color=INK)
        self.scale.set_visible(active)
        if active:
            values = OccupancyField(row['tracks'],row['dt']).query(XX,YY,t)
            dx, dy = (X[1]-X[0])/2, (Y[1]-Y[0])/2
            self.field.imshow(values,extent=(X[0]-dx,X[-1]+dx,Y[0]-dy,Y[-1]+dy),
                              origin='lower',interpolation='bilinear',norm=NORM,cmap=HEAT,zorder=0)
            levels = [n for n in (.25,.5,.75) if values.min()<n<values.max()]
            if levels:
                self.field.contour(X,Y,values,levels=levels,colors='#7f4b45',linewidths=.55,alpha=.72)
            self.field.plot(0,0,marker='^',color=EGO,ms=5,zorder=6)
        else:
            self.field.text(.5,.5,'本帧未建场',transform=self.field.transAxes,ha='center',va='center',
                            fontproperties=CJK,fontsize=10,color=MUTED)
        accepted = next((c for c in row['candidates'] if c['gate']=='accepted'),{})
        geometry = accepted.get('geometry')
        for ax in ([self.scene,self.field] if active else [self.scene]):
            if geometry is not None:
                trajectory(ax,geometry,color=PATH,ls='--',lw=1.25,zorder=5)
            trajectory(ax,row['xy'],color='white',lw=2.8,zorder=6)
            trajectory(ax,row['xy'],color=PATH,lw=1.75,zorder=7)
        self.caption.set_text('    |    '.join(filter(None,[self.identity,'L{}'.format(row['level']),
                                          't = {:.2f} s'.format(row['now'])])))
        self.canvas.draw()
