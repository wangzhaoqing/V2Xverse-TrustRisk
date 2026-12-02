"""A figure-only live window for CARLA and TrustRisk, with optional file export."""
import argparse
import math
from pathlib import Path
import tkinter as tk

from PIL import Image, ImageTk
from research_figure import ResearchFigure
from scene_layers import SceneContext
from viewer import Frames


class PaperView:
    def __init__(self,directory,seconds):
        self.frames = Frames(directory)
        self.context = SceneContext(directory)
        self.chart = ResearchFigure(directory)
        self.seconds = seconds
        self.last = None

    def update(self,selection):
        row = self.frames.get(selection,self.seconds,with_heat=False)
        if row is None:
            return False
        context = self.context.read(row['step'])
        # Auxiliary streams can finish writing a frame just after the decision log.
        roads, actors, rsu = context
        key = (row['index'],self.seconds,roads is not None,tuple(actors),rsu is not None)
        if self.last == key:
            return False
        self.chart.draw(row,context,self.seconds)
        self.last = key
        return True


class Window:
    def __init__(self,root,directory,replay=False,seconds=0.):
        self.root = root
        self.view = PaperView(directory,seconds)
        self.image = None
        self.resize_job = None
        root.title('TrustRisk · CARLA 三维回放' if replay else 'TrustRisk · 实时风险场')
        width = min(760,root.winfo_screenwidth()-48)
        root.geometry('+{}+36'.format(max(0,min(980,root.winfo_screenwidth()-width-40))))
        self.canvas = tk.Canvas(root,width=width,height=round(width*4.9/7.6),bg='white',highlightthickness=0)
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',self.resize)
        self.clear()

    def resize(self,event):
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(35,self.show)

    def clear(self):
        self.image = None
        self.view.last = None
        self.canvas.delete('all')
        self.canvas.create_text(18,18,text='等待 CARLA 决策帧',anchor='nw',fill='#53646a')

    def show(self):
        self.resize_job = None
        if self.image is None:
            return
        width,height = self.canvas.winfo_width(),self.canvas.winfo_height()
        scale = min(width/self.image.width,height/self.image.height)
        size = tuple(max(1,round(x*scale)) for x in self.image.size)
        image = self.image if size==self.image.size else self.image.resize(size,Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(image,master=self.root)
        self.canvas.delete('all')
        self.canvas.create_image(width//2,height//2,image=self.photo)

    def draw(self,index='live'):
        if self.view.update(index):
            canvas = self.view.chart.canvas
            self.image = Image.frombytes('RGBA',canvas.get_width_height(),canvas.buffer_rgba().tobytes())
            self.show()

    def live(self):
        self.draw()
        self.root.after(125,self.live)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--follow-camera',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--forecast-time',type=float,default=0.,metavar='SECONDS')
    parser.add_argument('--export',type=Path,help='Save a PNG or PDF of the selected decision')
    parser.add_argument('--step',type=int,help='Decision step for file export (default: latest L2)')
    args = parser.parse_args()
    if not math.isfinite(args.forecast_time) or args.forecast_time<0:
        parser.error('Forecast time must be finite and non-negative')
    if args.export:
        if args.export.suffix.lower() not in ('.png','.pdf'):
            parser.error('Use a .png or .pdf output filename')
        view = PaperView(args.directory,args.forecast_time)
        selection = 'l2'
        if args.step is not None:
            import json
            with view.frames.path.open() as stream:
                selection = next((i for i,line in enumerate(stream) if line.endswith('\n')
                                  and json.loads(line)['step']==args.step),None)
            if selection is None:
                parser.error('The selected step is absent from this run')
        if not view.update(selection):
            parser.error('No matching complete decision frame')
        view.chart.fig.savefig(str(args.export),dpi=240)
    else:
        if args.step is not None:
            parser.error('Use --step with --export or carla_replay.py')
        root = tk.Tk()
        window = Window(root,args.directory,seconds=args.forecast_time)
        window.live()
        root.mainloop()
