"""Decision-anchored peak occupancy potential, composited in the cached map's pixels."""
import math

import numpy as np
import pygame

# A sequential palette with decreasing lightness. Low potential leaves road markings visible.
STOPS = np.array([[255,243,204],[251,202,129],[238,140,81],[198,75,70],[116,37,74]])
CUTOFF = .02


def colors(values):
    scale = np.linspace(0.,1.,len(STOPS))
    rgb = np.stack([np.interp(values,scale,c) for c in STOPS.T],axis=-1)
    alpha = np.where(values<CUTOFF,0,210*np.sqrt(values))
    return np.dstack((rgb,alpha)).astype(np.uint8)


def peak_grid(tracks, dt, horizon, right, forward):
    """Pointwise max at the predictor knots. Cull tails only below the display cutoff."""
    from l2_field.field import OccupancyField
    peak = np.zeros(right.shape)
    times = np.arange(round(horizon/dt)+1)*dt
    for track in tracks:
        field = OccupancyField([track],dt)
        centers = np.asarray(track['xy'])
        margin = math.hypot(*track['extent']) + math.sqrt(-2*math.log(CUTOFF))*max(track['sigma'])
        lo,hi = centers.min(axis=0)-margin, centers.max(axis=0)+margin
        mask = (right>=lo[0]) & (right<=hi[0]) & (forward>=lo[1]) & (forward<=hi[1])
        if not mask.any():
            continue
        x,y,values = right[mask],forward[mask],peak[mask]
        for t in times:
            np.maximum(values,field.query(x,y,t),out=values)
        peak[mask] = values
    return peak


class RiskLayer:
    def __init__(self):
        self.frame = None
        self.surface = None

    def paint(self, tile, crop, roads, packet):
        if packet is None:
            self.frame = self.surface = None
            return
        if self.frame != packet['frame']:
            self.build(roads,packet)
            self.frame = packet['frame']
        if self.surface is not None:
            tile.blit(self.surface,(self.left-crop.left,self.top-crop.top))

    def build(self, roads, packet):
        import cv2
        self.surface = None
        if not packet['tracks']:
            return
        # Fixed world raster, with samples at the centers of the enlarged texels.
        # Cover the viewport's circumscribed circle across the short decision hold.
        origin = np.asarray(packet['origin'])
        cx,cy = roads.pixel(*origin)
        step = max(1,round(.22*roads.scale))
        radius = math.ceil(52*roads.scale/step)
        offsets = np.arange(-radius,radius+1)*step
        self.left,self.top = cx+offsets[0],cy+offsets[0]
        shift = (step-1)/2
        wx,wy = np.meshgrid(roads.origin[0]+(cx+offsets+shift)/roads.scale-origin[0],
                            roads.origin[1]+(cy+offsets+shift)/roads.scale-origin[1])
        inverse = np.linalg.inv(packet['basis'])
        right = inverse[0,0]*wx+inverse[0,1]*wy
        forward = inverse[1,0]*wx+inverse[1,1]*wy
        peak = peak_grid(packet['tracks'],packet['dt'],packet['horizon'],right,forward)
        # Store only the visible footprint; one zero-valued texel protects interpolation edges.
        ys,xs = np.where(peak>=CUTOFF)
        if not len(xs):
            return
        x0,y0 = max(xs.min()-1,0),max(ys.min()-1,0)
        region = peak[y0:ys.max()+2,x0:xs.max()+2]
        self.left += int(x0*step)
        self.top += int(y0*step)
        values = cv2.resize(region,None,fx=step,fy=step,interpolation=cv2.INTER_LINEAR)
        rgba = colors(values)
        for level in (.25,.5,.75):
            contours = cv2.findContours((values>=level).astype(np.uint8),cv2.RETR_LIST,
                                        cv2.CHAIN_APPROX_SIMPLE)[-2]
            cv2.drawContours(rgba,contours,-1,(132,73,60,175),1)
        self.surface = pygame.image.fromstring(rgba.tobytes(),(rgba.shape[1],rgba.shape[0]),'RGBA')

    @staticmethod
    def legend(display,font,horizon):
        rect = pygame.Rect(0,0,172,39)
        rect.bottomright = display.get_width()-10,display.get_height()-9
        pygame.draw.rect(display,(249,250,248),rect)
        title = font.render('Peak occupancy   0-{:g} s'.format(horizon),True,(39,52,62))
        display.blit(title,(rect.x+7,rect.y+2))
        ramp = colors(np.linspace(0.,1.,123)[None,:])
        strip = pygame.image.fromstring(ramp.tobytes(),(123,1),'RGBA')
        display.blit(pygame.transform.scale(strip,(123,6)),(rect.x+24,rect.y+26))
        for value,x in [('0',7),('1',153)]:
            display.blit(font.render(value,True,(39,52,62)),(rect.x+x,rect.y+19))
