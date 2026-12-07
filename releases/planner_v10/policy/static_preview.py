"""Soft route-return value beyond the near-term execution horizon.

Compare smooth return continuations over existing public-route geometry and
observed slow occupancy. Future curvature and remaining route support enter
ranking, without an additional safety gate or a claim of distant actor prediction.
"""
from types import SimpleNamespace
import numpy as np
import torch


class StaticPreview:
    def __init__(self, problem, field):
        from .mppi_native import TensorField
        self.problem = problem
        selected = []
        for track in field.tracks:
            xy = np.asarray(track['xy'], dtype=float)
            speed = np.linalg.norm(xy[-1]-xy[0])/max(field.dt*(len(xy)-1), .01)
            if speed > .75 or float(track.get('age', 0.)) > .5:
                continue
            t = dict(track)
            t['xy'] = np.tile(xy[0], (len(xy), 1)).tolist()
            selected.append(t)
        self.field = TensorField(SimpleNamespace(tracks=selected, dt=field.dt),
                                 problem.session._effective_extent, problem.device)
        self.ahead = problem.tensor(np.arange(0., 33., 2.))

    def cost(self, endpoints):
        p = self.problem
        delta = endpoints[..., None, :2]-p.reference[:-1]
        fraction = torch.clamp((delta*p.delta).sum(-1)/p.length.square(), 0., 1.)
        error = delta-fraction[..., None]*p.delta
        index = error.square().sum(-1).argmin(-1)
        chosen = torch.gather(fraction, -1, index[..., None]).squeeze(-1)
        station = p.arc[index]+chosen*p.length[index]
        tangent = p.delta[index]/p.length[index][..., None]
        projection = p.reference[index]+chosen[..., None]*p.delta[index]
        normal = torch.stack((tangent[..., 1], -tangent[..., 0]), -1)
        lateral = ((endpoints[..., :2]-projection)*normal).sum(-1)
        route_heading = torch.atan2(tangent[..., 0], tangent[..., 1])
        heading_error = torch.atan2(torch.sin(endpoints[..., 2]-route_heading),
                                    torch.cos(endpoints[..., 2]-route_heading))
        slope = torch.tan(torch.clamp(heading_error, -.7, .7))
        stations = station[..., None]+self.ahead
        valid = stations <= p.arc[-1]
        stations = torch.clamp(stations, max=p.arc[-1])
        section = torch.clamp(torch.bucketize(stations.contiguous(), p.arc)-1,
                              0, len(p.length)-1)
        tangent = p.delta[section]/p.length[section][..., None]
        center = p.reference[section]+(stations-p.arc[section])[..., None]*tangent
        normal = torch.stack((tangent[..., 1], -tangent[..., 0]), -1)
        alternatives = []
        remaining = torch.clamp(p.arc[-1]-station, min=0.)
        # Rejoin distance and delay are shared across every road/interaction.
        # The tail is a spatial value approximation, not a future safety proof.
        for hold in (0., 6.):
            for length in (8., 16., 24.):
                u = torch.clamp((self.ahead-hold)/length, 0., 1.)
                d = lateral+slope*hold
                a = slope*length
                offset = (d[..., None]+a[..., None]*u+
                    (-10*d-6*a)[..., None]*u**3+
                    (15*d+8*a)[..., None]*u**4+(-6*d-3*a)[..., None]*u**5)
                offset = torch.where(self.ahead < hold,
                    lateral[..., None]+slope[..., None]*self.ahead, offset)
                xy = center+offset[..., None]*normal
                delta_xy = xy[..., 1:, :]-xy[..., :-1, :]
                travel = torch.norm(delta_xy, dim=-1).clamp(min=.1)
                yaw = torch.atan2(delta_xy[..., 0], delta_xy[..., 1])
                headings = torch.cat((endpoints[..., 2:3], yaw), -1)
                turn = torch.atan2(torch.sin(headings[..., 1:]-headings[..., :-1]),
                                   torch.cos(headings[..., 1:]-headings[..., :-1]))
                curvature = torch.abs(turn)/travel
                # Large future steering demands are penalized, never vetoed.
                excess = torch.clamp(curvature*max(1.,p.cap)**2/4.-1., min=0.)
                bending = torch.where(valid[..., 1:], excess.square(), torch.zeros_like(excess))
                poses = torch.cat((xy, headings[..., None]), -1)
                risk = self.field.query(poses, torch.zeros_like(stations))
                weighted = torch.where(valid, risk*torch.exp(-self.ahead/32.), torch.zeros_like(risk))
                outside = torch.clamp(p.lateral_bounds[0]-offset,min=0.)+torch.clamp(offset-p.lateral_bounds[1],min=0.)
                route_cost = torch.where(valid, .1*(offset/3.5).square()+outside.square(),torch.zeros_like(offset))
                end_u = torch.clamp((remaining-hold)/length,0.,1.)
                residual = d+a*end_u+(-10*d-6*a)*end_u**3+(15*d+8*a)*end_u**4+(-6*d-3*a)*end_u**5
                residual = torch.where(remaining<hold,lateral+slope*remaining,residual)
                alternatives.append(3.*weighted.max(-1)[0]+.2*bending.mean(-1)+
                    route_cost.sum(-1)/valid.sum(-1).clamp(min=1)+2.*(residual/3.5).square())
        return torch.stack(alternatives,-1).min(-1)[0]

    def receipt(self):
        return dict(observed_slow_tracks=self.field.tracks, preview_distance_m=32.,
                    return_lengths_m=[8.,16.,24.], return_delays_m=[0.,6.],
                    weight=3., scope='public-route rejoin spatial value, observed slow occupancy and curvature; no extra rejection or future dynamic guarantee')
