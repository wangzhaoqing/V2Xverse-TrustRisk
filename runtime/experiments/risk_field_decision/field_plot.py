"""Export paired scientific plots without treating unsuccessful routes as zero time."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from field_campaign import case_splits


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    p.add_argument('--out',type=Path,required=True,help='Output stem for PNG and PDF')
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    development, validation = case_splits(a.report.parent)
    if not report['checks']['full_matrix']:
        raise ValueError('Complete the declared matrix before exporting the comparison')
    pairs={(r['case'],r['condition']):r for r in report['pairs']}
    keys=[(case,condition) for case in development+validation for condition in ('C0','C1')]
    rows=[pairs[key] for key in keys if key in pairs]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(9.5,max(9.,.28*len(rows)+1.2)),sharey=True,gridspec_kw={'width_ratios':[1.05,1.]})
    labels=[r['case']+' / '+r['condition']+('  [D]' if r['case'] in development else '  [V]') for r in rows]
    for axis in axes:
        axis.axvline(0.,color='#687580',lw=.7)
        axis.set_axisbelow(True)
        axis.grid(axis='x',color='#e5e8eb',lw=.5)
        axis.set_ylim(len(rows)-.35,-.65)
    for index,row in enumerate(rows):
        if 'delta_time' not in row:
            text=('task endpoint' if row['baseline_task'] and row['new_task'] else
                  'new task completed' if row['new_task'] else 'incomplete pair')
            for axis in axes:
                axis.text(.025,index,text,transform=axis.get_yaxis_transform(),
                          va='center',color='#6c737a',fontsize=7)
            continue
        values=[100*(row['baseline_time']-row['new_time'])/row['baseline_time'],
                row['baseline_stop']-row['new_stop']]
        for axis,value in zip(axes,values):
            axis.barh(index,value,height=.62,color='#3477a8' if value>=0 else '#c8773a',zorder=3)
            axis.annotate('{:+.1f}'.format(value),(value,index),
                          xytext=(3 if value>=0 else -3,0),textcoords='offset points',
                          va='center',ha='left' if value>=0 else 'right',fontsize=7)
    axes[0].set_yticks(np.arange(len(rows)))
    axes[0].set_yticklabels(labels,fontsize=7)
    for axis in axes:
        low,high=axis.get_xlim();span=max(high-low,1.)
        axis.set_xlim(min(low,0.)-.08*span,max(high,0.)+.18*span)
        axis.tick_params(length=2,color='#8d959c')
    axes[0].set_xlabel('Route time improvement (%)')
    axes[1].set_xlabel('Stationary time reduction (s)')
    axes[0].set_title('(a) Paired completed routes',loc='left',fontsize=10)
    axes[1].set_title('(b) Stops after fixed staging',loc='left',fontsize=10)
    revision=report['revision']
    old,new=report['groups']['baseline'],report['groups'][revision]
    fig.suptitle('Original CARLA / Town05 / '+revision,fontsize=12,x=.02,ha='left',y=.99)
    caption=('Task completion: {}/{} baseline, {}/{} new. C0: 0 ms; C1: 400 ms RSU delay.\n'
             'D: development; V: validation. Incomplete pairs and hold tasks have no route-time bar. '
             'Positive values indicate improvement.').format(old['task_complete'],old['attempted'],
                                                             new['task_complete'],new['attempted'])
    fig.text(.02,.014,caption,fontsize=8,va='bottom',color='#4b5964')
    fig.tight_layout(rect=(.0,.065,1.,.97))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(str(a.out)+'.png',dpi=240)
    fig.savefig(str(a.out)+'.pdf')
    plt.close(fig)


if __name__=='__main__':
    main()
