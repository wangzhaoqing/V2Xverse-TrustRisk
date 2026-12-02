"""Exact single-head evaluation of the frozen CenterPoint detector.

The original single-source API computes fusion outputs and then discards them.
Use its identical pre-fusion modules and heads, without changing model weights.
Audit sampled *actual sensor batches* against the complete original forward.
"""
from collections import OrderedDict
import json
from pathlib import Path
import time

import torch


def heads(model, data):
    if type(model).__name__ != 'centerpointcodriving' or model.training:
        raise ValueError('Fast source path requires frozen CenterPoint in eval mode')
    if data['record_len'].tolist() != [1]:
        raise ValueError('Only one independent sensor packet is permitted')
    lidar = data['processed_lidar']
    batch = {k: lidar[k] for k in ('voxel_features','voxel_coords','voxel_num_points')}
    batch['record_len'] = data['record_len']
    batch = model.backbone(model.scatter(model.pillar_vfe(batch)))
    feature = batch['spatial_features_2d']
    if model.shrink_flag:
        feature = model.shrink_conv(feature)
    if model.compression:
        feature = model.naive_compressor(feature)
    if model.dcn:
        feature = model.dcn_net(feature)
    cls, bbox = model.cls_head(feature), model.reg_head(feature)
    values = bbox.permute(0,2,3,1).contiguous()
    classes = values.shape[3]//8
    values = values.view(*values.shape[:3],classes,8)
    boxes = []
    for index in range(classes):
        _, decoded = model.generate_predicted_boxes(cls[:,index,:,:],
                                                     values[:,:,:,index,:].permute(0,3,1,2))
        boxes.append(decoded)
    return dict(cls_preds=cls,bbox_preds=bbox,reg_preds_multiclass=torch.stack(boxes,dim=1))


class SingleSource:
    def __init__(self):
        self.count = {}

    def infer(self, source, raw, dataset, model, device):
        from opencood.tools import train_utils
        data = dataset.__getitem__(idx=None,extra_source={'car_data':[raw],'rsu_data':[]})
        batch = dataset.collate_batch_test([data],online_eval_only=True)
        batch = train_utils.to_device(batch,device)
        self.count[source] = self.count.get(source,0)+1
        with torch.no_grad():
            started = time.perf_counter()
            output = heads(model,batch['ego'])
            torch.cuda.synchronize(device)
            fast_ms = (time.perf_counter()-started)*1000.
            if self.count[source] in (1,32,128,256):
                started = time.perf_counter()
                reference = model(batch['ego'])
                torch.cuda.synchronize(device)
                full_ms = (time.perf_counter()-started)*1000.
                mapping = {'cls_preds':'cls_preds_single_ego',
                           'bbox_preds':'bbox_preds_single_ego',
                           'reg_preds_multiclass':'reg_preds_multiclass_single_ego'}
                equal = {k:torch.equal(value,reference[mapping[k]]) for k,value in output.items()}
                row = dict(source=source,index=self.count[source],equal=equal,
                           fast_forward_ms=fast_ms,full_forward_ms=full_ms)
                with Path(__file__).with_name('single_source_audit.jsonl').open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
                if not all(equal.values()):
                    raise ValueError('Single-head output differs from original full forward')
            boxes,scores,ground_truth = dataset.post_process_multiclass(
                batch,OrderedDict(ego=output),online_eval_only=True)
        return dict(pred_box_tensor=boxes,pred_score=scores,gt_box_tensor=ground_truth)
