# AUTORIGHTS
# ---------------------------------------------------------
# Copyright (c) 2017, Saurabh Gupta
#
# This file is part of the VCOCO dataset hooks and is available
# under the terms of the Simplified BSD License provided in
# LICENSE. Please retain this notice and LICENSE if you use
# this file (or any portion of it) in your project.
#
# Patched for Python 3 / NumPy 1.24+ compatibility, O(N) image_id
# indexing, empty-prediction handling, and structured return values.
# ---------------------------------------------------------

from collections import defaultdict
import copy
import json
import os
import pickle

import numpy as np
from pycocotools.coco import COCO


class VCOCOeval(object):

    def __init__(self, vsrl_annot_file, coco_annot_file, split_file):
        """
        Args:
            vsrl_annot_file: path to V-COCO annotations (e.g. vcoco_test.json)
            coco_annot_file: path to COCO annotations (e.g. instances_vcoco_all_2014.json)
            split_file: path to split image IDs (e.g. vcoco_test.ids)
        """
        self.COCO = COCO(coco_annot_file)
        self.VCOCO = _load_vcoco(vsrl_annot_file)
        with open(split_file, "r") as f:
            self.image_ids = np.atleast_1d(np.loadtxt(f, dtype=np.int64))

        assert np.all(
            np.equal(np.sort(np.unique(self.VCOCO[0]["image_id"])), np.sort(self.image_ids))
        )

        self._init_coco()
        self._init_vcoco()

    def _init_vcoco(self):
        actions = [x["action_name"] for x in self.VCOCO]
        roles = [x["role_name"] for x in self.VCOCO]
        self.actions = actions
        self.actions_to_id_map = {v: i for i, v in enumerate(self.actions)}
        self.num_actions = len(self.actions)
        self.roles = roles

    def _init_coco(self):
        category_ids = self.COCO.getCatIds()
        categories = [c["name"] for c in self.COCO.loadCats(category_ids)]
        self.category_to_id_map = dict(zip(categories, category_ids))
        self.classes = ["__background__"] + categories
        self.num_classes = len(self.classes)
        self.json_category_id_to_contiguous_id = {
            v: i + 1 for i, v in enumerate(self.COCO.getCatIds())
        }
        self.contiguous_category_id_to_json_id = {
            v: k for k, v in self.json_category_id_to_contiguous_id.items()
        }

    def _get_vcocodb(self):
        vcocodb = copy.deepcopy(self.COCO.loadImgs(self.image_ids.tolist()))
        for entry in vcocodb:
            self._prep_vcocodb_entry(entry)
            self._add_gt_annotations(entry)
        return vcocodb

    def _prep_vcocodb_entry(self, entry):
        entry["boxes"] = np.empty((0, 4), dtype=np.float32)
        entry["is_crowd"] = np.empty((0,), dtype=bool)
        entry["gt_classes"] = np.empty((0,), dtype=np.int32)
        entry["gt_actions"] = np.empty((0, self.num_actions), dtype=np.int32)
        entry["gt_role_id"] = np.empty((0, self.num_actions, 2), dtype=np.int32)

    def _add_gt_annotations(self, entry):
        ann_ids = self.COCO.getAnnIds(imgIds=entry["id"], iscrowd=None)
        objs = self.COCO.loadAnns(ann_ids)

        valid_objs = []
        valid_ann_ids = []
        width = entry["width"]
        height = entry["height"]
        for i, obj in enumerate(objs):
            if "ignore" in obj and obj["ignore"] == 1:
                continue
            # Convert from x1, y1, w, h to x1, y1, x2, y2
            x1 = obj["bbox"][0]
            y1 = obj["bbox"][1]
            x2 = x1 + np.maximum(0.0, obj["bbox"][2] - 1.0)
            y2 = y1 + np.maximum(0.0, obj["bbox"][3] - 1.0)
            x1, y1, x2, y2 = clip_xyxy_to_image(x1, y1, x2, y2, height, width)
            if obj["area"] > 0 and x2 > x1 and y2 > y1:
                obj["clean_bbox"] = [x1, y1, x2, y2]
                valid_objs.append(obj)
                valid_ann_ids.append(ann_ids[i])

        num_valid_objs = len(valid_objs)
        assert num_valid_objs == len(valid_ann_ids)
        valid_ann_ids_arr = np.array(valid_ann_ids)

        boxes = np.zeros((num_valid_objs, 4), dtype=entry["boxes"].dtype)
        is_crowd = np.zeros((num_valid_objs,), dtype=entry["is_crowd"].dtype)
        gt_classes = np.zeros((num_valid_objs,), dtype=entry["gt_classes"].dtype)
        gt_actions = -np.ones((num_valid_objs, self.num_actions), dtype=entry["gt_actions"].dtype)
        gt_role_id = -np.ones((num_valid_objs, self.num_actions, 2), dtype=entry["gt_role_id"].dtype)

        for ix, obj in enumerate(valid_objs):
            cls = self.json_category_id_to_contiguous_id[obj["category_id"]]
            boxes[ix, :] = obj["clean_bbox"]
            gt_classes[ix] = cls
            is_crowd[ix] = obj["iscrowd"]
            gt_actions[ix, :], gt_role_id[ix, :, :] = self._get_vsrl_data(
                valid_ann_ids[ix], valid_ann_ids_arr
            )

        entry["boxes"] = np.append(entry["boxes"], boxes, axis=0)
        entry["gt_classes"] = np.append(entry["gt_classes"], gt_classes)
        entry["is_crowd"] = np.append(entry["is_crowd"], is_crowd)
        entry["gt_actions"] = np.append(entry["gt_actions"], gt_actions, axis=0)
        entry["gt_role_id"] = np.append(entry["gt_role_id"], gt_role_id, axis=0)

    def _get_vsrl_data(self, ann_id, ann_ids):
        """Get VSRL data for ann_id."""
        action_id = -np.ones((self.num_actions,), dtype=np.int32)
        role_id = -np.ones((self.num_actions, 2), dtype=np.int32)

        in_vcoco = np.where(self.VCOCO[0]["ann_id"] == ann_id)[0]
        if in_vcoco.size > 0:
            action_id[:] = 0
            role_id[:] = -1
        else:
            return action_id, role_id

        for i, x in enumerate(self.VCOCO):
            assert x["action_name"] == self.actions[i]
            has_label = np.where(np.logical_and(x["ann_id"] == ann_id, x["label"] == 1))[0]
            if has_label.size > 0:
                action_id[i] = 1
                assert has_label.size == 1
                rids = x["role_object_id"][has_label]
                assert rids[0, 0] == ann_id
                for j in range(1, rids.shape[1]):
                    if rids[0, j] == 0:
                        continue
                    aid = np.where(ann_ids == rids[0, j])[0]
                    assert aid.size > 0
                    role_id[i, j - 1] = aid[0]
        return action_id, role_id

    @staticmethod
    def _load_and_index_detections(detections):
        """Accepts a .pkl file path or an in-memory list of detection dicts."""
        if isinstance(detections, (str, os.PathLike)):
            with open(detections, "rb") as f:
                dets = pickle.load(f)
        else:
            dets = detections

        dets_by_image = defaultdict(list)
        for det in dets:
            dets_by_image[int(det["image_id"])].append(det)
        return dets_by_image

    def _collect_detections_for_image(self, image_dets):
        num_dets = len(image_dets)
        if num_dets == 0:
            return (
                np.empty((0, 4 + self.num_actions), dtype=np.float32),
                np.empty((0, 5 * self.num_actions, 2), dtype=np.float32),
            )

        agents = np.full((num_dets, 4 + self.num_actions), np.nan, dtype=np.float32)
        roles = np.full((num_dets, 5 * self.num_actions, 2), np.nan, dtype=np.float32)

        for d_idx, det in enumerate(image_dets):
            agents[d_idx, :4] = det["person_box"]
            for aid in range(self.num_actions):
                action_name = self.actions[aid]
                for j, rid in enumerate(self.roles[aid]):
                    key = f"{action_name}_{rid}"
                    if key not in det:
                        continue
                    if rid == "agent":
                        agents[d_idx, 4 + aid] = det[key]
                    else:
                        roles[d_idx, 5 * aid : 5 * aid + 5, j - 1] = det[key]
        return agents, roles

    def _do_eval(self, detections_file, ovr_thresh=0.5, verbose=True):
        vcocodb = self._get_vcocodb()
        dets_by_image = self._load_and_index_detections(detections_file)

        agent_res = self._do_agent_eval(
            vcocodb, dets_by_image, ovr_thresh=ovr_thresh, verbose=verbose
        )
        s1_res = self._do_role_eval(
            vcocodb, dets_by_image, ovr_thresh=ovr_thresh, eval_type="scenario_1", verbose=verbose
        )
        s2_res = self._do_role_eval(
            vcocodb, dets_by_image, ovr_thresh=ovr_thresh, eval_type="scenario_2", verbose=verbose
        )
        return {
            "agent": agent_res,
            "scenario_1": s1_res,
            "scenario_2": s2_res,
        }

    def _do_role_eval(
        self, vcocodb, detections, ovr_thresh=0.5, eval_type="scenario_1", verbose=True
    ):
        dets_by_image = (
            detections if isinstance(detections, dict) else self._load_and_index_detections(detections)
        )

        tp = [[[] for _ in range(2)] for _ in range(self.num_actions)]
        fp = [[[] for _ in range(2)] for _ in range(self.num_actions)]
        sc = [[[] for _ in range(2)] for _ in range(self.num_actions)]
        npos = np.zeros((self.num_actions,), dtype=np.float32)

        for i in range(len(vcocodb)):
            image_id = int(vcocodb[i]["id"])
            gt_inds = np.where(vcocodb[i]["gt_classes"] == 1)[0]
            gt_boxes = vcocodb[i]["boxes"][gt_inds]
            gt_actions = vcocodb[i]["gt_actions"][gt_inds]
            ignore = np.any(gt_actions == -1, axis=1)
            assert np.all(gt_actions[ignore] == -1)

            for aid in range(self.num_actions):
                npos[aid] += np.sum(gt_actions[:, aid] == 1)

            pred_agents, pred_roles = self._collect_detections_for_image(
                dets_by_image.get(image_id, [])
            )

            for aid in range(self.num_actions):
                if len(self.roles[aid]) < 2:
                    continue

                for rid in range(len(self.roles[aid]) - 1):
                    covered = np.zeros((gt_boxes.shape[0],), dtype=bool)
                    gt_role_inds = vcocodb[i]["gt_role_id"][gt_inds, aid, rid]
                    gt_roles = -np.ones_like(gt_boxes)
                    for j in range(gt_boxes.shape[0]):
                        if gt_role_inds[j] > -1:
                            gt_roles[j] = vcocodb[i]["boxes"][gt_role_inds[j]]

                    agent_boxes = pred_agents[:, :4]
                    role_boxes = pred_roles[:, 5 * aid : 5 * aid + 4, rid]
                    agent_scores = pred_roles[:, 5 * aid + 4, rid]

                    valid = np.where(~np.isnan(agent_scores))[0]
                    agent_scores = agent_scores[valid]
                    agent_boxes = agent_boxes[valid, :]
                    role_boxes = role_boxes[valid, :]

                    idx = agent_scores.argsort()[::-1]

                    for j in idx:
                        if gt_boxes.shape[0] == 0:
                            sc[aid][rid].append(agent_scores[j])
                            fp[aid][rid].append(1)
                            tp[aid][rid].append(0)
                            continue

                        pred_box = agent_boxes[j, :]
                        overlaps = get_overlap(gt_boxes, pred_box)
                        jmax = int(overlaps.argmax())
                        ovmax = float(overlaps[jmax])

                        if ignore[jmax]:
                            continue

                        if np.all(gt_roles[jmax, :] == -1):  # no gt role
                            if eval_type == "scenario_1":
                                if np.all(role_boxes[j, :] == 0.0) or np.all(np.isnan(role_boxes[j, :])):
                                    ov_role = 1.0
                                else:
                                    ov_role = 0.0
                            elif eval_type == "scenario_2":
                                ov_role = 1.0
                            else:
                                raise ValueError(f"Unknown eval type: {eval_type}")
                        else:
                            ov_role = float(
                                get_overlap(gt_roles[jmax, :].reshape((1, 4)), role_boxes[j, :])[0]
                            )

                        is_true_action = gt_actions[jmax, aid] == 1
                        sc[aid][rid].append(agent_scores[j])
                        if is_true_action and (ovmax >= ovr_thresh) and (ov_role >= ovr_thresh):
                            if covered[jmax]:
                                fp[aid][rid].append(1)
                                tp[aid][rid].append(0)
                            else:
                                fp[aid][rid].append(0)
                                tp[aid][rid].append(1)
                                covered[jmax] = True
                        else:
                            fp[aid][rid].append(1)
                            tp[aid][rid].append(0)

        role_ap = np.full((self.num_actions, 2), np.nan, dtype=np.float32)
        per_role = {}
        for aid in range(self.num_actions):
            if len(self.roles[aid]) < 2:
                continue
            for rid in range(len(self.roles[aid]) - 1):
                role_label = f"{self.actions[aid]}-{self.roles[aid][rid + 1]}"
                a_sc = np.array(sc[aid][rid], dtype=np.float32)
                if a_sc.size == 0 or npos[aid] == 0:
                    role_ap[aid, rid] = 0.0
                    per_role[role_label] = 0.0
                    continue

                a_fp = np.array(fp[aid][rid], dtype=np.float32)
                a_tp = np.array(tp[aid][rid], dtype=np.float32)
                idx = a_sc.argsort()[::-1]
                a_fp = np.cumsum(a_fp[idx])
                a_tp = np.cumsum(a_tp[idx])

                rec = a_tp / float(npos[aid])
                assert np.amax(rec) <= 1.0 + 1e-6
                prec = a_tp / np.maximum(a_tp + a_fp, np.finfo(np.float64).eps)
                ap = float(voc_ap(rec, prec))
                role_ap[aid, rid] = ap
                per_role[role_label] = ap * 100.0

        mean_ap = float(np.nanmean(role_ap) * 100.0)
        if verbose:
            print("---------Reporting Role AP (%)------------------")
            for aid in range(self.num_actions):
                if len(self.roles[aid]) < 2:
                    continue
                for rid in range(len(self.roles[aid]) - 1):
                    print(
                        "{: >23}: AP = {:0.2f} (#pos = {:d})".format(
                            self.actions[aid] + "-" + self.roles[aid][rid + 1],
                            role_ap[aid, rid] * 100.0,
                            int(npos[aid]),
                        )
                    )
            print("Average Role [%s] AP = %.2f" % (eval_type, mean_ap))
            print("---------------------------------------------")

        return {"mAP": mean_ap, "per_role": per_role}

    def _do_agent_eval(self, vcocodb, detections, ovr_thresh=0.5, verbose=True):
        dets_by_image = (
            detections if isinstance(detections, dict) else self._load_and_index_detections(detections)
        )

        tp = [[] for _ in range(self.num_actions)]
        fp = [[] for _ in range(self.num_actions)]
        sc = [[] for _ in range(self.num_actions)]
        npos = np.zeros((self.num_actions,), dtype=np.float32)

        for i in range(len(vcocodb)):
            image_id = int(vcocodb[i]["id"])
            gt_inds = np.where(vcocodb[i]["gt_classes"] == 1)[0]
            gt_boxes = vcocodb[i]["boxes"][gt_inds]
            gt_actions = vcocodb[i]["gt_actions"][gt_inds]
            ignore = np.any(gt_actions == -1, axis=1)

            for aid in range(self.num_actions):
                npos[aid] += np.sum(gt_actions[:, aid] == 1)

            pred_agents, _ = self._collect_detections_for_image(
                dets_by_image.get(image_id, [])
            )

            for aid in range(self.num_actions):
                covered = np.zeros((gt_boxes.shape[0],), dtype=bool)
                agent_scores = pred_agents[:, 4 + aid]
                agent_boxes = pred_agents[:, :4]

                valid = np.where(~np.isnan(agent_scores))[0]
                agent_scores = agent_scores[valid]
                agent_boxes = agent_boxes[valid, :]

                idx = agent_scores.argsort()[::-1]
                for j in idx:
                    if gt_boxes.shape[0] == 0:
                        sc[aid].append(agent_scores[j])
                        fp[aid].append(1)
                        tp[aid].append(0)
                        continue

                    pred_box = agent_boxes[j, :]
                    overlaps = get_overlap(gt_boxes, pred_box)
                    jmax = int(overlaps.argmax())
                    ovmax = float(overlaps[jmax])

                    if ignore[jmax]:
                        continue

                    is_true_action = gt_actions[jmax, aid] == 1
                    sc[aid].append(agent_scores[j])
                    if is_true_action and (ovmax >= ovr_thresh):
                        if covered[jmax]:
                            fp[aid].append(1)
                            tp[aid].append(0)
                        else:
                            fp[aid].append(0)
                            tp[aid].append(1)
                            covered[jmax] = True
                    else:
                        fp[aid].append(1)
                        tp[aid].append(0)

        agent_ap = np.zeros((self.num_actions,), dtype=np.float32)
        per_action = {}
        for aid in range(self.num_actions):
            a_sc = np.array(sc[aid], dtype=np.float32)
            if a_sc.size == 0 or npos[aid] == 0:
                agent_ap[aid] = 0.0
                per_action[self.actions[aid]] = 0.0
                continue

            a_fp = np.array(fp[aid], dtype=np.float32)
            a_tp = np.array(tp[aid], dtype=np.float32)
            idx = a_sc.argsort()[::-1]
            a_fp = np.cumsum(a_fp[idx])
            a_tp = np.cumsum(a_tp[idx])

            rec = a_tp / float(npos[aid])
            assert np.amax(rec) <= 1.0 + 1e-6
            prec = a_tp / np.maximum(a_tp + a_fp, np.finfo(np.float64).eps)
            ap = float(voc_ap(rec, prec))
            agent_ap[aid] = ap
            per_action[self.actions[aid]] = ap * 100.0

        mean_ap = float(np.nansum(agent_ap) * 100.0 / self.num_actions)
        if verbose:
            print("---------Reporting Agent AP (%)------------------")
            for aid in range(self.num_actions):
                print(
                    "{: >20}: AP = {:0.2f} (#pos = {:d})".format(
                        self.actions[aid], agent_ap[aid] * 100.0, int(npos[aid])
                    )
                )
            print("Average Agent AP = %.2f" % mean_ap)
            print("---------------------------------------------")

        return {"mAP": mean_ap, "per_action": per_action}


def _load_vcoco(vcoco_file):
    print("loading vcoco annotations...")
    with open(vcoco_file, "r") as f:
        vsrl_data = json.load(f)
    for i in range(len(vsrl_data)):
        vsrl_data[i]["role_object_id"] = np.array(vsrl_data[i]["role_object_id"]).reshape(
            (len(vsrl_data[i]["role_name"]), -1)
        ).T
        for j in ["ann_id", "label", "image_id"]:
            vsrl_data[i][j] = np.array(vsrl_data[i][j]).reshape((-1, 1))
    return vsrl_data


def clip_xyxy_to_image(x1, y1, x2, y2, height, width):
    x1 = np.minimum(width - 1.0, np.maximum(0.0, x1))
    y1 = np.minimum(height - 1.0, np.maximum(0.0, y1))
    x2 = np.minimum(width - 1.0, np.maximum(0.0, x2))
    y2 = np.minimum(height - 1.0, np.maximum(0.0, y2))
    return x1, y1, x2, y2


def get_overlap(boxes, ref_box):
    ixmin = np.maximum(boxes[:, 0], ref_box[0])
    iymin = np.maximum(boxes[:, 1], ref_box[1])
    ixmax = np.minimum(boxes[:, 2], ref_box[2])
    iymax = np.minimum(boxes[:, 3], ref_box[3])
    iw = np.maximum(ixmax - ixmin + 1.0, 0.0)
    ih = np.maximum(iymax - iymin + 1.0, 0.0)
    inters = iw * ih

    uni = (
        (ref_box[2] - ref_box[0] + 1.0) * (ref_box[3] - ref_box[1] + 1.0)
        + (boxes[:, 2] - boxes[:, 0] + 1.0) * (boxes[:, 3] - boxes[:, 1] + 1.0)
        - inters
    )
    return inters / uni


def voc_ap(rec, prec):
    """Compute VOC AP given precision and recall [as defined in PASCAL VOC]."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    i = np.where(mrec[1:] != mrec[:-1])[0]
    return np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])