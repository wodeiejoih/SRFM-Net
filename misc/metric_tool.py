"""STADE-CDNet metrics. Rows are ground truth and columns are predictions."""

import numpy as np


def cm2score(confusion_matrix):
    hist = np.asarray(confusion_matrix, dtype=np.float64)
    n_class = hist.shape[0]
    tp = np.diag(hist)
    sum_a1 = hist.sum(axis=1)
    sum_a0 = hist.sum(axis=0)
    acc = tp.sum() / (hist.sum() + np.finfo(np.float32).eps)

    recall = tp / (sum_a1 + np.finfo(np.float32).eps)

    precision = tp / (sum_a0 + np.finfo(np.float32).eps)

    F1 = 2 * recall * precision / (recall + precision + np.finfo(np.float32).eps)
    mean_F1 = np.nanmean(F1)
    iu = tp / (sum_a1 + hist.sum(axis=0) - tp + np.finfo(np.float32).eps)
    mean_iu = np.nanmean(iu)

    cls_iou = dict(zip(["iou_" + str(i) for i in range(n_class)], iu))

    cls_precision = dict(zip(["precision_" + str(i) for i in range(n_class)], precision))
    cls_recall = dict(zip(["recall_" + str(i) for i in range(n_class)], recall))
    cls_F1 = dict(zip(["F1_" + str(i) for i in range(n_class)], F1))

    score_dict = {"acc": acc, "miou": mean_iu, "mf1": mean_F1}
    score_dict.update(cls_iou)
    score_dict.update(cls_F1)
    score_dict.update(cls_precision)
    score_dict.update(cls_recall)
    return {k: float(v) for k, v in score_dict.items()}
