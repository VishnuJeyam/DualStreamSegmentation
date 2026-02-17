class TaskInteractionLoss:
    def __init__(self, seg_loss_fn, sr_loss_fn):
        self.seg_loss_fn = seg_loss_fn
        self.sr_loss_fn = sr_loss_fn

    def __call__(self, fuse_seg, fuse_sr, gt_seg, gt_sr):
        loss_seg = self.seg_loss_fn(fuse_seg, gt_seg)
        loss_sr = self.sr_loss_fn(fuse_sr, gt_sr)
        return loss_seg + loss_sr
