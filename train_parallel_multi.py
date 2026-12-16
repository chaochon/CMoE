import os
from options import opt

if "CUDA_VISIBLE_DEVICES" not in os.environ and "LOCAL_RANK" not in os.environ and opt.gpu_id:
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id

import logging
from datetime import datetime

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader

import Models.misc as utils
import Models.samplers as samplers
from Models.data_multi import SalObjDataset, test_dataset
from Models.default import _C as cfg
from Models.model_multi import Net
from Models.train_utils import (
    SoftDiceLoss,
    atomic_save,
    autocast_ctx,
    ensure_trailing_slash,
    load_training_checkpoint,
    make_grad_scaler,
    resolve_device,
    save_training_checkpoint,
    set_seed,
    unwrap_model,
)
from Models.utils import clip_gradient

cudnn.benchmark = True
utils.init_distributed_mode(cfg.TRAIN)
device = resolve_device(opt, cfg)
use_amp = bool(opt.amp and device.type == "cuda")
grad_accum = max(1, int(opt.grad_accum))

seed = cfg.TRAIN.seed + utils.get_rank()
set_seed(seed)

model = Net()
if not opt.resume and opt.load_rgb and opt.load_t:
    model.load_pre(opt.load_rgb, opt.load_t)
    print("load expert models from", opt.load_rgb, opt.load_t)
elif not opt.resume:
    print("Skipping uni-modal expert weight loading (--load_rgb or --load_t empty).")
model.to(device)

n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_all_parameters = sum(p.numel() for p in model.parameters())
print("number of all params:", n_all_parameters)
print("number of trainable params:", n_parameters)
print(f"device: {device} | distributed: {cfg.TRAIN.distributed} | amp: {use_amp} | grad_accum: {grad_accum}")

optimizer = torch.optim.AdamW(
    (p for p in model.parameters() if p.requires_grad),
    lr=opt.lr,
    weight_decay=cfg.TRAIN.weight_decay,
)
lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, cfg.TRAIN.lr_drop)
scaler = make_grad_scaler(use_amp)

train_image_root = ensure_trailing_slash(opt.rgb_label_root)
train_gt_root = ensure_trailing_slash(opt.gt_label_root)
train_depth_root = ensure_trailing_slash(opt.depth_label_root)
val_image_root = ensure_trailing_slash(opt.val_rgb_root)
val_gt_root = ensure_trailing_slash(opt.val_gt_root)
val_depth_root = ensure_trailing_slash(opt.val_depth_root)
save_path = opt.save_path
os.makedirs(save_path, exist_ok=True)

print("load data...")
dataset_train = SalObjDataset(train_image_root, train_gt_root, train_depth_root, trainsize=opt.trainsize)
dataset_test = test_dataset(val_image_root, val_gt_root, val_depth_root, opt.trainsize)

if cfg.TRAIN.distributed:
    sampler_train = samplers.DistributedSampler(dataset_train)
else:
    sampler_train = torch.utils.data.RandomSampler(dataset_train)

batch_sampler_train = torch.utils.data.BatchSampler(
    sampler_train, opt.batchsize, drop_last=(len(dataset_train) >= opt.batchsize)
)
train_loader = DataLoader(
    dataset_train,
    batch_sampler=batch_sampler_train,
    num_workers=opt.num_workers,
    pin_memory=(device.type == "cuda"),
)
total_step = len(train_loader)

start_epoch = 1
best_mae = float("inf")
best_epoch = 0
step = 0
if opt.resume:
    start_epoch, best_mae, best_epoch, step = load_training_checkpoint(
        opt.resume, model, optimizer, lr_scheduler, scaler
    )

if cfg.TRAIN.distributed:
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[cfg.TRAIN.gpu], find_unused_parameters=True
    )

logging.basicConfig(
    filename=os.path.join(save_path, "log.log"),
    format="[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]",
    level=logging.INFO,
    filemode="a",
    datefmt="%Y-%m-%d %I:%M:%S %p",
)
logging.info("CMoE_Multi-Train")
logging.info(
    "epoch:%s;lr:%s;batchsize:%s;trainsize:%s;clip:%s;amp:%s;grad_accum:%s;load_rgb:%s;load_t:%s;save_path:%s",
    opt.epoch,
    opt.lr,
    opt.batchsize,
    opt.trainsize,
    opt.clip,
    use_amp,
    grad_accum,
    opt.load_rgb,
    opt.load_t,
    save_path,
)

writer = SummaryWriter(os.path.join(save_path, "tb_logs")) if utils.is_main_process() else None
dice = SoftDiceLoss()


def miss_loss(
    fr4_1, fr4_2, fr3_1, fr3_2, fr2_1, fr2_2, fr1_1, fr1_2,
    ft4_1, ft4_2, ft3_1, ft3_2, ft2_1, ft2_2, ft1_1, ft1_2,
):
    total_loss = 0.0
    feature_pairs = [
        (fr1_1, fr1_2), (fr2_1, fr2_2), (fr3_1, fr3_2), (fr4_1, fr4_2),
        (ft1_1, ft1_2), (ft2_1, ft2_2), (ft3_1, ft3_2), (ft4_1, ft4_2),
    ]
    for feature1, feature2 in feature_pairs:
        total_loss = total_loss + F.mse_loss(feature1, feature2)
    return total_loss


def train(train_loader, model, optimizer, epoch, save_path):
    global step
    model.train()
    loss_all = 0.0
    epoch_step = 0
    if cfg.TRAIN.distributed:
        sampler_train.set_epoch(epoch)
    optimizer.zero_grad(set_to_none=True)
    effective_total = min(total_step, opt.max_steps) if opt.max_steps > 0 else total_step
    try:
        for i, (images, gts, depths) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=(device.type == "cuda"))
            depths = depths.to(device, non_blocking=(device.type == "cuda"))
            gts = gts.to(device, non_blocking=(device.type == "cuda"))

            with autocast_ctx(device, use_amp):
                (
                    out,
                    fr4_1, fr4_2, fr3_1, fr3_2, fr2_1, fr2_2, fr1_1, fr1_2,
                    ft4_1, ft4_2, ft3_1, ft3_2, ft2_1, ft2_2, ft1_1, ft1_2,
                ) = model(images, depths, "train")
                loss1_fusion = F.binary_cross_entropy_with_logits(out, gts)
                dice_loss = dice(out, gts)
                loss_miss = miss_loss(
                    fr4_1, fr4_2, fr3_1, fr3_2, fr2_1, fr2_2, fr1_1, fr1_2,
                    ft4_1, ft4_2, ft3_1, ft3_2, ft2_1, ft2_2, ft1_1, ft1_2,
                )
                loss = loss1_fusion + dice_loss + loss_miss
                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()
            if i % grad_accum == 0 or i == effective_total:
                scaler.unscale_(optimizer)
                clip_gradient(optimizer, opt.clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            step += 1
            epoch_step += 1
            loss_val = float(loss.detach().item())
            bce_val = float(loss1_fusion.detach().item())
            dice_val = float(dice_loss.detach().item())
            miss_val = float(loss_miss.detach().item())
            loss_all += loss_val

            if writer is not None and (i % 20 == 0 or i == effective_total or i == 1):
                writer.add_scalar("train/loss", loss_val, step)
                writer.add_scalar("train/bce", bce_val, step)
                writer.add_scalar("train/dice", dice_val, step)
                writer.add_scalar("train/miss", miss_val, step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)

            if i % 50 == 0 or i == effective_total or i == 1:
                print(
                    "{} Epoch [{:03d}/{:03d}] || Step [{:04d}/{:04d}] || loss: {:.4f} || bce: {:.4f} || dice: {:.4f} || miss: {:.4f}".format(
                        datetime.now(), epoch, opt.epoch, i, effective_total, loss_val, bce_val, dice_val, miss_val
                    ),
                    flush=True,
                )
                logging.info(
                    "#TRAIN#:Epoch [%03d/%03d], Step [%04d/%04d], loss: %.4f || loss1_fusion: %.4f || dice: %.4f || miss: %.4f",
                    epoch,
                    opt.epoch,
                    i,
                    effective_total,
                    loss_val,
                    bce_val,
                    dice_val,
                    miss_val,
                )

            if opt.max_steps > 0 and i >= opt.max_steps:
                break

        if epoch_step > 0:
            loss_all /= epoch_step
        logging.info("#TRAIN#:Epoch [%03d/%03d], Loss_AVG: %.4f", epoch, opt.epoch, loss_all)
        if writer is not None:
            writer.add_scalar("train/epoch_loss", loss_all, epoch)

        if opt.save_interval > 0 and epoch % opt.save_interval == 0 and utils.is_main_process():
            atomic_save(
                unwrap_model(model).state_dict(),
                os.path.join(save_path, f"HyperNet_epoch_{epoch}.pth"),
            )
    except KeyboardInterrupt:
        print("Keyboard Interrupt: saving latest checkpoint and exiting.")
        save_training_checkpoint(
            save_path, epoch - 1, model, optimizer, lr_scheduler, scaler, best_mae, best_epoch, step, "latest.pth"
        )
        if utils.is_main_process():
            atomic_save(
                unwrap_model(model).state_dict(),
                os.path.join(save_path, f"HyperNet_epoch_{epoch}_interrupt.pth"),
            )
        raise


def val(test_loader, model, epoch, save_path):
    global best_mae, best_epoch
    model.eval()
    test_loader.index = 0
    num_samples = min(test_loader.size, opt.max_val_samples) if opt.max_val_samples > 0 else test_loader.size
    with torch.no_grad():
        mae_sum = 0.0
        for _ in range(num_samples):
            image, gt, depth, name, img_for_post = test_loader.load_data()
            gt = np.asarray(gt, np.float32)
            gt /= gt.max() + 1e-8
            image = image.to(device)
            depth = depth.to(device)

            with autocast_ctx(device, use_amp):
                out = model(image, depth, "test")
            res = F.interpolate(out[0].float(), size=gt.shape, mode="bilinear", align_corners=False)
            res = res.sigmoid().cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            mae_sum += np.sum(np.abs(res - gt)) * 1.0 / (gt.shape[0] * gt.shape[1])

        mae = mae_sum / max(1, num_samples)
        if mae < best_mae:
            best_mae = mae
            best_epoch = epoch
            if utils.is_main_process():
                atomic_save(
                    unwrap_model(model).state_dict(),
                    os.path.join(save_path, "SPNet_epoch_best.pth"),
                )
            print(f"best epoch: {epoch} (MAE: {best_mae:.4f})", flush=True)

        print(
            "Epoch: {} MAE: {:.4f} #### bestMAE: {:.4f} bestEpoch: {}".format(
                epoch, mae, best_mae, best_epoch
            ),
            flush=True,
        )
        logging.info("#TEST#:Epoch:%d MAE:%.6f bestEpoch:%d bestMAE:%.6f", epoch, mae, best_epoch, best_mae)
        if writer is not None:
            writer.add_scalar("val/mae", mae, epoch)


if __name__ == "__main__":
    print("Start train...", flush=True)
    for epoch in range(start_epoch, opt.epoch + 1):
        train(train_loader, model, optimizer, epoch, save_path)
        should_val = epoch == 1 or (
            epoch >= opt.val_start and (epoch - opt.val_start) % max(1, opt.val_interval) == 0
        )
        if should_val and utils.is_main_process():
            val(dataset_test, model, epoch, save_path)
        save_training_checkpoint(
            save_path, epoch, model, optimizer, lr_scheduler, scaler, best_mae, best_epoch, step, "latest.pth"
        )
    if writer is not None:
        writer.close()
