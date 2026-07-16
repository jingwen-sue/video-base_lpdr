# -*- coding: utf-8 -*-
# /usr/bin/env/python3

'''
Pytorch implementation for LPRNet.
Author: aiboy.wei@outlook.com .
'''

from data.load_data import CHARS, CHARS_DICT, LPRDataLoader
from ctc_decoder import ctc_beam_decode_batch
from model.LPRNet import build_lprnet
# import torch.backends.cudnn as cudnn
from torch.autograd import Variable
import torch.nn.functional as F
from torch.utils.data import *
from torch import optim
import torch.nn as nn
import numpy as np
import argparse
import torch
import time
import os

def sparse_tuple_for_ctc(T_length, lengths):
    input_lengths = []
    target_lengths = []

    for ch in lengths:
        input_lengths.append(T_length)
        target_lengths.append(ch)

    return tuple(input_lengths), tuple(target_lengths)

def adjust_learning_rate(optimizer, cur_epoch, base_lr, lr_schedule):
    """
    Sets the learning rate
    """
    # 每经过一个里程碑将学习率衰减为原来的0.1；超过最后一个
    # 里程碑后继续保持最低学习率，避免错误地恢复到base_lr。
    decay_count = sum(cur_epoch >= milestone for milestone in lr_schedule)
    lr = base_lr * (0.1 ** decay_count)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return lr

def get_parser():
    parser = argparse.ArgumentParser(description='parameters to train net')
    parser.add_argument('--max_epoch', default=30, type=int, help='epoch to train the network')
    parser.add_argument('--img_size', default=[94, 24], nargs=2, type=int, help='the image size')
    parser.add_argument('--train_img_dirs', default="./LP_dataset_perspective/train/labels.txt", help='train labels.txt path')
    parser.add_argument('--test_img_dirs', default="./LP_dataset_perspective/val/labels.txt", help='validation labels.txt path')
    parser.add_argument('--dropout_rate', default=0.5, type=float, help='dropout rate.')
    parser.add_argument('--learning_rate', default=0.01, type=float, help='base value of learning rate.')
    parser.add_argument('--lpr_max_len', default=8, type=int, help='license plate number max length.')
    parser.add_argument('--train_batch_size', default=128, type=int, help='training batch size.')
    parser.add_argument('--test_batch_size', default=120, type=int, help='testing batch size.')
    parser.add_argument('--num_workers', default=8, type=int, help='Number of workers used in dataloading')
    parser.add_argument('--cuda', default=True, action=argparse.BooleanOptionalAction, help='Use cuda to train model')
    parser.add_argument('--resume_epoch', default=0, type=int, help='resume iter for retraining')
    parser.add_argument('--save_interval', default=2000, type=int, help='interval for save model state dict')
    parser.add_argument('--test_interval', default=0, type=int, help='interval for intermediate evaluation; 0 disables it')
    parser.add_argument('--beam_width', default=10, type=int, help='CTC beam width')
    parser.add_argument('--beam_char_topk', default=12, type=int, help='candidate classes per CTC time step')
    parser.add_argument('--plate_lengths', default=[7], nargs='+', type=int, help='valid plate lengths')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum')
    parser.add_argument('--weight_decay', default=2e-5, type=float, help='Weight decay for SGD')
    parser.add_argument('--lr_schedule', default=[10, 20, 28], nargs='+', type=int, help='schedule for learning rate.')
    parser.add_argument('--save_folder', default='./weights/lprnet_perspective_aug_beam/', help='Location to save checkpoint models')
    # parser.add_argument('--pretrained_model', default='./weights/Final_LPRNet_model.pth', help='pretrained base model')
    parser.add_argument('--pretrained_model', default='', help='pretrained base model')

    args = parser.parse_args()

    return args

def collate_fn(batch):
    imgs = []
    labels = []
    lengths = []
    for _, sample in enumerate(batch):
        img, label, length = sample
        imgs.append(torch.from_numpy(img))
        labels.extend(label)
        lengths.append(length)
    labels = np.asarray(labels).flatten().astype(np.int64)

    return (torch.stack(imgs, 0), torch.from_numpy(labels), lengths)

def train():
    args = get_parser()

    T_length = 18 # args.lpr_max_len
    epoch = 0 + args.resume_epoch
    loss_val = 0

    os.makedirs(args.save_folder,exist_ok=True)

    lprnet = build_lprnet(lpr_max_len=args.lpr_max_len, phase="train", class_num=len(CHARS), dropout_rate=args.dropout_rate)
    device = torch.device("cuda:0" if args.cuda else "cpu")
    lprnet.to(device)
    print("Successful to build network!")

    # load pretrained model
    if args.pretrained_model:
        lprnet.load_state_dict(torch.load(args.pretrained_model, map_location=device))
        print("load pretrained model successful!")
    # else:
    #     def xavier(param):
    #         nn.init.xavier_uniform(param)

    #     def weights_init(m):
    #         for key in m.state_dict():
    #             if key.split('.')[-1] == 'weight':
    #                 if 'conv' in key:
    #                     nn.init.kaiming_normal_(m.state_dict()[key], mode='fan_out')
    #                 if 'bn' in key:
    #                     m.state_dict()[key][...] = xavier(1)
    #             elif key.split('.')[-1] == 'bias':
    #                 m.state_dict()[key][...] = 0.01

    #     lprnet.backbone.apply(weights_init)
    #     lprnet.container.apply(weights_init)
    #     print("initial net weights successful!")

    else:
        print("Train from scratch with PyTorch default initialization.")

    # define optimizer
    # optimizer = optim.SGD(lprnet.parameters(), lr=args.learning_rate,
    #                       momentum=args.momentum, weight_decay=args.weight_decay)
    optimizer = optim.RMSprop(lprnet.parameters(), lr=args.learning_rate, alpha = 0.9, eps=1e-08,
                         momentum=args.momentum, weight_decay=args.weight_decay)
    train_img_dirs = os.path.expanduser(args.train_img_dirs)
    test_img_dirs = os.path.expanduser(args.test_img_dirs)
    train_dataset = LPRDataLoader(
        train_img_dirs.split(','),
        args.img_size,
        args.lpr_max_len,
        augment=True,
    )
    test_dataset = LPRDataLoader(
        test_img_dirs.split(','),
        args.img_size,
        args.lpr_max_len,
        augment=False,
    )
    calibration_dataset = LPRDataLoader(
        train_img_dirs.split(','),
        args.img_size,
        args.lpr_max_len,
        augment=False,
    )

    epoch_size = len(train_dataset) // args.train_batch_size
    max_iter = args.max_epoch * epoch_size
    best_accuracy = -1.0
    best_model_path = os.path.join(
        args.save_folder,
        'Best_LPRNet_model.pth',
    )

    ctc_loss = nn.CTCLoss(blank=len(CHARS)-1, reduction='mean') # reduction: 'none' | 'mean' | 'sum'

    if args.resume_epoch > 0:
        start_iter = args.resume_epoch * epoch_size
    else:
        start_iter = 0

    for iteration in range(start_iter, max_iter):
        if iteration % epoch_size == 0:
            # create batch iterator
            batch_iterator = iter(DataLoader(train_dataset, args.train_batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn))
            loss_val = 0
            epoch += 1

        if args.save_interval > 0 and iteration != 0 and iteration % args.save_interval == 0:
            torch.save(
                lprnet.state_dict(),
                os.path.join(
                    args.save_folder,
                    f"LPRNet_iteration_{iteration}.pth",
                ),
            )

        if args.test_interval > 0 and (iteration + 1) % args.test_interval == 0:
            Beam_Decode_Eval(lprnet, test_dataset, args)

        start_time = time.time()
        # load train data
        images, labels, lengths = next(batch_iterator)
        # labels = np.array([el.numpy() for el in labels]).T
        # print(labels)
        # get ctc parameters
        input_lengths, target_lengths = sparse_tuple_for_ctc(T_length, lengths)
        # update lr
        lr = adjust_learning_rate(optimizer, epoch, args.learning_rate, args.lr_schedule)

        if args.cuda:
            images = Variable(images, requires_grad=False).cuda()
            labels = Variable(labels, requires_grad=False).cuda()
        else:
            images = Variable(images, requires_grad=False)
            labels = Variable(labels, requires_grad=False)

        # forward
        logits = lprnet(images)
        log_probs = logits.permute(2, 0, 1) # for ctc loss: T x N x C
        # print(labels.shape)
        log_probs = log_probs.log_softmax(2).requires_grad_()
        # log_probs = log_probs.detach().requires_grad_()
        # print(log_probs.shape)
        # backprop
        optimizer.zero_grad()
        loss = ctc_loss(log_probs, labels, input_lengths=input_lengths, target_lengths=target_lengths)
        if not np.isfinite(loss.item()):
            continue
        loss.backward()
        optimizer.step()
        loss_val += loss.item()
        end_time = time.time()
        if iteration % 20 == 0:
            print('Epoch:' + repr(epoch) + ' || epochiter: ' + repr(iteration % epoch_size) + '/' + repr(epoch_size)
                  + '|| Totel iter ' + repr(iteration) + ' || Loss: %.4f||' % (loss.item()) +
                  'Batch time: %.4f sec. ||' % (end_time - start_time) + 'LR: %.8f' % (lr))

        # 每个epoch结束后使用快速greedy解码验证，并保存整牌准确率最高的模型。
        if (iteration + 1) % epoch_size == 0:
            print(f"Epoch {epoch} validation:")
            validation_accuracy = Greedy_Decode_Eval(
                lprnet,
                test_dataset,
                args,
            )

            if validation_accuracy > best_accuracy:
                best_accuracy = validation_accuracy
                torch.save(lprnet.state_dict(), best_model_path)
                print(
                    f"[Info] Best model updated: "
                    f"accuracy={best_accuracy:.6f}, "
                    f"path={best_model_path}"
                )

    # 后续校准和最终评估都从验证集表现最好的epoch开始。
    if os.path.isfile(best_model_path):
        lprnet.load_state_dict(
            torch.load(best_model_path, map_location=device)
        )
        print(
            f"Loaded best validation model: "
            f"accuracy={best_accuracy:.6f}"
        )

    # 关闭Dropout，仅使用训练集重新统计BatchNorm运行均值和方差。
    recalibrate_batch_norm(lprnet, calibration_dataset, args)

    print("Final validation Accuracy:")
    Beam_Decode_Eval(lprnet, test_dataset, args)

    # 保存已完成BatchNorm校准、可用于eval推理的最终参数。
    torch.save(
        lprnet.state_dict(),
        os.path.join(args.save_folder, 'Final_LPRNet_model.pth'),
    )


@torch.no_grad()
def Greedy_Decode_Eval(Net, datasets, args):
    """快速验证整牌准确率，用于逐epoch选择最佳模型。"""
    was_training = Net.training
    Net.eval()
    data_loader = DataLoader(
        datasets,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
    )

    blank_index = len(CHARS) - 1
    correct = 0
    total = 0

    for images, labels, lengths in data_loader:
        start = 0
        targets = []
        for length in lengths:
            targets.append(labels[start:start + length].tolist())
            start += length

        images = images.to(next(Net.parameters()).device)
        predictions = Net(images).argmax(dim=1).cpu().numpy()

        for prediction, target in zip(predictions, targets):
            decoded = []
            previous = blank_index
            for character in prediction:
                character = int(character)
                if character != blank_index and character != previous:
                    decoded.append(character)
                previous = character

            correct += decoded == target
            total += 1

    if was_training:
        Net.train()

    accuracy = correct / total if total else 0.0
    print(
        f"[Info] Greedy Validation Accuracy: {accuracy:.6f} "
        f"[{correct}/{total}]"
    )
    return accuracy


@torch.no_grad()
def recalibrate_batch_norm(Net, datasets, args):
    """关闭Dropout，使用训练集重新校准BatchNorm运行统计量。"""
    batch_norm_layers = []

    # 整体使用eval模式，确保Dropout在校准期间关闭。
    Net.eval()

    # 仅将BatchNorm切换为train，更新无Dropout特征的统计量。
    for module in Net.modules():
        if isinstance(module, nn.BatchNorm2d):
            batch_norm_layers.append((module, module.momentum))
            module.reset_running_stats()
            module.momentum = None
            module.train()

    if not batch_norm_layers:
        return

    calibration_loader = DataLoader(
        datasets,
        batch_size=args.train_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
    )

    print("Recalibrating BatchNorm with training data...")

    for batch_index, (images, _, _) in enumerate(calibration_loader, start=1):
        if args.cuda:
            images = images.cuda(non_blocking=True)

        Net(images)

        if batch_index % 100 == 0 or batch_index == len(calibration_loader):
            print(
                f"BatchNorm calibration: "
                f"{batch_index}/{len(calibration_loader)}"
            )

    for module, original_momentum in batch_norm_layers:
        module.momentum = original_momentum

    Net.eval()
    print("BatchNorm recalibration completed.")

@torch.no_grad()
def Beam_Decode_Eval(Net, datasets, args):
    was_training = Net.training
    Net.eval()
    data_loader = DataLoader(
        datasets,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
    )

    Tp = 0
    Tn_1 = 0
    Tn_2 = 0
    t1 = time.time()
    for images, labels, lengths in data_loader:
        # load train data
        start = 0
        targets = []
        for length in lengths:
            label = labels[start:start+length]
            targets.append(label)
            start += length
        targets = np.array([el.numpy() for el in targets])

        if args.cuda:
            images = Variable(images.cuda())
        else:
            images = Variable(images)

        # forward + constrained CTC prefix beam search
        log_probs = F.log_softmax(Net(images), dim=1)
        preb_labels = ctc_beam_decode_batch(
            log_probs.cpu().numpy(),
            CHARS,
            beam_width=args.beam_width,
            char_topk=args.beam_char_topk,
            valid_lengths=tuple(args.plate_lengths),
        )

        for i, label in enumerate(preb_labels):
            if len(label) != len(targets[i]):
                Tn_1 += 1
                continue
            if (np.asarray(targets[i]) == np.asarray(label)).all():
                Tp += 1
            else:
                Tn_2 += 1

    if was_training:
        Net.train()

    total = Tp + Tn_1 + Tn_2
    Acc = Tp * 1.0 / total if total else 0.0
    print("[Info] Validation Accuracy: {} [{}:{}:{}:{}]".format(Acc, Tp, Tn_1, Tn_2, total))
    t2 = time.time()
    print("[Info] Validation Speed: {}s 1/{}]".format((t2 - t1) / total if total else 0.0, total))

    return Acc


if __name__ == "__main__":
    train()
