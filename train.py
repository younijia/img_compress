import argparse
import os

import numpy as np

from models import AutoEncoder
from datasets import ImageDataset
from torchvision import transforms
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
from pytorch_msssim import MS_SSIM, ms_ssim, SSIM, ssim
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils import data

from PIL import Image
moel_name='model_ms_ssim'
class MS_SSIM_Loss(MS_SSIM):
    def forward(self, img1, img2):
        return 100*( 1 - super(MS_SSIM_Loss, self).forward(img1, img2) )

class SSIM_Loss(SSIM):
    def forward(self, img1, img2):
        return 100*( 1 - super(SSIM_Loss, self).forward(img1, img2) )

def get_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="/home/yuanhua/Downloads/MachineLearning/work-space/pytorch-ms-ssim/pytorch-msssim/tests/ae_example/latest_model-ms_ssim.pt", type=str,
                        help="path to trained model. Leave it None if you want to retrain your model")
    parser.add_argument("--gpu_id", type=str, default='0', help="GPU ID")

    parser.add_argument("--loss_type", type=str, default='ms_ssim', choices=['ssim','ms_ssim'])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--total_epochs", type=int, default=55)
    return parser


def main():
    opts = get_argparser().parse_args()
    ms_ssim_scores = []
    losses = []
    # dataset
    train_trainsform = transforms.Compose([
        transforms.RandomCrop(size=512, pad_if_needed=True),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor()
    ])

    train_loader = data.DataLoader( 
        data.ConcatDataset([
            ImageDataset(root = 'datasets/data/CLIC/train', transform=train_trainsform),
            ImageDataset(root = 'datasets/data/CLIC/val', transform=train_trainsform),
        ]), batch_size=opts.batch_size, shuffle=True, num_workers=2, drop_last=True)
     
    val_loader = data.DataLoader( 
        ImageDataset( root = 'datasets/data/kodak', transform=val_transform),
        batch_size=1, shuffle=False, num_workers=1)     

    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id
    device = torch.device( 'cuda' if torch.cuda.is_available() else 'cpu' )

    print("Train set: %d, Val set: %d"%(len(train_loader.dataset), len(val_loader.dataset)))
    model = AutoEncoder(C=128, M=128, in_chan=3, out_chan=3).to(device)

    # optimizer
    optimizer = torch.optim.Adam(model.parameters(),
                                    lr=1e-4, weight_decay=1e-5)

    # checkpoint
    best_score = 0.0
    cur_epoch = 0
    if opts.ckpt is not None and os.path.isfile(opts.ckpt):
        model.load_state_dict(torch.load(opts.ckpt))
    else:
        print("[!] Retrain")

    if opts.loss_type=='ssim':
        criterion = SSIM_Loss(data_range=1.0, size_average=True, channel=3)
    else:
        criterion = MS_SSIM_Loss(data_range=1.0, size_average=True, channel=3)

    #==========   Train Loop   ==========#

    for cur_epoch in range(opts.total_epochs):
        epoch_loss = 0.0
        # =====  Train  =====
        model.train()
        for cur_step, images in enumerate( train_loader ):
            images = images.to(device, dtype=torch.float32)
            optimizer.zero_grad()
            print("input_size",torch.numel(images))
            outputs = model(images)
            print("output_size",torch.numel(outputs))
            
            loss=criterion(outputs, images) 
            loss.backward()

            optimizer.step()
            epoch_loss += loss.item()
            if (cur_step)%opts.log_interval==0:
                print("Epoch %d, Batch %d/%d, loss=%.6f"%(cur_epoch, cur_step, len(train_loader), loss.item()))
        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        print("Epoch %d, loss=%.6f"%(cur_epoch, avg_loss))
        # =====  Save Latest Model  =====
        torch.save( model.state_dict(), 'latest_model-ms_ssim.pt' )

        # =====  Validation  =====
        print("Val on Kodak dataset...")
        best_score = 0.0
        cur_score = test(opts, model, val_loader, criterion, device).cpu().detach().item()
        ms_ssim_scores.append(cur_score)
        print("%s = %.6f"%(opts.loss_type, cur_score))
        # =====  Save Best Model  =====
        if cur_score>best_score: # save best model
            best_score = cur_score
            torch.save( model.state_dict(), 'best_model-ms_ssim.pt' )
            print("Best model saved as best_model.pt")
        print(losses)
        print(ms_ssim_scores)
        # =====  Plot MS-SSIM Scores  =====
    plt.figure()
    plt.subplot(2, 1, 1)
    plt.plot(range(1, len(ms_ssim_scores) + 1), 'r-',ms_ssim_scores, marker='o')
    plt.title('MS-SSIM Score per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('MS-SSIM Score')
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(range(1, len(losses) + 1), losses, 'b-',marker='o')
    plt.title('Loss per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_metrics.png')
    plt.close()
    print("Training finished")






def test(opts, model, val_loader, criterion, device):
    model.eval()
    cur_score = 0.0
    
    metric = ssim if opts.loss_type=='ssim' else ms_ssim

    with torch.no_grad():
        for i, images in enumerate( val_loader ):
            images = images.to(device, dtype=torch.float32)
            outputs= model(images)
            # save the first reconstructed image
            if i==20:
                Image.fromarray( (outputs*255).squeeze(0).detach().cpu().numpy().astype('uint8').transpose(1,2,0) ).save('recons_%s.png'%(opts.loss_type))
            cur_score+=metric(outputs, images, data_range=1.0)
        cur_score /= len(val_loader.dataset)
    return cur_score

if __name__=='__main__':
    main()


    



