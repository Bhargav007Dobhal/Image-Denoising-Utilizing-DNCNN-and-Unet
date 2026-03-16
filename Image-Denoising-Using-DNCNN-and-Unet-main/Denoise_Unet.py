import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm
import wandb
import argparse
import torch.cuda.amp as amp

# Argument parsing
parser = argparse.ArgumentParser()
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--lr', type=float, default=0.001)
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--noise_level', type=int, default=35)
args = parser.parse_args()

# Initialize W&B
wandb.init(project="unet-denoising-optimized", config=args)
config = wandb.config

# Setup GPU optimizations
def setup_gpu_environment():
    # Enable expandable segments and memory optimizations
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # Enable TF32 for faster math (Ampere+ GPUs)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # Enable optimized attention implementations
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cudnn.benchmark = True
    
    # Clear cache
    torch.cuda.empty_cache()

setup_gpu_environment()

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Dataset class
class CBSDDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, transform=None):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.transform = transform
        self.image_files = [f for f in os.listdir(noisy_dir) if f.endswith('.png')]
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        noisy_img = Image.open(os.path.join(self.noisy_dir, self.image_files[idx])).convert('L')
        clean_img = Image.open(os.path.join(self.clean_dir, self.image_files[idx])).convert('L')
        
        if self.transform:
            noisy_img = self.transform(noisy_img)
            clean_img = self.transform(clean_img)
        
        # Convert to numpy arrays and normalize
        noisy_img = np.array(noisy_img, dtype=np.float32) / 255.0
        clean_img = np.array(clean_img, dtype=np.float32) / 255.0
        
        # Add channel dimension
        noisy_img = torch.from_numpy(noisy_img).unsqueeze(0)
        clean_img = torch.from_numpy(clean_img).unsqueeze(0)
        
        return noisy_img, clean_img

# UNet architecture (optimized)
class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        
        # Encoder
        self.enc1 = self.conv_block(1, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, 512)
        
        self.pool = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = self.conv_block(512, 1024)
        
        # Decoder
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = self.conv_block(1024, 512)
        
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = self.conv_block(512, 256)
        
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(256, 128)
        
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(128, 64)
        
        # Output
        self.out = nn.Conv2d(64, 1, kernel_size=1)
    
    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))
        
        # Bottleneck
        bottleneck = self.bottleneck(self.pool(enc4))
        
        # Decoder with skip connections
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.dec4(dec4)
        
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.dec3(dec3)
        
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.dec2(dec2)
        
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.dec1(dec1)
        
        return self.out(dec1)

# Memory monitoring
def check_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        wandb.log({
            "gpu_memory_allocated": allocated,
            "gpu_memory_reserved": reserved
        })
        print(f"GPU Memory - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")

# Training function with AMP
def train(model, loader, criterion, optimizer, epoch, scaler):
    model.train()
    total_loss = 0
    
    for noisy, clean in tqdm(loader, desc=f'Epoch {epoch}'):
        noisy, clean = noisy.to(device), clean.to(device)
        
        optimizer.zero_grad()
        
        # Mixed precision forward pass
        with amp.autocast():
            outputs = model(noisy)
            loss = criterion(outputs, clean)
        
        # Scaled backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(loader)
    wandb.log({"train_loss": avg_loss, "epoch": epoch})
    return avg_loss

# Evaluation function with AMP
def evaluate(model, loader):
    model.eval()
    total_psnr = 0
    total_ssim = 0
    
    with torch.no_grad():
        for noisy, clean in loader:
            noisy, clean = noisy.to(device), clean.to(device)
            
            # Mixed precision evaluation
            with amp.autocast():
                outputs = model(noisy)
                outputs = outputs.float()  # Convert to full precision for metrics
            
            for i in range(outputs.shape[0]):
                output_img = outputs[i].cpu().squeeze().numpy()
                clean_img = clean[i].cpu().squeeze().numpy()
                
                total_psnr += psnr(clean_img, output_img, data_range=1)
                total_ssim += ssim(clean_img, output_img, data_range=1)
    
    avg_psnr = total_psnr / len(loader.dataset)
    avg_ssim = total_ssim / len(loader.dataset)
    
    wandb.log({"psnr": avg_psnr, "ssim": avg_ssim})
    return avg_psnr, avg_ssim

# Main function
def main():
    # Transform
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
    ])
    
    # Load datasets
    train_noisy = "CBSD68-dataset/noisy35"
    train_clean = "CBSD68-dataset/original"
    test_noisy = "CBSD68-dataset/noisy35_test"
    test_clean = "CBSD68-dataset/original_test"
    
    train_dataset = CBSDDataset(train_noisy, train_clean, transform)
    test_dataset = CBSDDataset(test_noisy, test_clean, transform)
    
    # Data loaders with pinned memory
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True,
        pin_memory=True,
        num_workers=2
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config.batch_size, 
        shuffle=False,
        pin_memory=True,
        num_workers=2
    )
    
    # Model
    model = UNet().to(device)
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.lr)
    
    # Gradient scaler for AMP
    scaler = amp.GradScaler()
    
    # Log model and gradients
    wandb.watch(model, log="all", log_freq=100)
    
    # Training loop
    for epoch in range(1, config.epochs + 1):
        # Memory check
        check_memory()
        
        # Train
        train_loss = train(model, train_loader, criterion, optimizer, epoch, scaler)
        print(f'Epoch {epoch}, Loss: {train_loss:.4f}')
        
        # Evaluate
        if epoch % 5 == 0:
            psnr_val, ssim_val = evaluate(model, test_loader)
            print(f'Test PSNR: {psnr_val:.2f} dB, SSIM: {ssim_val:.4f}')
        
        # Clear cache periodically
        if epoch % 10 == 0:
            torch.cuda.empty_cache()
    
    # Save model
    torch.save(model.state_dict(), 'unet_denoiser_optimized.pth')
    wandb.save('unet_denoiser_optimized.pth')

if __name__ == '__main__':
    main()
