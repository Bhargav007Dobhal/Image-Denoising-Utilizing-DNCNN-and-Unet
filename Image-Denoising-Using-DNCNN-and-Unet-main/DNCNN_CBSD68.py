# Import necessary libraries
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.transforms import ToTensor, Resize, Compose
from PIL import Image
import wandb
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt

# Define the DNCNN model
class DNCNN(nn.Module):
    def __init__(self, num_layers=17, num_features=64):
        super(DNCNN, self).__init__()
        layers = []
        layers.append(nn.Conv2d(3, num_features, kernel_size=3, padding=1))
        layers.append(nn.ReLU(inplace=True))

        for _ in range(num_layers - 2):
            layers.append(nn.Conv2d(num_features, num_features, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(num_features))
            layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Conv2d(num_features, 3, kernel_size=3, padding=1))
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        out = self.dncnn(x)
        return out

# Custom Dataset class with fixed image sizes
class DenoisingDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, transform=None, img_size=(256, 256)):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.transform = transform or Compose([
            Resize(img_size),
            ToTensor()
        ])
        self.image_files = [f for f in os.listdir(noisy_dir) if f.endswith('.png')]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        noisy_img_path = os.path.join(self.noisy_dir, self.image_files[idx])
        clean_img_path = os.path.join(self.clean_dir, self.image_files[idx])

        noisy_img = Image.open(noisy_img_path).convert('RGB')
        clean_img = Image.open(clean_img_path).convert('RGB')

        if self.transform:
            noisy_img = self.transform(noisy_img)
            clean_img = self.transform(clean_img)

        return noisy_img, clean_img

def check_gpu_memory():
    free, total = torch.cuda.mem_get_info()
    print(f"Free: {free/1024**2:.2f} MB | Total: {total/1024**2:.2f} MB")

# Training function
def train_model(config=None):
    # Initialize W&B
    with wandb.init(config=config):
        config = wandb.config

        # Create datasets with fixed image size
        train_dataset = DenoisingDataset(
            noisy_dir='CBSD68/noisy35',
            clean_dir='CBSD68/original_png',
            img_size=(256, 256)
        )

        # Split into train and validation
        train_size = int(0.8 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_dataset, val_dataset = random_split(
            train_dataset, [train_size, val_size]
        )

        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False
        )

        # Initialize model, loss, optimizer
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = DNCNN(
            num_layers=config.num_layers,
            num_features=config.num_features
        ).to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        scaler = torch.cuda.amp.GradScaler() #Grad scaler for mixed precision

        # Training loop
        for epoch in range(config.epochs):
            model.train()
            train_loss = 0.0

            accumulation_steps = 2  # Accumulate gradients over 2 batches
            optimizer.zero_grad()  # Zero gradients before starting accumulation

            for i, (noisy_imgs, clean_imgs) in enumerate(train_loader):
                check_gpu_memory() #check memory usage
                noisy_imgs = noisy_imgs.to(device)
                clean_imgs = clean_imgs.to(device)

                with torch.cuda.amp.autocast(device_type='cuda'): #Mixed precision
                    outputs = model(noisy_imgs)
                    loss = criterion(outputs, clean_imgs)
                    loss = loss / accumulation_steps  # Normalize loss for accumulation

                scaler.scale(loss).backward() #scaled backward pass

                if (i + 1) % accumulation_steps == 0:
                    scaler.step(optimizer) #Unscale and step the optimizer.
                    scaler.update()
                    optimizer.zero_grad()

                train_loss += (loss.item() * noisy_imgs.size(0) * accumulation_steps)  # change to get the total loss.

            # Handle the final partial batch, if it exists.
            if (i + 1) % accumulation_steps != 0:
                scaler.step(optimizer)
                scaler.update()

            train_loss = train_loss / len(train_loader.dataset)

            # Validation
            model.eval()
            val_loss = 0.0
            val_psnr = 0.0
            val_ssim = 0.0

            with torch.no_grad():
                for noisy_imgs, clean_imgs in val_loader:
                    noisy_imgs = noisy_imgs.to(device)
                    clean_imgs = clean_imgs.to(device)

                    outputs = model(noisy_imgs)
                    loss = criterion(outputs, clean_imgs)
                    val_loss += loss.item() * noisy_imgs.size(0)

                    # Calculate PSNR and SSIM
                    for i in range(outputs.shape[0]):
                        output_img = outputs[i].cpu().numpy().transpose(1, 2, 0)
                        clean_img = clean_imgs[i].cpu().numpy().transpose(1, 2, 0)

                        # Clip to valid range [0, 1]
                        output_img = np.clip(output_img, 0, 1)
                        clean_img = np.clip(clean_img, 0, 1)

                        val_psnr += psnr(clean_img, output_img, data_range=1)
                        val_ssim += ssim(
                            clean_img,
                            output_img,
                            data_range=1,
                            multichannel=True,
                            channel_axis=2
                        )

            val_loss = val_loss / len(val_loader.dataset)
            val_psnr = val_psnr / len(val_dataset)
            val_ssim = val_ssim / len(val_dataset)

            # Log metrics to W&B
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'val_psnr': val_psnr,
                'val_ssim': val_ssim
            })

            print(f'Epoch {epoch+1}/{config.epochs}')
            print(f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
            print(f'Val PSNR: {val_psnr:.2f} dB, Val SSIM: {val_ssim:.4f}')

        # Save model
        torch.save(model.state_dict(), 'dncnn_denoiser.pth')
        wandb.save('dncnn_denoiser.pth')

        # Create student info file
        with open('student_info.txt', 'w') as f:
            f.write(f"""W&B Dashboard Link: {wandb.run.get_url()}

Student Information:
Name: Amar Sharma
Email: m22ph208@iitj.ac.in
Mobile: 9306271410
CGPA: 9.13(M.Sc) and 9.27(Current Mtech)
Year of Study: 1st year Mtech
College: IIT Jodhpur
Branch: M.Sc-Mtech physiscs and Material Engineering dual degree
""")

        # Download the file
        from google.colab import files
        files.download('student_info.txt')

# Main function with fixed sweep config
def main():
    # Login to W&B
    wandb.login()

    # Define sweep configuration (fixed to use log_uniform_values)
    sweep_config = {
        'method': 'bayes',
        'metric': {
            'name': 'val_psnr',
            'goal': 'maximize'
        },
        'parameters': {
            'num_layers': {
                'values': [10, 12, 15]
            },
            'num_features': {
                'values': [32, 48, 64]
            },
            'batch_size': {
                'values': [4, 8, 16]
            },
            'learning_rate': {
                'distribution': 'log_uniform_values',
                'min': 1e-5,
                'max': 1e-3
            },
            'weight_decay': {
                'distribution': 'log_uniform_values',
                'min': 1e-6,
                'max': 1e-3
            },
            'epochs': {
                'value': 50
            }
        }
    }

    # Initialize sweep
    sweep_id = wandb.sweep(sweep_config, project='dncnn-denoising')

    # Run sweep
    wandb.agent(sweep_id, train_model, count=20)

if __name__ == '__main__':
    # Clean dataset directory if it exists
    if os.path.exists('CBSD68'):
        !rm -rf CBSD68

    # Download dataset
    !git clone https://github.com/clausmichele/CBSD68-dataset.git
    !mv CBSD68-dataset/CBSD68 ./
    !rm -rf CBSD68-dataset

    main()
