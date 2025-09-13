import torch
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import argparse
from tqdm import tqdm
from pathlib import Path

from models.causalged import CausalGeD
from data.dataloader import create_dataloaders, load_demo_data
from utils.metrics import calculate_all_metrics


def train_epoch(model, dataloader, optimizer, device, epoch, writer=None):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} - Training")
    for batch_idx, batch in enumerate(pbar):
        # Move data to device
        st_data = batch['st_data'].squeeze(0).to(device)  # Remove batch dim from dataloader
        sc_data = batch['sc_data'].squeeze(0).to(device)
        
        # Forward pass
        optimizer.zero_grad()
        loss = model.get_training_loss(st_data.unsqueeze(0), sc_data.unsqueeze(0))
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Track loss
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({'loss': loss.item()})
        
        # Log to tensorboard
        if writer and batch_idx % 10 == 0:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar('Train/Loss', loss.item(), global_step)
    
    return total_loss / num_batches


def validate(model, dataloader, device, epoch, writer=None):
    """Validate the model."""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    all_pcc = []
    all_ssim = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"Epoch {epoch} - Validation")
        for batch in pbar:
            # Move data to device
            st_data = batch['st_data'].squeeze(0).to(device)
            sc_data = batch['sc_data'].squeeze(0).to(device)
            
            # Forward pass for loss
            loss = model.get_training_loss(st_data.unsqueeze(0), sc_data.unsqueeze(0))
            total_loss += loss.item()
            num_batches += 1
            
            # Generate predictions for metrics
            generated = model.generate(sc_data.unsqueeze(0))
            
            # Calculate metrics
            metrics = calculate_all_metrics(generated.squeeze(0), st_data)
            all_pcc.append(metrics['pcc'])
            all_ssim.append(metrics['ssim'])
            
            pbar.set_postfix({'loss': loss.item(), 'pcc': metrics['pcc']})
    
    avg_loss = total_loss / num_batches
    avg_pcc = np.mean(all_pcc)
    avg_ssim = np.mean(all_ssim)
    
    if writer:
        writer.add_scalar('Val/Loss', avg_loss, epoch)
        writer.add_scalar('Val/PCC', avg_pcc, epoch)
        writer.add_scalar('Val/SSIM', avg_ssim, epoch)
    
    return avg_loss, avg_pcc, avg_ssim


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    if args.use_demo_data:
        print("Using demo/synthetic data...")
        st_data, sc_data = load_demo_data(
            num_genes=args.num_genes,
            num_spots=args.num_spots,
            num_cells=args.num_cells
        )
    else:
        # Load real data (implement based on your data format)
        raise NotImplementedError("Please implement data loading for your specific dataset")
    
    # Create dataloaders
    dataloaders = create_dataloaders(
        st_data, sc_data,
        batch_genes=args.batch_genes,
        train_ratio=0.7,
        val_ratio=0.2
    )
    
    # Initialize model
    model = CausalGeD(
        num_st_spots=args.num_spots,
        num_sc_cells=args.num_cells,
        num_genes=args.batch_genes,  # Process genes in batches
        latent_dim=args.latent_dim,
        diffusion_timesteps=args.diffusion_steps,
        transformer_blocks=args.transformer_blocks,
        transformer_heads=args.transformer_heads,
        dropout=args.dropout,
        ar_decay_factor=args.ar_decay
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Initialize optimizer
    optimizer = model.configure_optimizers(lr=args.lr, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    
    # Tensorboard writer
    writer = SummaryWriter(output_dir / 'logs') if args.use_tensorboard else None
    
    # Training loop
    best_pcc = -1
    best_epoch = 0
    
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*50}")
        
        # Train
        train_loss = train_epoch(model, dataloaders['train'], optimizer, device, epoch, writer)
        print(f"Training Loss: {train_loss:.4f}")
        
        # Validate
        val_loss, val_pcc, val_ssim = validate(model, dataloaders['val'], device, epoch, writer)
        print(f"Validation Loss: {val_loss:.4f}, PCC: {val_pcc:.4f}, SSIM: {val_ssim:.4f}")
        
        # Update learning rate
        scheduler.step()
        
        # Save best model
        if val_pcc > best_pcc:
            best_pcc = val_pcc
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_pcc': val_pcc,
                'val_loss': val_loss,
            }, output_dir / 'best_model.pt')
            print(f"Saved best model with PCC: {val_pcc:.4f}")
        
        # Save checkpoint
        if epoch % args.save_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, output_dir / f'checkpoint_epoch_{epoch}.pt')
    
    print(f"\nTraining completed! Best PCC: {best_pcc:.4f} at epoch {best_epoch}")
    
    if writer:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CausalGeD model")
    
    # Data arguments
    parser.add_argument('--use_demo_data', action='store_true', help='Use synthetic demo data')
    parser.add_argument('--num_genes', type=int, default=100, help='Number of genes (for demo data)')
    parser.add_argument('--num_spots', type=int, default=500, help='Number of ST spots')
    parser.add_argument('--num_cells', type=int, default=1000, help='Number of scRNA-seq cells')
    parser.add_argument('--batch_genes', type=int, default=32, help='Number of genes per batch')
    
    # Model arguments
    parser.add_argument('--latent_dim', type=int, default=256, help='Latent dimension')
    parser.add_argument('--diffusion_steps', type=int, default=1000, help='Number of diffusion steps')
    parser.add_argument('--transformer_blocks', type=int, default=3, help='Number of transformer blocks')
    parser.add_argument('--transformer_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--ar_decay', type=float, default=0.8, help='AR step decay factor')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--save_every', type=int, default=10, help='Save checkpoint every N epochs')
    
    # Other arguments
    parser.add_argument('--output_dir', type=str, default='output', help='Output directory')
    parser.add_argument('--use_tensorboard', action='store_true', help='Use tensorboard logging')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    main(args)