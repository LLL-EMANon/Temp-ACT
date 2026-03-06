import argparse
import math
import os
from datetime import datetime

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import RobotDataset
from loss_function import CVAELoss
from model import ACT
from utils import set_seed, split_indices


def train_one_epoch(model, loader, optimizer, loss_fn, device, grad_clip=1.0):
    model.train()
    total_loss = total_recon = total_kl = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for joints, actions, cams in pbar:
        joints = joints.to(device)  # [B, chunks, dof]
        actions = actions.to(device)  # [B, chunks, dof]
        cams = cams.to(device)  # [B, cam_num, C, H, W]

        optimizer.zero_grad(set_to_none=True)
        out, mu, logvar = model(joints, actions, cams)
        loss, recon, kl = loss_fn(out, actions, mu, logvar)
        loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        total_recon += recon.item()
        total_kl += kl.item()
        n_batches += 1
        pbar.set_postfix(
            loss=f"{total_loss / n_batches:.4f}",
            recon=f"{total_recon / n_batches:.4f}",
            kl=f"{total_kl / n_batches:.4f}"
        )

    return total_loss / n_batches, total_recon / n_batches, total_kl / n_batches


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc="Val  ", leave=False)
    for joints, actions, cams in pbar:
        joints = joints.to(device)  # [B, dof]
        actions = actions.to(device)  # [B, chunks, dof]
        cams = cams.to(device)  # [B, cam_num, C, H, W]

        out, mu, logvar = model(joints, actions, cams)
        loss, recon, kl = loss_fn(out, actions, mu, logvar)

        total_loss += recon.item()
        n_batches += 1
        pbar.set_postfix(recon=f"{total_loss / n_batches:.4f}")

    return total_loss / n_batches


def main():
    # --------------------------------------------------
    # Argparse
    parser = argparse.ArgumentParser()

    # General training params
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=3)
    parser.add_argument("--preload_ratio", type=float, default=0.3)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")

    # ACT params (must match your model)
    parser.add_argument("--chunk_size", type=int, default=500)
    parser.add_argument("--dof", type=int, default=48)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--d_latent", type=int, default=32)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--num_cam", type=int, default=1)
    parser.add_argument("--cam_names", type=str, nargs="+", default=["cam_high"])
    parser.add_argument("--input_channel", type=int, nargs='+', default=[3])
    parser.add_argument("--backbone_pretrained", action="store_true")
    parser.add_argument("--learnable_lowpass", action="store_true")
    parser.add_argument("--lowpass_init", type=float, default=0.25)
    parser.add_argument("--lowpass_sharpness", type=float, default=10.0)

    args = parser.parse_args()
    set_seed(args.seed)

    # --------------------------------------------------
    # Build datasets & loaders
    full_ds = RobotDataset(args.data_path, args.cam_names, chunk_size=args.chunk_size, preload_ratio=args.preload_ratio)
    train_idx, val_idx = split_indices(len(full_ds), val_ratio=0.05, seed=args.seed)
    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False
    )

    # --------------------------------------------------
    # Build model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    act = ACT(
        dof=args.dof,
        d_model=args.d_model,
        d_latent=args.d_latent,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_chunks=args.chunk_size,
        num_cam=args.num_cam,
        input_channel=args.input_channel,
        backbone_pretrained=args.backbone_pretrained,
        learnable_lowpass=args.learnable_lowpass,
        lowpass_init=args.lowpass_init,
        lowpass_sharpness=args.lowpass_sharpness
    ).to(device)

    # --------------------------------------------------
    # Optimizer / Scheduler / Loss
    optimizer = torch.optim.AdamW(act.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = CVAELoss(beta=args.beta)

    # --------------------------------------------------
    # Load latest checkpoint if exists
    best_val = math.inf
    os.makedirs(args.save_dir, exist_ok=True)
    log_name = os.path.join(args.save_dir, f"train_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    with open(log_name, "w") as fp:
        fp.write("epoch,train_loss,train_recon,train_kl,val_recon,lr\n")

    # --------------------------------------------------
    # Train loop
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        tr_loss, tr_recon, tr_kl = train_one_epoch(act, train_loader, optimizer, loss_fn, device, grad_clip=1.0)
        val_recon = evaluate(act, val_loader, loss_fn, device)
        scheduler.step()

        lr_now = scheduler.get_last_lr()[0]
        print(f"[Epoch {epoch}] train: loss={tr_loss:.4f}, recon={tr_recon:.4f}, kl={tr_kl:.4f} | "
              f"val: recon={val_recon:.4f} | lr={lr_now:.2e}")

        # Save log line
        with open(log_name, "a") as fp:
            fp.write(
                f"{epoch},{tr_loss:.6f},{tr_recon:.6f},{tr_kl:.6f},{val_recon:.6f},{lr_now:.8f}\n")

        # Save latest
        latest_path = os.path.join(args.save_dir, "latest.pt")
        torch.save({
            "epoch": epoch,
            "model": act.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "args": vars(args),
            "val_loss": val_recon
        }, latest_path)

        # Save best
        if val_recon < best_val:
            best_val = val_recon
            best_path = os.path.join(args.save_dir, "best.pt")
            torch.save({
                "epoch": epoch,
                "model": act.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "args": vars(args),
                "val_loss": val_recon
            }, best_path)
            print(f"✅ Saved new best checkpoint: {best_path} (val_loss={best_val:.4f})")


if __name__ == "__main__":
    main()
