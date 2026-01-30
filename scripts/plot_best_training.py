"""Plot training history and highlight the best epoch (by validation R^2).

Usage:
    python scripts/plot_best_training.py

Outputs:
    - results/best_loss.png
    - results/best_r2.png
    - results/best_epoch.json (metadata)
"""
import json
import os
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(history_path='results/training_history.json', out_dir='results'):
    os.makedirs(out_dir, exist_ok=True)
    with open(history_path, 'r', encoding='utf-8') as f:
        data = json.load(f)['history']

    train_loss = np.array(data['train_loss'])
    val_loss = np.array(data['val_loss'])
    train_r2 = np.array(data['train_r2'])
    val_r2 = np.array(data['val_r2'])

    # Choose best epoch by highest validation R^2 (tie-breaker: lowest val_loss)
    best_idx = int(np.argmax(val_r2))
    # If multiple epochs share same max r2, choose the one with smallest val_loss among them
    max_r2 = val_r2[best_idx]
    candidates = np.where(np.isclose(val_r2, max_r2))[0]
    if len(candidates) > 1:
        best_idx = int(candidates[np.argmin(val_loss[candidates])])

    best_epoch = best_idx + 1
    best_meta = {
        'best_epoch': best_epoch,
        'best_val_r2': float(val_r2[best_idx]),
        'best_val_loss': float(val_loss[best_idx])
    }

    epochs = np.arange(1, len(train_loss) + 1)

    # Loss plot
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_loss, label='train_loss')
    plt.plot(epochs, val_loss, label='val_loss')
    plt.axvline(best_epoch, color='k', linestyle='--', label=f'best epoch={best_epoch}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.tight_layout()
    loss_out = os.path.join(out_dir, 'best_loss.png')
    plt.savefig(loss_out)
    plt.close()

    # R2 plot
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_r2, label='train_r2')
    plt.plot(epochs, val_r2, label='val_r2')
    plt.axvline(best_epoch, color='k', linestyle='--', label=f'best epoch={best_epoch}')
    plt.xlabel('Epoch')
    plt.ylabel('R^2')
    plt.title('Training and Validation R^2')
    plt.legend()
    plt.tight_layout()
    r2_out = os.path.join(out_dir, 'best_r2.png')
    plt.savefig(r2_out)
    plt.close()

    # Save metadata
    meta_out = os.path.join(out_dir, 'best_epoch.json')
    with open(meta_out, 'w', encoding='utf-8') as f:
        json.dump(best_meta, f, indent=2)

    print('Saved:', loss_out)
    print('Saved:', r2_out)
    print('Saved:', meta_out)
    print('Best epoch:', best_meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--history', default='results/training_history.json')
    parser.add_argument('--out', default='results')
    args = parser.parse_args()
    main(args.history, args.out)
