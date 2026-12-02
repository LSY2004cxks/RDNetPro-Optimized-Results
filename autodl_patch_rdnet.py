#!/usr/bin/env python3
import os
import shutil
import subprocess
import sys

ROOT = "/root/autodl-tmp/XReflection"
PIP = "/root/miniconda3/bin/pip"

def backup(path):
    bak = path + ".bak"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)

def replace_once(path, old, new, label):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if new in text and old not in text:
        print("ALREADY %s" % label)
        return
    if old not in text:
        raise SystemExit("PATCH_FAIL missing original text: %s" % label)
    backup(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.replace(old, new, 1))
    print("PATCHED %s" % label)

def main():
    print("=== install timm ===")
    r = subprocess.run([
        PIP, "install", "--no-cache-dir", "timm==0.9.16",
        "-i", "https://pypi.tuna.tsinghua.edu.cn/simple",
    ])
    if r.returncode != 0:
        raise SystemExit("PIP_FAIL timm")

    rdnet_arch = os.path.join(ROOT, "xreflection/archs/rdnet_arch.py")
    replace_once(
        rdnet_arch,
        "from timm.models.layers import trunc_normal_",
        "try:\n    from timm.models.layers import trunc_normal_\nexcept ImportError:\n    from timm.layers import trunc_normal_",
        "timm trunc_normal import",
    )
    replace_once(
        rdnet_arch,
        "self.baseball = build_focalnet('focalnet_L_384_22k_fl4')",
        "self.baseball = build_focalnet('focalnet_L_384_22k_fl4', use_checkpoint=True)",
        "focalnet use_checkpoint",
    )

    vgg_path = os.path.join(ROOT, "xreflection/archs/vgg_arch.py")
    replace_once(
        vgg_path,
        "            vgg_net = getattr(vgg, vgg_type)(pretrained=False)\n",
        "            vgg_net = getattr(vgg, vgg_type)(weights=None)\n",
        "vgg local weights=None",
    )
    replace_once(
        vgg_path,
        "            vgg_net = getattr(vgg, vgg_type)(pretrained=True)\n",
        "            weights_enum = getattr(vgg, f\"{vgg_type.upper()}_Weights\", None)\n"
        "            weights = getattr(weights_enum, \"IMAGENET1K_V1\", \"DEFAULT\") if weights_enum is not None else \"DEFAULT\"\n"
        "            vgg_net = getattr(vgg, vgg_type)(weights=weights)\n",
        "vgg torchvision weights",
    )

    train_py = os.path.join(ROOT, "xreflection/tools/train.py")
    old_ckpt = """    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(config['path']['experiments_root'], config['name'], 'checkpoints'),
        filename='{epoch}-{step}-{' + monitor + ':.4f}',
        monitor=monitor,
        mode=mode,
        save_top_k=save_top_k,
        save_last=True,
        save_on_train_epoch_end=False,
        verbose=True
    )"""
    new_ckpt = """    ckpt_kwargs = dict(
        dirpath=os.path.join(config['path']['experiments_root'], config['name'], 'checkpoints'),
        filename='{epoch}-{step}-{' + monitor + ':.4f}',
        monitor=monitor,
        mode=mode,
        save_top_k=save_top_k,
        save_last=True,
        save_on_train_epoch_end=False,
        verbose=True,
    )
    every_n = checkpoint_config.get('every_n_train_steps', 500)
    if every_n:
        ckpt_kwargs['every_n_train_steps'] = every_n
    checkpoint_callback = ModelCheckpoint(**ckpt_kwargs)"""
    replace_once(train_py, old_ckpt, new_ckpt, "ModelCheckpoint every_n_train_steps")

    os.makedirs("/root/autodl-tmp/XReflection/experiments/pretrained_models", exist_ok=True)
    os.makedirs("/root/autodl-tmp/experiments/train_sirs_rdnet", exist_ok=True)
    print("SETUP_PATCHES_OK")

if __name__ == "__main__":
    main()
