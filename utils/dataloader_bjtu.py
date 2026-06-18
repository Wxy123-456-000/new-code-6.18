"""
BJTU DataLoader        

     
    1.                /    
    2. Dataset      config   
    3. train: shuffle=True, drop_last=False
    4. val/test: shuffle=False, drop_last=False
"""

import numpy as np
import random
import torch
from torch.utils.data import DataLoader

from code.utils.dataset_bjtu import BJTUDataset


def seed_worker(worker_id):
    """DataLoader worker                 """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataloaders_bjtu(root_dir="data/raw/bjtu", batch_size=None, config=None, seed=42):
    """
       BJTU   train/val/test DataLoader 

    Args:
        root_dir:      
        batch_size:         config   
        config: BJTUConfig   
        seed:     

    Returns:
        train_loader, val_loader, test_loader
    """
    if config is None:
        from code.utils.config_bjtu import BJTUConfig
        config = BJTUConfig()

    batch_size = batch_size or getattr(config, "BATCH_SIZE", 64)
    num_workers = getattr(config, "NUM_WORKERS", 4)
    pin_memory = getattr(config, "PIN_MEMORY", True)

    print("\n" + "=" * 70)
    print("[!]    BJTU        (    )")
    print("=" * 70)

    # ---------------------------------------------------------------
    # Step 1:     train Dataset          
    # ---------------------------------------------------------------
    train_ds = BJTUDataset(
        root_dir=root_dir,
        split="train",
        config=config,
        seed=seed,
        norm_stats=None,          # train    norm_stats           compute    
    )

    #         
    print("[!]               ...")
    records = train_ds._scan_files()
    norm_stats = train_ds.compute_norm_stats(records)

    #        train_ds
    train_ds.norm_stats = norm_stats

    print(f"     : mean={norm_stats['mean_vib']}, std={norm_stats['std_vib']}")
    print(f"     : mean={norm_stats['mean_cur']}, std={norm_stats['std_cur']}")

    #     config     evaluate    
    config.NORM_MEAN_VIB = norm_stats["mean_vib"]
    config.NORM_STD_VIB = norm_stats["std_vib"]
    config.NORM_MEAN_CUR = norm_stats["mean_cur"]
    config.NORM_STD_CUR = norm_stats["std_cur"]

    # ---------------------------------------------------------------
    # Step 2:    val   test Dataset         
    # ---------------------------------------------------------------
    val_ds = BJTUDataset(
        root_dir=root_dir,
        split="val",
        config=config,
        seed=seed,
        norm_stats=norm_stats,
    )

    test_ds = BJTUDataset(
        root_dir=root_dir,
        split="test",
        config=config,
        seed=seed,
        norm_stats=norm_stats,
    )

    # ---------------------------------------------------------------
    # Step 3:     
    # ---------------------------------------------------------------
    print("-" * 70)
    print(f"   Train    : {len(train_ds)}")
    print(f"   Val      : {len(val_ds)}")
    print(f"   Test     : {len(test_ds)}")
    print("=" * 70 + "\n")

    # ---------------------------------------------------------------
    # Step 4:      
    # ---------------------------------------------------------------
    #            train/val/test dataset          split    
    #       _build_dataset     _compute_split_boundaries    
    #           

    # ---------------------------------------------------------------
    # Step 5:    DataLoader
    # ---------------------------------------------------------------
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    return train_loader, val_loader, test_loader, norm_stats
