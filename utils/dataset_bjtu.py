"""
BJTU Dataset          10          

     
    1.   (class_id, condition_name)                
    2. CSV       CH1-CH3   CH7-CH9
    3.   10                             
    4. __getitem__                index_map   
    5.                /    
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class BJTUDataset(Dataset):
    """
    BJTU           

         
        Train 5.4 s   Dead 0.5 s   Val 1.8 s   Dead 0.5 s   Test 1.8 s
          10        60/20/20       

    Args:
        root_dir:      
        split: 'train' | 'val' | 'test'
        config: BJTUConfig                
        seed:     
        norm_stats:           dict    mean_vib, std_vib, mean_cur, std_cur
    """

    VALID_SPLITS = {"train", "val", "test"}

    def __init__(self, root_dir, split="train", config=None, seed=42, norm_stats=None):
        super().__init__()

        if split not in self.VALID_SPLITS:
            raise ValueError(f"split     {sorted(self.VALID_SPLITS)}      : {split}")

        if config is None:
            raise ValueError("BJTUDataset        config    ")

        self.config = config
        self.root_dir = os.path.abspath(root_dir)
        self.split = str(split)
        self.seed = int(seed)

        #     
        self.seq_len = int(self.config.SEQUENCE_LENGTH)
        self.sample_rate = int(self.config.SAMPLE_RATE)

        #     
        self.vib_cols = list(self.config.VIB_CHANNEL_NAMES)   # ["CH1", "CH2", "CH3"]
        self.cur_cols = list(self.config.CUR_CHANNEL_NAMES)   # ["CH7", "CH8", "CH9"]

        #      
        self.num_classes = int(self.config.NUM_CLASSES)
        self.class_map = dict(self.config.DATASET_CLASS_MAP)
        self.domain_conditions = list(self.config.DOMAIN_CONDITIONS)

        #       
        self.norm_stats = norm_stats

        #         
        self.index_map = []

        #      
        self._build_dataset()

    # ================================================================
    #     
    # ================================================================

    def _scan_files(self):
        """
               CSV         [(class_id, condition_name, file_path)] 

        BJTU      
            root_dir/
                M0_G0_LA0_RA0/
                    Sample_1/  data_motor_...csv
                    Sample_2/  data_motor_...csv
                    ...
                M1_G0_LA0_RA0/
                    ...
        """
        records = []

        for class_name, class_id in self.class_map.items():
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.isdir(class_dir):
                print(f"  [WARN]        : {class_dir}")
                continue

            for condition in self.domain_conditions:
                cond_dir = os.path.join(class_dir, condition)
                if not os.path.isdir(cond_dir):
                    print(f"  [WARN]        : {cond_dir}")
                    continue

                #    condition         CSV
                for fname in sorted(os.listdir(cond_dir)):
                    if not fname.endswith(".csv"):
                        continue
                    if "data_motor_" not in fname:
                        continue
                    fpath = os.path.join(cond_dir, fname)
                    records.append((class_id, condition, fpath))

        return records

    # ================================================================
    #     
    # ================================================================

    def _read_csv(self, file_path):
        """
              CSV    (vib_signal, cur_signal) 

        vib_signal: (3, L)   CH1, CH2, CH3
        cur_signal: (3, L)   CH7, CH8, CH9
        """
        df = pd.read_csv(file_path)

        #              
        vib_data = df[self.vib_cols].values.astype(np.float32).T   # (3, L)
        cur_data = df[self.cur_cols].values.astype(np.float32).T   # (3, L)

        return vib_data, cur_data

    # ================================================================
    #       
    # ================================================================

    def _compute_split_boundaries(self, total_len):
        """
                  split           

           dict:
            train: (start, end)
            dead1: (start, end)
            val:   (start, end)
            dead2: (start, end)
            test:  (start, end)
        """
        sr = self.sample_rate
        train_end     = int(self.config.TRAIN_DURATION * sr)          # 5.4s
        dead1_start   = int(self.config.DEAD_ZONE_1_START * sr)       # 5.4s
        dead1_end     = int(self.config.DEAD_ZONE_1_END * sr)         # 5.9s
        val_start     = int(self.config.VAL_DURATION_START * sr)      # 5.9s
        val_end       = int(self.config.VAL_DURATION_END * sr)        # 7.7s
        dead2_start   = int(self.config.DEAD_ZONE_2_START * sr)       # 7.7s
        dead2_end     = int(self.config.DEAD_ZONE_2_END * sr)         # 8.2s
        test_start    = int(self.config.TEST_DURATION_START * sr)     # 8.2s
        test_end      = int(self.config.TEST_DURATION_END * sr)       # 10.0s

        #     
        test_end = min(test_end, total_len)

        return {
            "train":  (0, train_end),
            "dead1":  (dead1_start, dead1_end),
            "val":    (val_start, val_end),
            "dead2":  (dead2_start, dead2_end),
            "test":   (test_start, test_end),
        }

    # ================================================================
    #     
    # ================================================================

    def _generate_candidate_windows(self, seg_start, seg_end):
        """
          [seg_start, seg_end)                     

             
            start >= seg_start
            end <= seg_end
            stride = SEQUENCE_LENGTH     

          :
            starts: np.ndarray of start indices
        """
        if seg_end - seg_start < self.seq_len:
            return np.array([], dtype=np.int64)

        #   seg_start       seq_len    
        starts = np.arange(seg_start, seg_end - self.seq_len + 1, self.seq_len, dtype=np.int64)
        return starts

    def _uniform_select(self, candidates, target_count):
        """
                     target_count   

           np.linspace                       
        """
        n = len(candidates)
        if n == 0:
            return np.array([], dtype=np.int64)

        if n <= target_count:
            #                     
            return candidates.copy()

        indices = np.linspace(0, n - 1, target_count, dtype=int)
        return candidates[indices]

    # ================================================================
    #                     
    # ================================================================

    def compute_norm_stats(self, records):
        """
                                       
        """
        sum_vib = np.zeros(len(self.vib_cols), dtype=np.float64)
        sum_sq_vib = np.zeros(len(self.vib_cols), dtype=np.float64)
        sum_cur = np.zeros(len(self.cur_cols), dtype=np.float64)
        sum_sq_cur = np.zeros(len(self.cur_cols), dtype=np.float64)
        total_points = 0

        for class_id, condition, fpath in records:
            try:
                vib, cur = self._read_csv(fpath)
            except Exception:
                continue

            boundaries = self._compute_split_boundaries(vib.shape[1])
            t_start, t_end = boundaries["train"]

            #            
            vib_train = vib[:, t_start:t_end]
            cur_train = cur[:, t_start:t_end]

            sum_vib += vib_train.sum(axis=1)
            sum_sq_vib += (vib_train ** 2).sum(axis=1)
            sum_cur += cur_train.sum(axis=1)
            sum_sq_cur += (cur_train ** 2).sum(axis=1)
            total_points += vib_train.shape[1]

        if total_points == 0:
            return {
                "mean_vib": np.zeros(len(self.vib_cols), dtype=np.float32),
                "std_vib": np.ones(len(self.vib_cols), dtype=np.float32),
                "mean_cur": np.zeros(len(self.cur_cols), dtype=np.float32),
                "std_cur": np.ones(len(self.cur_cols), dtype=np.float32),
            }

        mean_vib = (sum_vib / total_points).astype(np.float32)
        std_vib = np.sqrt(
            np.maximum(sum_sq_vib / total_points - mean_vib ** 2, 1e-8)
        ).astype(np.float32)

        mean_cur = (sum_cur / total_points).astype(np.float32)
        std_cur = np.sqrt(
            np.maximum(sum_sq_cur / total_points - mean_cur ** 2, 1e-8)
        ).astype(np.float32)

        return {
            "mean_vib": mean_vib,
            "std_vib": std_vib,
            "mean_cur": mean_cur,
            "std_cur": std_cur,
        }

    # ================================================================
    #         
    # ================================================================

    def _build_dataset(self):
        print(f"\n[!]    BJTUDataset [{self.split.upper()}  ] ...")
        print(f"     : Train 5.4s | Dead 0.5s | Val 1.8s | Dead 0.5s | Test 1.8s")
        print(f"       : {self.seq_len} |    : {self.sample_rate} Hz")

        records = self._scan_files()
        print(f"       {len(records)}      ")

        if len(records) == 0:
            raise RuntimeError(f"              root_dir: {self.root_dir}")

        #         
        records.sort(key=lambda x: (x[0], x[1]))

        #     
        class_counts = {}
        condition_counts = {}

        for class_id, condition, fpath in records:
            try:
                vib, cur = self._read_csv(fpath)
            except Exception as e:
                print(f"  [WARN]     : {fpath},   : {e}")
                continue

            total_len = vib.shape[1]
            expected_len = int(self.config.RECORD_DURATION * self.sample_rate)

            if total_len < expected_len * 0.99:
                print(f"  [WARN]       : {fpath},   ={total_len},    {expected_len}")
                continue

            #      
            if vib.shape[0] != len(self.vib_cols):
                print(f"  [WARN]        : {fpath}, vib_channels={vib.shape[0]}")
                continue
            if cur.shape[0] != len(self.cur_cols):
                print(f"  [WARN]        : {fpath}, cur_channels={cur.shape[0]}")
                continue

            #       
            boundaries = self._compute_split_boundaries(total_len)

            #    split        
            if self.split == "train":
                seg_start, seg_end = boundaries["train"]
                target_count = self.config.TRAIN_SAMPLES_PER_RECORD
            elif self.split == "val":
                seg_start, seg_end = boundaries["val"]
                target_count = self.config.VAL_SAMPLES_PER_RECORD
            else:  # test
                seg_start, seg_end = boundaries["test"]
                target_count = self.config.TEST_SAMPLES_PER_RECORD

            #       
            candidates = self._generate_candidate_windows(seg_start, seg_end)

            #       
            selected_starts = self._uniform_select(candidates, target_count)

            #     index_map
            for start in selected_starts:
                end = start + self.seq_len
                self.index_map.append({
                    "class_id": class_id,
                    "group_id": condition,          #     (Sample_1 ~ Sample_9)
                    "file_path": fpath,
                    "split": self.split,
                    "start": int(start),
                    "end": int(end),
                })

            #   
            key = (class_id, condition)
            class_counts[class_id] = class_counts.get(class_id, 0) + len(selected_starts)
            condition_counts[condition] = condition_counts.get(condition, 0) + len(selected_starts)

        #     
        print(f"\n   [!] [{self.split.upper()}  ]   :")
        print(f"   {'='*60}")
        for class_id in range(self.num_classes):
            cnt = class_counts.get(class_id, 0)
            expected = len(self.domain_conditions) * (
                self.config.TRAIN_SAMPLES_PER_RECORD if self.split == "train"
                else self.config.VAL_SAMPLES_PER_RECORD if self.split == "val"
                else self.config.TEST_SAMPLES_PER_RECORD
            )
            status = "[OK]" if cnt == expected else "[WARN]"
            print(f"   {status}    {class_id} ({self.config.CLASS_NAMES.get(class_id, '?')}): {cnt}    (   {expected})")

        print(f"   {'='*60}")
        print(f"     : {len(self.index_map)}   {self.split}   ")
        print(f"       : {sorted(condition_counts.keys())}")
        print()

    # ================================================================
    #     
    # ================================================================

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        """
                              

          :
            vib_tensor: (C_vib, seq_len)
            cur_tensor: (C_cur, seq_len)
            label_tensor: scalar
        """
        entry = self.index_map[idx]
        class_id = entry["class_id"]
        start = entry["start"]
        end = entry["end"]
        fpath = entry["file_path"]

        #                      
        if not hasattr(self, '_signal_cache'):
            self._signal_cache = {}
        if fpath not in self._signal_cache:
            try:
                vib, cur = self._read_csv(fpath)
                self._signal_cache[fpath] = (vib, cur)
            except Exception as e:
                raise RuntimeError(f"      : {fpath},   : {e}")

        vib, cur = self._signal_cache[fpath]

        #     
        vib_crop = vib[:, start:end].copy()
        cur_crop = cur[:, start:end].copy()

        #             
        if self.norm_stats is not None:
            mean_vib = self.norm_stats["mean_vib"].reshape(-1, 1)
            std_vib = self.norm_stats["std_vib"].reshape(-1, 1)
            mean_cur = self.norm_stats["mean_cur"].reshape(-1, 1)
            std_cur = self.norm_stats["std_cur"].reshape(-1, 1)
            vib_crop = (vib_crop - mean_vib) / std_vib
            cur_crop = (cur_crop - mean_cur) / std_cur

        vib_tensor = torch.from_numpy(vib_crop).float()
        cur_tensor = torch.from_numpy(cur_crop).float()
        label_tensor = torch.tensor(class_id).long()

        return vib_tensor, cur_tensor, label_tensor

    # ================================================================
    #     
    # ================================================================

    def verify_no_overlap(self):
        """
           train/val/test                  
                 
        """
        result = {
            "passed": True,
            "issues": [],
            "total_windows": len(self.index_map),
        }

        #        
        from collections import defaultdict
        file_windows = defaultdict(list)
        for entry in self.index_map:
            file_windows[entry["file_path"]].append(entry)

        for fpath, windows in file_windows.items():
            #           
            sr = self.sample_rate
            dead1 = (int(5.4 * sr), int(5.9 * sr))
            dead2 = (int(7.7 * sr), int(8.2 * sr))

            for w in windows:
                s, e = w["start"], w["end"]
                #        dead1
                if s < dead1[1] and e > dead1[0]:
                    result["issues"].append(
                        f"   ({s}, {e})    Dead Zone 1 ({dead1[0]}, {dead1[1]}), "
                        f"  : {os.path.basename(fpath)}"
                    )
                    result["passed"] = False
                #        dead2
                if s < dead2[1] and e > dead2[0]:
                    result["issues"].append(
                        f"   ({s}, {e})    Dead Zone 2 ({dead2[0]}, {dead2[1]}), "
                        f"  : {os.path.basename(fpath)}"
                    )
                    result["passed"] = False

        return result
