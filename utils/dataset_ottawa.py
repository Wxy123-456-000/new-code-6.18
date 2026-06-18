"""
Ottawa Dataset          10          

     
    1.   (class_id, bearing_id)           5       
    2.    .mat                             
    3. __getitem__                index_map   
    4.                /    

     
    .mat      5     (420000, 5)
      0   =      1   =   
"""

import os
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


class OttawaDataset(Dataset):
    """
    Ottawa (UORED-VAFCLS)             

         
        Train 5.4 s   Dead 0.5 s   Val 1.8 s   Dead 0.5 s   Test 1.8 s
          10        60/20/20       

    Args:
        root_dir:          1_Healthy/, 2_Inner_Race_Faults/      
        split: 'train' | 'val' | 'test'
        config: OttawaConfig                
        seed:     
        norm_stats:           dict    mean_vib, std_vib, mean_acu, std_acu
    """

    VALID_SPLITS = {"train", "val", "test"}

    def __init__(self, root_dir, split="train", config=None, seed=42, norm_stats=None):
        super().__init__()

        if split not in self.VALID_SPLITS:
            raise ValueError(f"split     {sorted(self.VALID_SPLITS)}      : {split}")

        if config is None:
            raise ValueError("OttawaDataset        config    ")

        self.config = config
        self.root_dir = os.path.abspath(root_dir)
        self.split = str(split)
        self.seed = int(seed)

        #     
        self.seq_len = int(self.config.SEQUENCE_LENGTH)
        self.sample_rate = int(self.config.SAMPLE_RATE)

        #        
        self.num_classes = int(self.config.NUM_CLASSES)
        self.class_files = dict(self.config.CLASS_FILES)
        self.class_map = dict(self.config.DATASET_CLASS_MAP)
        self.bearing_map = dict(self.config.FILE_BEARING_MAP)
        self.class_subdirs = dict(self.config.CLASS_SUBDIRS)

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
               .mat         [(class_id, bearing_name, file_path)] 
        """
        records = []

        for class_id, file_names in self.class_files.items():
            subdir = self.class_subdirs.get(class_id, "")
            class_dir = os.path.join(self.root_dir, subdir)

            if not os.path.isdir(class_dir):
                print(f"  [WARN]        : {class_dir}")
                continue

            for fname_base in file_names:
                fname = fname_base + ".mat"
                fpath = os.path.join(class_dir, fname)
                if os.path.isfile(fpath):
                    bearing_name = self.bearing_map.get(fname_base, fname_base)
                    records.append((class_id, bearing_name, fpath))
                else:
                    print(f"  [WARN]      : {fpath}")

        return records

    # ================================================================
    #     
    # ================================================================

    def _read_mat(self, file_path):
        """
           .mat       (vib_signal, acu_signal) 

        vib_signal: (1, L)     0    
        acu_signal: (1, L)     1    
        """
        mat_data = sio.loadmat(file_path)
        data_keys = [k for k in mat_data.keys() if not k.startswith("__")]
        if not data_keys:
            raise ValueError(f".mat          : {file_path}")

        data = mat_data[data_keys[0]]  # shape: (420000, 5)

        #         
        if data.shape[0] < data.shape[1]:
            data = data.T

        vib = data[:, 0:1].T.astype(np.float32)  # (1, L)
        acu = data[:, 1:2].T.astype(np.float32)  # (1, L)

        return vib, acu

    # ================================================================
    #       
    # ================================================================

    def _compute_split_boundaries(self, total_len):
        """
                  split           
        """
        sr = self.sample_rate
        train_end     = int(self.config.TRAIN_DURATION * sr)
        dead1_start   = int(self.config.DEAD_ZONE_1_START * sr)
        dead1_end     = int(self.config.DEAD_ZONE_1_END * sr)
        val_start     = int(self.config.VAL_DURATION_START * sr)
        val_end       = int(self.config.VAL_DURATION_END * sr)
        dead2_start   = int(self.config.DEAD_ZONE_2_START * sr)
        dead2_end     = int(self.config.DEAD_ZONE_2_END * sr)
        test_start    = int(self.config.TEST_DURATION_START * sr)
        test_end      = int(self.config.TEST_DURATION_END * sr)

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
        stride = SEQUENCE_LENGTH     
        """
        if seg_end - seg_start < self.seq_len:
            return np.array([], dtype=np.int64)

        starts = np.arange(seg_start, seg_end - self.seq_len + 1, self.seq_len, dtype=np.int64)
        return starts

    def _uniform_select(self, candidates, target_count):
        """
                     target_count   
        """
        n = len(candidates)
        if n == 0:
            return np.array([], dtype=np.int64)

        if n <= target_count:
            return candidates.copy()

        indices = np.linspace(0, n - 1, target_count, dtype=int)
        return candidates[indices]

    # ================================================================
    #                     
    # ================================================================

    def compute_norm_stats(self, records):
        """
                                     
        """
        sum_vib = 0.0
        sum_sq_vib = 0.0
        sum_acu = 0.0
        sum_sq_acu = 0.0
        total_points = 0

        for class_id, bearing_name, fpath in records:
            try:
                vib, acu = self._read_mat(fpath)
            except Exception:
                continue

            boundaries = self._compute_split_boundaries(vib.shape[1])
            t_start, t_end = boundaries["train"]

            vib_train = vib[0, t_start:t_end]
            acu_train = acu[0, t_start:t_end]

            sum_vib += vib_train.sum()
            sum_sq_vib += (vib_train ** 2).sum()
            sum_acu += acu_train.sum()
            sum_sq_acu += (acu_train ** 2).sum()
            total_points += vib_train.shape[0]

        if total_points == 0:
            return {
                "mean_vib": np.array([0.0], dtype=np.float32),
                "std_vib": np.array([1.0], dtype=np.float32),
                "mean_acu": np.array([0.0], dtype=np.float32),
                "std_acu": np.array([1.0], dtype=np.float32),
            }

        mean_vib_val = sum_vib / total_points
        std_vib_val = np.sqrt(max(sum_sq_vib / total_points - mean_vib_val ** 2, 1e-8))

        mean_acu_val = sum_acu / total_points
        std_acu_val = np.sqrt(max(sum_sq_acu / total_points - mean_acu_val ** 2, 1e-8))

        return {
            "mean_vib": np.array([mean_vib_val], dtype=np.float32),
            "std_vib": np.array([std_vib_val], dtype=np.float32),
            "mean_acu": np.array([mean_acu_val], dtype=np.float32),
            "std_acu": np.array([std_acu_val], dtype=np.float32),
        }

    # ================================================================
    #         
    # ================================================================

    def _build_dataset(self):
        print(f"\n[!]    OttawaDataset [{self.split.upper()}  ] ...")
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
        bearing_counts = {}

        for class_id, bearing_name, fpath in records:
            try:
                vib, acu = self._read_mat(fpath)
            except Exception as e:
                print(f"  [WARN]     : {fpath},   : {e}")
                continue

            total_len = vib.shape[1]
            expected_len = int(self.config.RECORD_DURATION * self.sample_rate)

            if total_len < expected_len * 0.99:
                print(f"  [WARN]       : {fpath},   ={total_len},    {expected_len}")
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
                    "group_id": bearing_name,        #      (H_1, I_1, ...)
                    "file_path": fpath,
                    "split": self.split,
                    "start": int(start),
                    "end": int(end),
                })

            #   
            class_counts[class_id] = class_counts.get(class_id, 0) + len(selected_starts)
            bearing_counts[bearing_name] = bearing_counts.get(bearing_name, 0) + len(selected_starts)

        #     
        print(f"\n   [!] [{self.split.upper()}  ]   :")
        print(f"   {'='*60}")

        expected_per_class = self.config.NUM_FILES_PER_CLASS * (
            self.config.TRAIN_SAMPLES_PER_RECORD if self.split == "train"
            else self.config.VAL_SAMPLES_PER_RECORD if self.split == "val"
            else self.config.TEST_SAMPLES_PER_RECORD
        )

        total_expected = expected_per_class * self.num_classes

        for class_id in range(self.num_classes):
            cnt = class_counts.get(class_id, 0)
            status = "[OK]" if cnt == expected_per_class else "[WARN]"
            print(f"   {status}    {class_id} ({self.config.CLASS_NAMES.get(class_id, '?')}): "
                  f"{cnt}    (   {expected_per_class})")

        print(f"   {'='*60}")
        print(f"     : {len(self.index_map)}   {self.split}    (   {total_expected})")

        #         
        for bearing in sorted(bearing_counts.keys()):
            cnt = bearing_counts[bearing]
            expected_bearing = (
                self.config.TRAIN_SAMPLES_PER_RECORD if self.split == "train"
                else self.config.VAL_SAMPLES_PER_RECORD if self.split == "val"
                else self.config.TEST_SAMPLES_PER_RECORD
            )
            status = "[OK]" if cnt == expected_bearing else "[WARN]"
            print(f"     {status} {bearing}: {cnt} (   {expected_bearing})")

        print()

    # ================================================================
    #     
    # ================================================================

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        """
                              

          :
            vib_tensor: (1, seq_len)
            acu_tensor: (1, seq_len)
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
                vib, acu = self._read_mat(fpath)
                self._signal_cache[fpath] = (vib, acu)
            except Exception as e:
                raise RuntimeError(f"      : {fpath},   : {e}")

        vib, acu = self._signal_cache[fpath]

        #     
        vib_crop = vib[:, start:end].copy()
        acu_crop = acu[:, start:end].copy()

        #             
        if self.norm_stats is not None:
            mean_vib = self.norm_stats["mean_vib"].reshape(-1, 1)
            std_vib = self.norm_stats["std_vib"].reshape(-1, 1)
            mean_acu = self.norm_stats["mean_acu"].reshape(-1, 1)
            std_acu = self.norm_stats["std_acu"].reshape(-1, 1)
            vib_crop = (vib_crop - mean_vib) / std_vib
            acu_crop = (acu_crop - mean_acu) / std_acu

        vib_tensor = torch.from_numpy(vib_crop).float()
        acu_tensor = torch.from_numpy(acu_crop).float()
        label_tensor = torch.tensor(class_id).long()

        return vib_tensor, acu_tensor, label_tensor

    # ================================================================
    #     
    # ================================================================

    def verify_no_overlap(self):
        """
           train/val/test                  
        """
        from collections import defaultdict

        result = {
            "passed": True,
            "issues": [],
            "total_windows": len(self.index_map),
        }

        file_windows = defaultdict(list)
        for entry in self.index_map:
            file_windows[entry["file_path"]].append(entry)

        for fpath, windows in file_windows.items():
            sr = self.sample_rate
            dead1 = (int(5.4 * sr), int(5.9 * sr))
            dead2 = (int(7.7 * sr), int(8.2 * sr))

            for w in windows:
                s, e = w["start"], w["end"]
                if s < dead1[1] and e > dead1[0]:
                    result["issues"].append(
                        f"   ({s}, {e})    Dead Zone 1,   : {os.path.basename(fpath)}"
                    )
                    result["passed"] = False
                if s < dead2[1] and e > dead2[0]:
                    result["issues"].append(
                        f"   ({s}, {e})    Dead Zone 2,   : {os.path.basename(fpath)}"
                    )
                    result["passed"] = False

        return result
