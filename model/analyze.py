import os
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


# ============================================================
# Robust project-root import
# ============================================================
def _add_project_root_to_sys_path() -> None:
    """
    稳健地把项目根目录加入 sys.path。
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))

    candidate_dirs = [
        current_dir,
        os.path.abspath(os.path.join(current_dir, "..")),
        os.path.abspath(os.path.join(current_dir, "../..")),
        os.getcwd(),
    ]

    for path in candidate_dirs:
        if os.path.isdir(os.path.join(path, "code")):
            if path not in sys.path:
                sys.path.insert(0, path)
            return

    fallback = os.path.abspath(os.path.join(current_dir, "../../"))
    if fallback not in sys.path:
        sys.path.insert(0, fallback)


_add_project_root_to_sys_path()

from code.utils.config import Config
from code.model.core_model import DualModalFaultDiagnosis
from code.utils.dataloader import get_dataloaders


class ModelAnalyzer:
    VALID_MODALITIES = {"both", "modality_1_only", "modality_2_only"}

    def __init__(self, model_path: str, config: Optional[Config] = None):
        self.config = config if config is not None else Config()
        self.active_modalities = getattr(self.config, "ACTIVE_MODALITIES", "both")
        if self.active_modalities not in self.VALID_MODALITIES:
            raise ValueError(f"ACTIVE_MODALITIES 必须是 {sorted(self.VALID_MODALITIES)}，但收到 {self.active_modalities}")

        self.device = torch.device(self.config.DEVICE if torch.cuda.is_available() else "cpu")
        self.model = DualModalFaultDiagnosis(config=self.config).to(self.device)
        self.load_model(model_path)

    def load_model(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ 找不到模型权重文件: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)

        if missing_keys:
            print("⚠️ 加载权重时存在 missing keys：", missing_keys)
        if unexpected_keys:
            print("⚠️ 加载权重时存在 unexpected keys：", unexpected_keys)

        self.model.eval()
        print(f"✅ 模型加载成功: {model_path}")

    def _prepare_batch(self, modality_1: Optional[torch.Tensor], modality_2: Optional[torch.Tensor]):
        if self.active_modalities == "both":
            return (
                modality_1.to(self.device, non_blocking=True) if modality_1 is not None else None,
                modality_2.to(self.device, non_blocking=True) if modality_2 is not None else None,
            )
        if self.active_modalities == "modality_1_only":
            return (
                modality_1.to(self.device, non_blocking=True) if modality_1 is not None else None,
                None,
            )
        if self.active_modalities == "modality_2_only":
            return (
                None,
                modality_2.to(self.device, non_blocking=True) if modality_2 is not None else None,
            )
        raise ValueError(f"未知 active_modalities={self.active_modalities}")

    def _register_hook_if_available(
        self,
        handles: List,
        module: Optional[nn.Module],
        name: str,
        feature_dim_index: int,
        feature_maps: Dict[str, List[np.ndarray]],
    ) -> None:
        if module is None or isinstance(module, nn.Identity):
            print(f"ℹ️ 跳过 hook: {name}（模块为 None 或 Identity）")
            return

        feature_maps.setdefault(name, [])

        def hook_fn(_, __, output):
            if output is None:
                return
            if isinstance(output, tuple):
                output = output[0]
            if not torch.is_tensor(output):
                return
            map_data = output.detach().cpu().numpy()
            if map_data.ndim < 2:
                return

            real_feature_dim = feature_dim_index if feature_dim_index >= 0 else map_data.ndim + feature_dim_index
            if real_feature_dim < 0 or real_feature_dim >= map_data.ndim:
                raise ValueError(f"{name} feature_dim_index={feature_dim_index} 不合法, shape={map_data.shape}")

            axes_to_reduce = tuple(i for i in range(map_data.ndim) if i != 0 and i != real_feature_dim)
            std_values = np.std(map_data, axis=axes_to_reduce) if axes_to_reduce else np.std(map_data, axis=0)
            feature_maps[name].append(std_values)

        handles.append(module.register_forward_hook(hook_fn))
        print(f"✅ 已注册 hook: {name}")

    def analyze_feature_importance(self, dataloader) -> Dict[str, np.ndarray]:
        feature_maps: Dict[str, List[np.ndarray]] = {}
        handles = []

        mod1_name = getattr(self.config, "MODALITY_1_NAME", "Modality_1")
        mod2_name = getattr(self.config, "MODALITY_2_NAME", "Modality_2")

        # 注册 hook
        if self.active_modalities in {"both", "modality_1_only"}:
            self._register_hook_if_available(handles, getattr(self.model.feature_extractor, "cnn_mod1", None), f"1_{mod1_name}_CNN_Features", 1, feature_maps)
        if self.active_modalities in {"both", "modality_2_only"}:
            self._register_hook_if_available(handles, getattr(self.model.feature_extractor, "cnn_mod2", None), f"1_{mod2_name}_CNN_Features", 1, feature_maps)
        if self.active_modalities == "both":
            self._register_hook_if_available(handles, getattr(self.model, "cross_attention", None), "2_CrossModal_Attention_Fused", -1, feature_maps)
        self._register_hook_if_available(handles, getattr(self.model, "bimamba", None), "3_BiMamba_Temporal_Features", -1, feature_maps)

        if not handles:
            raise RuntimeError("没有成功注册任何 hook，请检查模型和配置")

        print("🔄 全量测试集上提取特征响应...")

        try:
            with torch.no_grad():
                for batch in dataloader:
                    if len(batch) == 3:
                        modality_1, modality_2, _ = batch
                    elif len(batch) == 4:
                        # 跨工况 dataloader 会额外返回 domain_label，这里做特征响应分析时忽略即可。
                        modality_1, modality_2, _, _ = batch
                    else:
                        raise ValueError(
                            "每个 batch 必须返回 (modality_1, modality_2, labels) "
                            "或 (modality_1, modality_2, labels, domain_labels)，"
                            f"但收到长度: {len(batch)}"
                        )
                    modality_1, modality_2 = self._prepare_batch(modality_1, modality_2)
                    _ = self.model(modality_1, modality_2)
        finally:
            for handle in handles:
                handle.remove()

        final_importance: Dict[str, np.ndarray] = {}
        for name, std_list in feature_maps.items():
            if std_list:
                try:
                    final_importance[name] = np.mean(np.concatenate(std_list, axis=0), axis=0)
                except ValueError:
                    final_importance[name] = np.mean(std_list, axis=0)
            else:
                print(f"⚠️ {name} 没有收集到特征，已跳过。")

        if not final_importance:
            raise RuntimeError("hook 已注册，但未收集到任何特征")

        return final_importance


def main() -> None:
    print("=" * 60)
    print("🛠️ 启动模型特征重要性分析 Feature Audit")
    print("=" * 60)

    config = Config()
    data_dir = getattr(config, "DATA_DIR", "data/raw/paderborn")
    model_path = os.path.join(getattr(config, "CHECKPOINT_DIR", "checkpoints"), "best_pu_paper_protocol.pth")

    try:
        _, _, test_loader = get_dataloaders(config=config, root_dir=data_dir)
        analyzer = ModelAnalyzer(model_path, config=config)
        importance = analyzer.analyze_feature_importance(test_loader)

        print("\n📊 === 各网络层特征响应活跃度 Mean Std ===")
        for name in sorted(importance.keys()):
            print(f" 📍 [{name}]: {np.mean(importance[name]):.4f}")

    except FileNotFoundError as e:
        print(f"[!] 文件错误: {e}")
    except RuntimeError as e:
        print(f"[!] 运行错误: {e}")
    except ValueError as e:
        print(f"[!] 值错误: {e}")
    except Exception as e:
        print(f"[!] 未知错误: {e}")


if __name__ == "__main__":
    main()