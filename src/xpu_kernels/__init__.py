"""GPU and NPU kernels with explicit device implementations."""
from .rms_norm import rms_norm
from .mhc_post_backward import mhc_post_backward
from .fused_quant_payload import fused_quant_payload
from .fused_send_slots import fused_send_slots
from .fused_owner_combine import fused_owner_combine

from .gemm_syrk import gemm_syrk
from .muon_gram_ns import muon_gram_ns
from .engram_mhc import engram_mhc
from .engram_mhc_backward import engram_mhc_backward

from .grouped_matmul_activation_quant import grouped_matmul_activation_quant

__all__ = ["rms_norm", "mhc_post_backward", "fused_quant_payload", "fused_send_slots", "fused_owner_combine",
           "gemm_syrk", "muon_gram_ns", "engram_mhc", "engram_mhc_backward", "grouped_matmul_activation_quant"]
