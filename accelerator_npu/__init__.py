"""FlossWare Intel NPU accelerator backend (accelerator contracts).

Repository: https://github.com/FlossWare/accelerator-npu
Contracts:  https://github.com/FlossWare/accelerator (docs/contracts.md)
Design:     thinkpad-p1-gen8 issue #30.
"""
from .backend import (NPU_PCI_ID, NpuConfig, OpenVinoNpuBackend,
                   load_npu_pipeline)
from .devices import DEFAULT_ACCEL_ROOT, DEFAULT_PCI_ROOT, NPU_PCI_IDS, \
    NpuDeviceProvider

__version__ = '0.1.0'

__all__ = ['OpenVinoNpuBackend', 'NpuConfig', 'NpuDeviceProvider',
           'NPU_PCI_ID', 'NPU_PCI_IDS', 'DEFAULT_PCI_ROOT', 'load_npu_pipeline',
           'DEFAULT_ACCEL_ROOT']
