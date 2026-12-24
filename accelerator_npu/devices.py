"""Intel NPU device discovery and runtime readiness
(thinkpad-p1-gen8 issue #30).

The three facts, kept separate (accelerator contracts):

* **Discovery** -- the NPU is on the bus: PCI vendor 8086, device 7d1d on
  the ThinkPad P1 Gen 8.  Read from sysfs, no root required.
* **Readiness** -- the driver is bound and the accelerator character
  device exists (``/dev/accel/accelN``).  A bound driver without the accel
  node means the stack is half-configured: *not ready*, with the reason.
* **Execution** -- only a completed result's ``executed_on`` proves the
  NPU executed anything.  This provider never claims that.

Paths are injectable so tests run against fixture trees, not the host.
"""
from __future__ import annotations

import os

from accelerator import (DeviceInfo, DeviceKind, DeviceProvider,
                         DeviceReadiness)

#: Intel NPU PCI ids by platform (P1 Gen 8 / Core Ultra 7 265H is 7d1d).
NPU_PCI_IDS = frozenset({'7d1d'})

DEFAULT_PCI_ROOT = '/sys/bus/pci/devices'
DEFAULT_ACCEL_ROOT = '/dev/accel'


class NpuDeviceProvider(DeviceProvider):
    """sysfs-based NPU presence + readiness reporting."""

    def __init__(self, pci_root: str = DEFAULT_PCI_ROOT,
                 accel_root: str = DEFAULT_ACCEL_ROOT):
        self._pci_root = pci_root
        self._accel_root = accel_root

    def discover(self) -> list:
        found = self._find_npu()
        if found is None:
            return [DeviceInfo(kind=DeviceKind.NPU, present=False)]
        device_dir, address = found
        return [DeviceInfo(kind=DeviceKind.NPU, present=True,
                           pci_id=f'8086:{address}',
                           driver=self._driver_name(device_dir),
                           details={'sysfs_path': device_dir})]

    def readiness(self) -> list:
        found = self._find_npu()
        if found is None:
            return [DeviceReadiness(
                kind=DeviceKind.NPU, ready=False,
                reason=f'no Intel NPU PCI device found under '
                       f'{self._pci_root} (expected 8086:{"|".join(sorted(NPU_PCI_IDS))})')]
        device_dir, _address = found
        driver = self._driver_name(device_dir)
        if driver is None:
            return [DeviceReadiness(
                kind=DeviceKind.NPU, ready=False,
                reason='NPU present but no driver bound (expected the '
                       'intel-npu driver; see docs/driver-compiler.md)')]
        accel = self._accel_node()
        if accel is None:
            return [DeviceReadiness(
                kind=DeviceKind.NPU, ready=False,
                reason=f'driver {driver!r} bound but no accel node under '
                       f'{self._accel_root} (is intel-level-zero installed?)')]
        return [DeviceReadiness(
            kind=DeviceKind.NPU, ready=True,
            details={'driver': driver, 'accel_node': accel})]

    # -- internals -----------------------------------------------------------

    def _find_npu(self):
        """(device_dir, pci_device_id) for the first NPU, or None."""
        try:
            entries = sorted(os.listdir(self._pci_root))
        except OSError:
            return None
        for entry in entries:
            device_dir = os.path.join(self._pci_root, entry)
            if (self._read(os.path.join(device_dir, 'vendor')) == '0x8086'
                    and self._read(os.path.join(device_dir, 'device'))
                    .replace('0x', '') in NPU_PCI_IDS):
                return device_dir, self._read(
                    os.path.join(device_dir, 'device')).replace('0x', '')
        return None

    def _driver_name(self, device_dir: str) -> str | None:
        driver_link = os.path.join(device_dir, 'driver')
        try:
            return os.path.basename(os.readlink(driver_link))
        except OSError:
            return None

    def _accel_node(self) -> str | None:
        try:
            entries = sorted(os.listdir(self._accel_root))
        except OSError:
            return None
        for entry in entries:
            if entry.startswith('accel'):
                return os.path.join(self._accel_root, entry)
        return None

    @staticmethod
    def _read(path: str) -> str:
        try:
            with open(path) as f:
                return f.read().strip()
        except OSError:
            return ''
