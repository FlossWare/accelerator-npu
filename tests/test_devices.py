#!/usr/bin/env python3
"""NpuDeviceProvider tests against fixture sysfs trees -- no hardware.

Discovery, readiness, and their failure reasons are separate facts; each
fixture exercises one machine state the real /sys tree can present.

Run:  python3 -m pytest tests/ -v
"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from accelerator import DeviceKind
from accelerator_npu import NpuDeviceProvider


def make_sysfs(pci_entries: dict, accel_entries: list | None = None,
               driver: str | None = None) -> str:
    """Build a fake /sys tree: {pci_address: {'vendor':…, 'device':…}}."""
    root = tempfile.mkdtemp(prefix='npu-sysfs-')
    for address, attrs in pci_entries.items():
        d = pathlib.Path(root) / 'devices' / address
        d.mkdir(parents=True)
        for key, value in attrs.items():
            (d / key).write_text(value + '\n')
        if driver is not None:
            (d / 'driver').symlink_to(f'/sys/bus/pci/drivers/{driver}')
    if accel_entries is not None:
        accel = pathlib.Path(root) / 'accel'
        accel.mkdir()
        for entry in accel_entries:
            (accel / entry).write_text('')
    return root


class NpuDeviceProviderTests(unittest.TestCase):
    def _provider(self, pci_root, accel_root):
        return NpuDeviceProvider(pci_root=pci_root, accel_root=accel_root)

    def test_discovered_when_present_with_driver(self):
        pci = make_sysfs({'0000:00:0b.0': {'vendor': '0x8086',
                                           'device': '0x7d1d'}},
                         driver='intel_npu')
        p = self._provider(pci + '/devices', pci + '/accel')
        info = p.discover()[0]
        self.assertTrue(info.present)
        self.assertEqual(info.pci_id, '8086:7d1d')
        self.assertEqual(info.driver, 'intel_npu')

    def test_absent_npu_reports_not_present(self):
        pci = make_sysfs({'0000:00:1f.0': {'vendor': '0x8086',
                                           'device': '0x0000'}})
        p = self._provider(pci + '/devices', pci + '/accel')
        info = p.discover()[0]
        self.assertFalse(info.present)
        readiness = p.ready_for(DeviceKind.NPU)
        self.assertFalse(readiness.ready)
        self.assertIn('no Intel NPU PCI device', readiness.reason)

    def test_present_without_driver_is_not_ready(self):
        pci = make_sysfs({'0000:00:0b.0': {'vendor': '0x8086',
                                           'device': '0x7d1d'}})
        p = self._provider(pci + '/devices', pci + '/accel')
        self.assertTrue(p.discover()[0].present)          # discovery fact
        readiness = p.ready_for(DeviceKind.NPU)           # readiness fact
        self.assertFalse(readiness.ready)
        self.assertIn('no driver bound', readiness.reason)

    def test_driver_without_accel_node_is_not_ready(self):
        pci = make_sysfs({'0000:00:0b.0': {'vendor': '0x8086',
                                           'device': '0x7d1d'}},
                         accel_entries=[], driver='intel_npu')
        p = self._provider(pci + '/devices', pci + '/accel')
        readiness = p.ready_for(DeviceKind.NPU)
        self.assertFalse(readiness.ready)
        self.assertIn('no accel node', readiness.reason)

    def test_fully_configured_npu_is_ready(self):
        pci = make_sysfs({'0000:00:0b.0': {'vendor': '0x8086',
                                           'device': '0x7d1d'}},
                         accel_entries=['accel0'], driver='intel_npu')
        p = self._provider(pci + '/devices', pci + '/accel')
        readiness = p.ready_for(DeviceKind.NPU)
        self.assertTrue(readiness.ready)
        self.assertEqual(readiness.details['driver'], 'intel_npu')
        self.assertEqual(readiness.details['accel_node'],
                         pci + '/accel/accel0')

    def test_missing_sysfs_root_is_absent_not_crash(self):
        p = self._provider('/nonexistent/pci', '/nonexistent/accel')
        self.assertFalse(p.discover()[0].present)
        self.assertFalse(p.ready_for(DeviceKind.NPU).ready)

    def test_other_intel_devices_are_not_the_npu(self):
        # An Intel USB controller must not match the NPU device id.
        pci = make_sysfs({'0000:00:14.0': {'vendor': '0x8086',
                                           'device': '0x7d1d'.replace('7d1d', '54ed')}})
        p = self._provider(pci + '/devices', pci + '/accel')
        self.assertFalse(p.discover()[0].present)


if __name__ == '__main__':
    unittest.main(verbosity=2)
