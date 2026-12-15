"""Device profiles, plus the energy and carbon accounting model.

All formulas are deliberately simple and explicit so they can be checked by hand:

    reference_seconds   = samples_processed * sec_per_sample_ref
    compute_seconds     = reference_seconds * device.speed_factor
    compute_energy_kWh  = device.power_w * compute_seconds / 3.6e6
    comm_energy_kWh     = MB_transferred * comm_kwh_per_mb
    CO2_g               = (compute_energy_kWh + comm_energy_kWh) * carbon_intensity_g_per_kWh

Compute time is modeled from the amount of work (samples processed), not measured wall
time. This makes every result reproducible and independent of the machine running the
simulation. All constants live in the config and are listed in the README as assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

J_PER_KWH = 3.6e6


@dataclass(frozen=True)
class DeviceProfile:
    name: str
    power_w: float        # average power draw while training (W)
    speed_factor: float   # seconds per reference-second (1.0 = reference laptop CPU)

    @property
    def joules_per_ref_second(self) -> float:
        return self.power_w * self.speed_factor


@dataclass
class ClientProfile:
    cid: int
    region: str
    device: DeviceProfile
    num_samples: int


def build_device_profiles(cfg: dict) -> dict[str, DeviceProfile]:
    return {name: DeviceProfile(name, float(d["power_w"]), float(d["speed_factor"]))
            for name, d in cfg["devices"].items()}


def assign_profiles(num_clients: int, regions: list[str], devices: dict[str, DeviceProfile],
                    sample_counts: list[int], seed: int) -> list[ClientProfile]:
    """Spread regions and devices evenly across clients, shuffled with ``seed``.

    Region and device are assigned independently, so every region has a mix of devices.
    """
    rng = np.random.default_rng(20_000 + seed)
    reg = [regions[i % len(regions)] for i in range(num_clients)]
    dev_names = list(devices)
    dev = [dev_names[i % len(dev_names)] for i in range(num_clients)]
    rng.shuffle(reg)
    rng.shuffle(dev)
    return [ClientProfile(i, reg[i], devices[dev[i]], int(sample_counts[i]))
            for i in range(num_clients)]


@dataclass
class EnergyReport:
    compute_kwh: float
    comm_kwh: float
    co2_g: float
    compute_seconds: float
    mb: float

    @property
    def total_kwh(self) -> float:
        return self.compute_kwh + self.comm_kwh


class EnergyModel:
    def __init__(self, sec_per_sample_ref: float, comm_kwh_per_mb: float):
        self.sec_per_sample_ref = sec_per_sample_ref
        self.comm_kwh_per_mb = comm_kwh_per_mb

    def compute_seconds(self, device: DeviceProfile, samples_processed: int) -> float:
        return samples_processed * self.sec_per_sample_ref * device.speed_factor

    def compute_kwh(self, device: DeviceProfile, samples_processed: int) -> float:
        return device.power_w * self.compute_seconds(device, samples_processed) / J_PER_KWH

    def comm_kwh(self, mb: float) -> float:
        return mb * self.comm_kwh_per_mb

    def report(self, device: DeviceProfile, samples_processed: int, mb: float,
               carbon_intensity: float) -> EnergyReport:
        ck = self.compute_kwh(device, samples_processed)
        mk = self.comm_kwh(mb)
        return EnergyReport(ck, mk, (ck + mk) * carbon_intensity,
                            self.compute_seconds(device, samples_processed), mb)

    def expected_update_co2(self, client: ClientProfile, local_epochs: float, mb: float,
                            carbon_intensity: float) -> float:
        """CO2 (g) the client would emit for one full local update right now.

        Used by the schedulers *before* training to rank clients.
        """
        samples = int(client.num_samples * local_epochs)
        return self.report(client.device, samples, mb, carbon_intensity).co2_g

    def expected_update_kwh(self, client: ClientProfile, local_epochs: float, mb: float) -> float:
        samples = int(client.num_samples * local_epochs)
        return self.compute_kwh(client.device, samples) + self.comm_kwh(mb)


def tensor_mb(num_elements: int, bytes_per_element: int = 4) -> float:
    return num_elements * bytes_per_element / 1e6
