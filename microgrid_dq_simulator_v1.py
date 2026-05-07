""""
Minimal modular AC microgrid simulator in synchronous dq frame.

Version 1.1:
- Balanced three-phase AC network represented in dq.
- Algebraic Ybus network with support for fixed-voltage buses.
- Modular devices connected by node_id.
- Physical placeholder devices: GFM voltage source, GFL current source, dynamic load.
- Designed so that devices can later be replaced by NN devices with the same step() interface.

Important modelling choice in this version:
- The first GFM is treated as a voltage-forming reference bus.
- The other devices inject currents.
- This avoids the floating-network problem that produced unrealistically large voltages.

Sign convention:
- Positive current means current injected into the network by the device.
- Loads inject negative current.

This is not an EMT model. It is an averaged dq / dynamic-phasor level model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


def clamp_norm(x: np.ndarray, max_norm: float) -> np.ndarray:
    """Limit the Euclidean norm of a 2D vector."""
    norm = float(np.linalg.norm(x))
    if norm > max_norm and norm > 0.0:
        return x * (max_norm / norm)
    return x


# -----------------------------------------------------------------------------
# Network definition
# -----------------------------------------------------------------------------


@dataclass
class Line:
    from_bus: int
    to_bus: int
    r_pu: float
    x_pu: float


class YBusDQNetwork:
    """
    Algebraic AC network in synchronous dq coordinates.

    For each branch with impedance Z = R + jX, the complex admittance is:
        y = 1 / Z = G + jB

    The equivalent dq real block is:
        [id]   [ G  -B ] [vd]
        [iq] = [ B   G ] [vq]

    The complete Ybus_dq has size (2N x 2N).

    Because a pure Ybus network has no absolute voltage reference, this class
    solves the network with one or more fixed-voltage buses. The GFM is therefore
    first represented as a voltage-forming bus.
    """

    def __init__(self, n_buses: int, lines: List[Line]):
        self.n_buses = n_buses
        self.lines = lines
        self.Ydq = self._build_ybus_dq()
        self.v = np.zeros(2 * n_buses)
        self.v[0::2] = 1.0
        self.v[1::2] = 0.0

    def _y_block(self, r: float, x: float) -> np.ndarray:
        z2 = r * r + x * x
        if z2 <= 0.0:
            raise ValueError("Line impedance must be non-zero.")
        g = r / z2
        b = -x / z2
        return np.array([[g, -b], [b, g]], dtype=float)

    def _build_ybus_dq(self) -> np.ndarray:
        n = self.n_buses
        Y = np.zeros((2 * n, 2 * n), dtype=float)

        for line in self.lines:
            i = line.from_bus
            j = line.to_bus
            if i < 0 or i >= n or j < 0 or j >= n:
                raise ValueError(f"Invalid line buses: {i} -> {j}")

            Yij = self._y_block(line.r_pu, line.x_pu)
            si = slice(2 * i, 2 * i + 2)
            sj = slice(2 * j, 2 * j + 2)

            Y[si, si] += Yij
            Y[sj, sj] += Yij
            Y[si, sj] -= Yij
            Y[sj, si] -= Yij

        return Y

    def solve_voltages(
        self,
        current_injections: np.ndarray,
        fixed_voltages: Dict[int, np.ndarray],
    ) -> np.ndarray:
        """
        Solve the algebraic network.

        Parameters
        ----------
        current_injections:
            Vector [id0, iq0, id1, iq1, ...] with known current injections.
            Values at fixed-voltage buses are ignored.
        fixed_voltages:
            Dictionary {bus_id: np.array([vd, vq])}. At least one bus should be
            fixed to provide the voltage reference.
        """
        n = self.n_buses
        if current_injections.shape != (2 * n,):
            raise ValueError("Invalid current vector size.")
        if not fixed_voltages:
            raise ValueError("At least one fixed-voltage bus is required.")

        fixed_idx: List[int] = []
        v_fixed_values: List[float] = []
        for bus, v_dq in fixed_voltages.items():
            if bus < 0 or bus >= n:
                raise ValueError(f"Invalid fixed bus: {bus}")
            fixed_idx.extend([2 * bus, 2 * bus + 1])
            v_fixed_values.extend([float(v_dq[0]), float(v_dq[1])])

        fixed_idx_arr = np.array(fixed_idx, dtype=int)
        unknown_idx_arr = np.array([idx for idx in range(2 * n) if idx not in fixed_idx], dtype=int)
        v_fixed = np.array(v_fixed_values, dtype=float)

        v = np.zeros(2 * n)
        v[fixed_idx_arr] = v_fixed

        if len(unknown_idx_arr) > 0:
            Yuu = self.Ydq[np.ix_(unknown_idx_arr, unknown_idx_arr)]
            Yuf = self.Ydq[np.ix_(unknown_idx_arr, fixed_idx_arr)]
            iu = current_injections[unknown_idx_arr]
            rhs = iu - Yuf @ v_fixed
            v_unknown = np.linalg.solve(Yuu, rhs)
            v[unknown_idx_arr] = v_unknown

        self.v = v
        return self.v.copy()

    def compute_network_injections(self) -> np.ndarray:
        """Return I = Y V for the current network voltage vector."""
        return self.Ydq @ self.v

    def get_bus_voltage(self, bus_id: int) -> np.ndarray:
        return self.v[2 * bus_id : 2 * bus_id + 2].copy()


# -----------------------------------------------------------------------------
# Device models
# -----------------------------------------------------------------------------


class BaseDevice:
    """Base class for physical or neural-network devices."""

    is_voltage_source = False

    def __init__(self, node_id: int, name: str):
        self.node_id = node_id
        self.name = name

    def step(self, v_dq: np.ndarray, t: float, dt: float) -> np.ndarray:
        """Return injected current [id, iq] in pu."""
        raise NotImplementedError

    def get_fixed_voltage(self, t: float) -> np.ndarray:
        raise NotImplementedError

    def get_states(self) -> Dict[str, float]:
        return {}


class GFMVoltageSource(BaseDevice):
    """
    First robust GFM placeholder: fixed voltage-forming bus.

    This is not yet a complete GFM controller. It represents the minimum
    voltage-forming behaviour needed to make the network well-posed.
    """

    is_voltage_source = True

    def __init__(
        self,
        node_id: int,
        v_ref_dq: np.ndarray = np.array([1.0, 0.0]),
        name: str = "GFM_voltage_source",
    ):
        super().__init__(node_id=node_id, name=name)
        self.v_ref_dq = np.array(v_ref_dq, dtype=float)

    def get_fixed_voltage(self, t: float) -> np.ndarray:
        return self.v_ref_dq.copy()

    def step(self, v_dq: np.ndarray, t: float, dt: float) -> np.ndarray:
        # Its current is obtained after solving the network: I = YV.
        return np.zeros(2)


class GFLDevice(BaseDevice):
    """
    Simple grid-following current injection model.

    It injects current corresponding approximately to P_ref and Q_ref.
    """

    def __init__(
        self,
        node_id: int,
        p_ref: Callable[[float], float] | float = 0.30,
        q_ref: Callable[[float], float] | float = 0.00,
        tau_i: float = 0.02,
        i_max: float = 1.5,
        name: str = "GFL",
    ):
        super().__init__(node_id=node_id, name=name)
        self.p_ref = p_ref
        self.q_ref = q_ref
        self.tau_i = tau_i
        self.i_max = i_max
        self.i_dq = np.zeros(2)

    def _value(self, ref: Callable[[float], float] | float, t: float) -> float:
        return float(ref(t)) if callable(ref) else float(ref)

    def step(self, v_dq: np.ndarray, t: float, dt: float) -> np.ndarray:
        vd, vq = float(v_dq[0]), float(v_dq[1])
        p = self._value(self.p_ref, t)
        q = self._value(self.q_ref, t)

        v2 = max(vd * vd + vq * vq, 1e-4)
        id_ref = (vd * p + vq * q) / v2
        iq_ref = (vq * p - vd * q) / v2
        i_ref = clamp_norm(np.array([id_ref, iq_ref]), self.i_max)

        alpha = min(max(dt / self.tau_i, 0.0), 1.0)
        self.i_dq = self.i_dq + alpha * (i_ref - self.i_dq)
        self.i_dq = clamp_norm(self.i_dq, self.i_max)
        return self.i_dq.copy()

    def get_states(self) -> Dict[str, float]:
        return {"id": float(self.i_dq[0]), "iq": float(self.i_dq[1])}


class DynamicLoad(BaseDevice):
    """
    Dynamic PQ load with first-order active and reactive power dynamics.

    The device consumes power, so injected current is negative.
    """

    def __init__(
        self,
        node_id: int,
        p_load: Callable[[float], float] | float = 0.60,
        q_load: Callable[[float], float] | float = 0.15,
        tau_p: float = 0.05,
        tau_q: float = 0.05,
        i_max: float = 2.0,
        name: str = "DynamicLoad",
    ):
        super().__init__(node_id=node_id, name=name)
        self.p_load = p_load
        self.q_load = q_load
        self.tau_p = tau_p
        self.tau_q = tau_q
        self.i_max = i_max
        self.p_state = 0.0
        self.q_state = 0.0

    def _value(self, ref: Callable[[float], float] | float, t: float) -> float:
        return float(ref(t)) if callable(ref) else float(ref)

    def step(self, v_dq: np.ndarray, t: float, dt: float) -> np.ndarray:
        p_target = self._value(self.p_load, t)
        q_target = self._value(self.q_load, t)

        self.p_state += min(max(dt / self.tau_p, 0.0), 1.0) * (p_target - self.p_state)
        self.q_state += min(max(dt / self.tau_q, 0.0), 1.0) * (q_target - self.q_state)

        vd, vq = float(v_dq[0]), float(v_dq[1])
        v2 = max(vd * vd + vq * vq, 1e-4)

        id_cons = (vd * self.p_state + vq * self.q_state) / v2
        iq_cons = (vq * self.p_state - vd * self.q_state) / v2
        i_inj = -np.array([id_cons, iq_cons])
        return clamp_norm(i_inj, self.i_max)

    def get_states(self) -> Dict[str, float]:
        return {"P_load": float(self.p_state), "Q_load": float(self.q_state)}


# -----------------------------------------------------------------------------
# Simulation coordinator
# -----------------------------------------------------------------------------


class MicrogridCoordinator:
    """Coordinates devices and network."""

    def __init__(self, network: YBusDQNetwork, devices: List[BaseDevice], dt: float, t_final: float):
        self.network = network
        self.devices = devices
        self.dt = dt
        self.t_final = t_final
        self.n_steps = int(np.floor(t_final / dt)) + 1

    def run(self) -> Dict[str, np.ndarray]:
        n = self.network.n_buses
        time = np.zeros(self.n_steps)
        voltages = np.zeros((self.n_steps, n, 2))
        currents = np.zeros((self.n_steps, n, 2))
        powers_p = np.zeros((self.n_steps, n))
        powers_q = np.zeros((self.n_steps, n))

        for k in range(self.n_steps):
            t = k * self.dt
            time[k] = t

            i_vec = np.zeros(2 * n)
            fixed_voltages: Dict[int, np.ndarray] = {}

            for device in self.devices:
                if device.is_voltage_source:
                    fixed_voltages[device.node_id] = device.get_fixed_voltage(t)
                else:
                    v_node = self.network.get_bus_voltage(device.node_id)
                    i_dq = device.step(v_node, t, self.dt)
                    i_vec[2 * device.node_id : 2 * device.node_id + 2] += i_dq

            self.network.solve_voltages(i_vec, fixed_voltages=fixed_voltages)

            # Compute current supplied by voltage-forming buses from I = YV.
            yv = self.network.compute_network_injections()
            for device in self.devices:
                if device.is_voltage_source:
                    i_vec[2 * device.node_id : 2 * device.node_id + 2] = yv[
                        2 * device.node_id : 2 * device.node_id + 2
                    ]

            for bus in range(n):
                v_dq = self.network.get_bus_voltage(bus)
                i_dq = i_vec[2 * bus : 2 * bus + 2]
                voltages[k, bus, :] = v_dq
                currents[k, bus, :] = i_dq

                vd, vq = v_dq
                id_, iq = i_dq
                powers_p[k, bus] = vd * id_ + vq * iq
                powers_q[k, bus] = vq * id_ - vd * iq

        return {
            "time": time,
            "voltages": voltages,
            "currents": currents,
            "P": powers_p,
            "Q": powers_q,
        }


# -----------------------------------------------------------------------------
# Example case: 3-bus microgrid
# -----------------------------------------------------------------------------


def step_signal(t: float, t_step: float, before: float, after: float) -> float:
    return before if t < t_step else after


def build_case_3bus() -> MicrogridCoordinator:
    # Topology: bus 0 -- bus 1 -- bus 2
    lines = [
        Line(from_bus=0, to_bus=1, r_pu=0.02, x_pu=0.08),
        Line(from_bus=1, to_bus=2, r_pu=0.03, x_pu=0.10),
    ]
    network = YBusDQNetwork(n_buses=3, lines=lines)

    p_load_profile = lambda t: step_signal(t, t_step=0.5, before=0.45, after=0.75)
    q_load_profile = lambda t: step_signal(t, t_step=0.5, before=0.10, after=0.20)
    p_gfl_profile = lambda t: step_signal(t, t_step=1.0, before=0.25, after=0.35)

    devices: List[BaseDevice] = [
        GFMVoltageSource(node_id=0, v_ref_dq=np.array([1.0, 0.0])),
        GFLDevice(node_id=1, p_ref=p_gfl_profile, q_ref=0.0, tau_i=0.03, i_max=1.5),
        DynamicLoad(node_id=2, p_load=p_load_profile, q_load=q_load_profile, tau_p=0.08, tau_q=0.08, i_max=2.0),
    ]

    return MicrogridCoordinator(network=network, devices=devices, dt=5e-4, t_final=2.0)


def print_diagnostics(results: Dict[str, np.ndarray]) -> None:
    v = results["voltages"]
    i = results["currents"]
    P = results["P"]
    Q = results["Q"]
    v_mag = np.sqrt(v[:, :, 0] ** 2 + v[:, :, 1] ** 2)
    i_mag = np.sqrt(i[:, :, 0] ** 2 + i[:, :, 1] ** 2)

    print("Voltage magnitude min/max per bus:")
    for bus in range(v_mag.shape[1]):
        print(f"Bus {bus}: min={v_mag[:, bus].min():.4f}, max={v_mag[:, bus].max():.4f}")

    print("Current magnitude min/max per bus:")
    for bus in range(i_mag.shape[1]):
        print(f"Bus {bus}: min={i_mag[:, bus].min():.4f}, max={i_mag[:, bus].max():.4f}")

    print("Final powers per bus:")
    for bus in range(P.shape[1]):
        print(f"Bus {bus}: P={P[-1, bus]:.4f} pu, Q={Q[-1, bus]:.4f} pu")
    print(f"Total final P injection = {P[-1, :].sum():.6f} pu")
    print(f"Total final Q injection = {Q[-1, :].sum():.6f} pu")


def plot_results(results: Dict[str, np.ndarray]) -> None:
    t = results["time"]
    v = results["voltages"]
    i = results["currents"]
    P = results["P"]

    v_mag = np.sqrt(v[:, :, 0] ** 2 + v[:, :, 1] ** 2)
    i_mag = np.sqrt(i[:, :, 0] ** 2 + i[:, :, 1] ** 2)

    plt.figure(figsize=(10, 5))
    for bus in range(v.shape[1]):
        plt.plot(t, v_mag[:, bus], label=f"Bus {bus}")
    plt.xlabel("Time [s]")
    plt.ylabel("Voltage magnitude [pu]")
    plt.title("Bus voltage magnitudes")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.figure(figsize=(10, 5))
    for bus in range(i.shape[1]):
        plt.plot(t, i_mag[:, bus], label=f"Bus {bus}")
    plt.xlabel("Time [s]")
    plt.ylabel("Injected current magnitude [pu]")
    plt.title("Device current magnitudes")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.figure(figsize=(10, 5))
    for bus in range(P.shape[1]):
        plt.plot(t, P[:, bus], label=f"Bus {bus}")
    plt.xlabel("Time [s]")
    plt.ylabel("Active power injection [pu]")
    plt.title("Active power by bus")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.show()

def print_key_samples(results):
    t = results["time"]
    v = results["voltages"]
    i = results["currents"]
    P = results["P"]
    Q = results["Q"]

    v_mag = np.sqrt(v[:, :, 0]**2 + v[:, :, 1]**2)
    i_mag = np.sqrt(i[:, :, 0]**2 + i[:, :, 1]**2)

    sample_times = [0.0, 0.49, 0.51, 0.99, 1.01, 2.0]

    print("\n=== KEY NUMERICAL SAMPLES ===")
    for ts in sample_times:
        k = int(np.argmin(np.abs(t - ts)))
        print(f"\n--- t = {t[k]:.4f} s ---")
        for bus in range(v.shape[1]):
            print(
                f"Bus {bus}: "
                f"Vmag={v_mag[k,bus]:.4f}, "
                f"vd={v[k,bus,0]:.4f}, vq={v[k,bus,1]:.4f}, "
                f"Imag={i_mag[k,bus]:.4f}, "
                f"id={i[k,bus,0]:.4f}, iq={i[k,bus,1]:.4f}, "
                f"P={P[k,bus]:.4f}, Q={Q[k,bus]:.4f}"
            )
        print(f"Total P = {P[k,:].sum():.6f}")
        print(f"Total Q = {Q[k,:].sum():.6f}")

if __name__ == "__main__":
    sim = build_case_3bus()
    results = sim.run()
    print_diagnostics(results)
    print_key_samples(results)
    plot_results(results)
