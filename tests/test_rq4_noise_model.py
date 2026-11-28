import unittest
from importlib.metadata import PackageNotFoundError, version

from qiskit import QuantumCircuit

import rq4_noise_model as subject


def _names(circuit):
    return [inst.operation.name for inst in circuit.data]


def _runtime_version():
    try:
        return version("qiskit-ibm-runtime")
    except PackageNotFoundError:
        return None


class ProfileTests(unittest.TestCase):
    def test_profile_values(self):
        profile = subject.load_profile()
        self.assertEqual(f"{profile['t1_s'] * 1e6:.2f} {profile['t2_s'] * 1e6:.2f}", "99.60 77.93")
        self.assertEqual(f"{profile['gates']['sx']['duration_s'] * 1e9:.2f}", "35.56")
        self.assertEqual(f"{profile['gates']['sx']['depolarizing_parameter']:.4e}", "1.5123e-04")
        self.assertEqual(f"{profile['gates']['cx']['duration_s'] * 1e9:.2f}", "405.33")
        self.assertEqual(f"{profile['gates']['cx']['depolarizing_parameter']:.4e}", "4.3365e-03")
        self.assertEqual(profile["gates"]["rz"]["duration_s"], 0.0)
        self.assertEqual(f"{profile['measurement_duration_s'] * 1e6:.3f}", "5.202")
        self.assertEqual((profile["readout_0_to_1"], profile["readout_1_to_0"]), (0.0116, 0.0232))
        self.assertEqual((profile["reset_duration_s"], profile["reset_error"]), (1e-6, 0.001))

    @unittest.skipUnless(_runtime_version() == subject.load_profile()["source_package_version"],
                         "needs the qiskit-ibm-runtime version of the profile")
    def test_profile_is_the_snapshot_median(self):
        self.assertEqual(subject.snapshot_profile(), subject.load_profile())

    def test_invalid_relaxation_constants_are_rejected(self):
        profile = dict(subject.load_profile(), t2_s=1.0)
        with self.assertRaises(ValueError):
            subject.check_profile(profile)


class ChannelTests(unittest.TestCase):
    def setUp(self):
        self.profile = subject.load_profile()
        self.circuit = QuantumCircuit(2, 2)
        self.circuit.sx(0)
        self.circuit.rz(0.3, 0)
        self.circuit.cx(0, 1)
        self.circuit.measure(0, 0)
        self.circuit.reset(0)
        self.circuit.measure(1, 1)

    def test_scale_zero_adds_no_channel(self):
        channels = subject.NoiseChannels(self.profile, 0)
        self.assertEqual(_names(channels.compile(self.circuit)),
                         ["sx", "rz", "cx", "measure", "reset", "measure"])
        self.assertTrue(channels.readout.is_ideal())

    def test_channels_follow_gates_reads_and_resets(self):
        channels = subject.NoiseChannels(self.profile, 1)
        self.assertEqual(
            _names(channels.compile(self.circuit)),
            ["sx", "quantum_channel",          # gate error
             "rz",                             # no error
             "quantum_channel",                # qubit 1 waits for the sx
             "cx", "quantum_channel",
             "measure", "quantum_channel",     # relaxation over the measurement
             "reset", "quantum_channel", "quantum_channel",   # relaxation, then X error
             "measure", "quantum_channel"])
        self.assertFalse(channels.readout.is_ideal())

    def test_scale_multiplies_errors_and_divides_relaxation_times(self):
        channels = subject.NoiseChannels(self.profile, 2)
        relaxed = subject.thermal_relaxation_error(self.profile["t1_s"] / 2, self.profile["t2_s"] / 2, 1e-6)
        self.assertEqual(channels.thermal(1e-6), relaxed)
        self.assertIsNone(channels.thermal(0.0))
        self.assertIsNone(channels.gate_error("rz"))
        self.assertIsNotNone(channels.gate_error("cx"))

    def test_unsupported_instructions_are_rejected(self):
        barrier = QuantumCircuit(1)
        barrier.barrier(0)
        repeated = QuantumCircuit(1, 1)
        repeated.measure(0, 0)
        repeated.measure(0, 0)
        for circuit in (barrier, repeated):
            with self.assertRaises(ValueError):
                subject.NoiseChannels(self.profile, 1).compile(circuit)
        with self.assertRaises(ValueError):
            subject.NoiseChannels(self.profile, -1)

    def test_simulation_is_seeded(self):
        ideal = subject.simulate(self.circuit, self.profile, 0, 128, 7)
        self.assertEqual(sum(ideal.values()), 128)
        first = subject.simulate(self.circuit, self.profile, 2, 256, 11)
        self.assertEqual(first, subject.simulate(self.circuit, self.profile, 2, 256, 11))


if __name__ == "__main__":
    unittest.main()
