import unittest
import torch
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from snn_decomp.SpikingPattern import SpikingPattern


class TestSpikingPatternBasic(unittest.TestCase):
    """Test basic functionality of SpikingPattern."""

    def setUp(self):
        self.T = 100
        self.N = 50
        self.device = torch.device('cpu')

    def test_initialization(self):
        pattern = SpikingPattern(
            num_timesteps=self.T,
            num_neurons=self.N,
            device=self.device
        )
        self.assertEqual(pattern.num_timesteps, self.T)
        self.assertEqual(pattern.num_neurons, self.N)
        self.assertFalse(pattern._initialized)

    def test_record_spikes_dense(self):
        pattern = SpikingPattern(self.T, self.N, sparse_threshold=0.3)

        # Create dense spike pattern (high spike rate)
        spikes = torch.rand(self.T, self.N) > 0.5
        pattern.record_spikes(spikes)

        self.assertTrue(pattern._initialized)
        self.assertFalse(pattern.is_sparse)
        self.assertIsNotNone(pattern.spike_data)

    def test_record_spikes_sparse(self):
        pattern = SpikingPattern(self.T, self.N, sparse_threshold=0.3)

        # Create sparse spike pattern (low spike rate)
        spikes = torch.rand(self.T, self.N) > 0.9
        pattern.record_spikes(spikes)

        self.assertTrue(pattern._initialized)
        self.assertTrue(pattern.is_sparse)

    def test_get_spikes(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.zeros(self.T, self.N, dtype=torch.bool)
        spikes[10, [5, 10, 15]] = True

        pattern.record_spikes(spikes)

        spikes_at_10 = pattern.get_spikes(timestep=10)
        self.assertEqual(spikes_at_10.shape, (self.N,))
        self.assertTrue(spikes_at_10[5])
        self.assertTrue(spikes_at_10[10])
        self.assertTrue(spikes_at_10[15])
        self.assertFalse(spikes_at_10[0])

    def test_get_firing_indices(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.zeros(self.T, self.N, dtype=torch.bool)
        spikes[10, [5, 10, 15]] = True

        pattern.record_spikes(spikes)

        firing_idx = pattern.get_firing_indices(timestep=10)
        expected = torch.tensor([5, 10, 15])
        self.assertTrue(torch.all(firing_idx == expected))


class TestSpikingPatternOperators(unittest.TestCase):
    """Test operator overloads."""

    def setUp(self):
        self.T = 50
        self.N = 30

    def test_getitem(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.zeros(self.T, self.N, dtype=torch.bool)
        spikes[10, 5] = True

        pattern.record_spikes(spikes)

        self.assertTrue(pattern[5, 10])
        self.assertFalse(pattern[6, 10])

    def test_setitem(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.zeros(self.T, self.N, dtype=torch.bool)
        pattern.record_spikes(spikes)

        pattern[5, 10] = True
        self.assertTrue(pattern[5, 10])

        pattern[5, 10] = False
        self.assertFalse(pattern[5, 10])

    def test_equality(self):
        pattern1 = SpikingPattern(self.T, self.N)
        pattern2 = SpikingPattern(self.T, self.N)

        spikes = torch.rand(self.T, self.N) > 0.7
        pattern1.record_spikes(spikes)
        pattern2.record_spikes(spikes)

        self.assertEqual(pattern1, pattern2)

    def test_inequality(self):
        pattern1 = SpikingPattern(self.T, self.N)
        pattern2 = SpikingPattern(self.T, self.N)

        spikes1 = torch.rand(self.T, self.N) > 0.7
        spikes2 = torch.rand(self.T, self.N) > 0.7

        pattern1.record_spikes(spikes1)
        pattern2.record_spikes(spikes2)

        self.assertNotEqual(pattern1, pattern2)

    def test_subtraction(self):
        pattern1 = SpikingPattern(self.T, self.N)
        pattern2 = SpikingPattern(self.T, self.N)

        spikes1 = torch.zeros(self.T, self.N, dtype=torch.bool)
        spikes2 = torch.zeros(self.T, self.N, dtype=torch.bool)

        spikes1[10, [5, 10, 15]] = True
        spikes2[10, [10, 20]] = True

        pattern1.record_spikes(spikes1)
        pattern2.record_spikes(spikes2)

        diff = pattern1 - pattern2

        # Should have spikes at [5, 15] but not [10, 20]
        self.assertTrue(diff[5, 10])
        self.assertTrue(diff[15, 10])
        self.assertFalse(diff[10, 10])
        self.assertFalse(diff[20, 10])


class TestTemporalOperations(unittest.TestCase):
    """Test temporal operations."""

    def setUp(self):
        self.T = 100
        self.N = 50

    def test_negate(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.zeros(self.T, self.N, dtype=torch.bool)
        spikes[10, 5] = True

        pattern.record_spikes(spikes)

        # Negate spike
        negated = pattern.negate(neuron_idx=5, time_idx=10)
        self.assertFalse(negated[5, 10])

        # Negate non-spike
        negated2 = pattern.negate(neuron_idx=6, time_idx=10)
        self.assertTrue(negated2[6, 10])

    def test_first_spike_only(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.zeros(self.T, self.N, dtype=torch.bool)

        # Neuron 5 spikes at times 10, 20, 30
        spikes[10, 5] = True
        spikes[20, 5] = True
        spikes[30, 5] = True

        # Neuron 10 spikes at times 15, 25
        spikes[15, 10] = True
        spikes[25, 10] = True

        pattern.record_spikes(spikes)

        first_spike = pattern.first_spike_only()

        # Only first spikes should remain
        self.assertTrue(first_spike[5, 10])
        self.assertFalse(first_spike[5, 20])
        self.assertFalse(first_spike[5, 30])

        self.assertTrue(first_spike[10, 15])
        self.assertFalse(first_spike[10, 25])

        # Total spike count should be reduced
        self.assertEqual(first_spike.get_spike_count(), 2)


class TestAnalysisMethods(unittest.TestCase):
    """Test analysis and statistics methods."""

    def setUp(self):
        self.T = 100
        self.N = 50

    def test_spike_rate(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.rand(self.T, self.N) > 0.8
        pattern.record_spikes(spikes)

        rate = pattern.get_spike_rate()
        self.assertGreaterEqual(rate, 0.0)
        self.assertLessEqual(rate, 1.0)

    def test_spike_count(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.zeros(self.T, self.N, dtype=torch.bool)
        spikes[10, [5, 10, 15]] = True
        spikes[20, [7, 12]] = True

        pattern.record_spikes(spikes)

        self.assertEqual(pattern.get_spike_count(), 5)

    def test_firing_rates(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.zeros(self.T, self.N, dtype=torch.bool)

        # Neuron 5 fires 3 times
        spikes[[10, 20, 30], 5] = True

        pattern.record_spikes(spikes)

        firing_rates = pattern.get_firing_rates()
        self.assertEqual(firing_rates.shape, (self.N,))
        self.assertAlmostEqual(firing_rates[5].item(), 3.0 / self.T, places=5)
        self.assertEqual(firing_rates[0].item(), 0.0)


class TestMembraneRecording(unittest.TestCase):
    """Test membrane potential recording."""

    def setUp(self):
        self.T = 100
        self.N = 50

    def test_record_membrane(self):
        pattern = SpikingPattern(self.T, self.N)
        voltages = torch.randn(self.T, self.N)

        pattern.record_membrane(voltages)

        self.assertIsNotNone(pattern.membrane_data)
        self.assertEqual(pattern.membrane_data.shape, (self.T, self.N))


class TestSerialization(unittest.TestCase):
    """Test save/load functionality."""

    def setUp(self):
        self.T = 100
        self.N = 50
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_save_load_pt(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.rand(self.T, self.N) > 0.8
        pattern.record_spikes(spikes)

        filepath = Path(self.temp_dir) / "test.pt"
        pattern.save(str(filepath), format='pt')

        loaded = SpikingPattern.load(str(filepath))

        self.assertEqual(loaded.num_timesteps, self.T)
        self.assertEqual(loaded.num_neurons, self.N)
        self.assertEqual(pattern, loaded)

    def test_save_load_npz(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.rand(self.T, self.N) > 0.8
        pattern.record_spikes(spikes)

        filepath = Path(self.temp_dir) / "test.npz"
        pattern.save(str(filepath), format='npz')

        loaded = SpikingPattern.load(str(filepath))

        self.assertEqual(loaded.num_timesteps, self.T)
        self.assertEqual(loaded.num_neurons, self.N)

    def test_to_dict(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.rand(self.T, self.N) > 0.8
        pattern.record_spikes(spikes)

        data_dict = pattern.to_dict()

        self.assertIn('num_timesteps', data_dict)
        self.assertIn('num_neurons', data_dict)
        self.assertIn('spike_rate', data_dict)
        self.assertIn('spike_coordinates', data_dict)


class TestConversionMethods(unittest.TestCase):
    """Test sparse/dense conversion."""

    def setUp(self):
        self.T = 100
        self.N = 50

    def test_to_dense(self):
        pattern = SpikingPattern(self.T, self.N, sparse_threshold=0.3)
        spikes = torch.rand(self.T, self.N) > 0.9
        pattern.record_spikes(spikes)

        dense = pattern.to_dense()

        self.assertEqual(dense.shape, (self.T, self.N))
        self.assertEqual(dense.dtype, torch.bool)

    def test_to_sparse(self):
        pattern = SpikingPattern(self.T, self.N)
        spikes = torch.rand(self.T, self.N) > 0.5
        pattern.record_spikes(spikes)

        sparse = pattern.to_sparse()

        self.assertTrue(sparse.is_sparse)
        self.assertEqual(sparse.shape, (self.T, self.N))


if __name__ == '__main__':
    unittest.main()