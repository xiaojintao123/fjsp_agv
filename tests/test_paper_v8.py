import json
import tempfile
import unittest
import numpy as np
import config
import agent.state_action as sa
from env.shop_env import ShopEnv
from paper_v8_protocol import configure


class PaperV8Tests(unittest.TestCase):
    def setUp(self):
        configure('nominal', dict(jnew=0))
        sa._NORMS.clear()
        sa.set_norm_training(False)

    def tearDown(self):
        config.MACHINE_STATE_SF5_PAPER = False
        config.METHOD_VERSION = 6
        config.MACHINE_QUEUE_MODE = 'assignment_fcfs'
        config.DECODE_FILTER_ORDER = 'before_priority'
        sa._NORMS.clear()
        sa.set_norm_training(True)

    def test_table_ii_sf5_contains_ctm_mean_and_std_for_all_candidates(self):
        env = ShopEnv(seed=2)
        env.reset()
        task = env.task_pool[0]
        ids = [m.machine_id for m in env.machines if m.machine_type == task['machine_type']]
        ctm = np.arange(1, len(ids)+1, dtype=float)*7
        for mid, value in zip(ids, ctm):
            env.machines[mid].busy_until = value
        env.machines[ids[0]].broken_until = 100
        state = sa.build_machine_state(env, task)
        self.assertEqual(len(state), 20)  # SF1-3:12; SF5:8, Table II.
        np.testing.assert_allclose(state[14:16], [ctm.mean(), ctm.std()], rtol=1e-6)
        self.assertAlmostEqual(float(state[17]), 1/len(ids), places=6)
        expected_dpt = []
        for mid in ids:
            op = task['job'].operations[task['op_idx']]
            expected_dpt.append(env.leg_transport(task['from'], f'machine_{mid}')
                                + op['processing_times'][mid])
        self.assertAlmostEqual(float(state[16]), float(np.mean(expected_dpt)), places=5)

    def test_saved_layout_restored_and_legacy_layout_stays_compatible(self):
        with tempfile.TemporaryDirectory() as folder:
            config.save_caliber(folder, {})
            config.MACHINE_STATE_SF5_PAPER = False
            config.apply_saved_caliber(folder)
            self.assertTrue(config.MACHINE_STATE_SF5_PAPER)
            from pathlib import Path
            path = Path(folder)/config.CALIBER_FILE
            record = json.loads(path.read_text(encoding='utf8'))
            record.pop('MACHINE_STATE_SF5_PAPER')
            path.write_text(json.dumps(record), encoding='utf8')
            config.apply_saved_caliber(folder)
            self.assertFalse(config.MACHINE_STATE_SF5_PAPER)


if __name__ == '__main__':
    unittest.main()
