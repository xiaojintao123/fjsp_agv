import unittest
import config
from env.shop_env import ShopEnv
import test_correctness


class ReschedulingTests(unittest.TestCase):
    def setUp(self):
        config.apply_paper_caliber(seat_mode='eatp')
        config.apply_disturbance(jnew=0,breakdown=False,rework=False,transport=False)

    def env_job(self):
        e=ShopEnv(seed=9);e.reset();j=e.jobs[0]
        mid=next(iter(j.operations[0]['processing_times']))
        j.operations[0]['machine_id']=mid;j.location=f'machine_{mid}';j.deliveries_completed=1
        e.task_pool=[t for t in e.task_pool if t['job'] is not j]
        j.pending_released=False;j.tasks_released=1;j.assigned_count=1
        e.machines[mid].start_processing(j,0)
        return e,j,e.machines[mid]

    def test_failure_returns_running_operation_to_task_pool(self):
        e,j,m=self.env_job();e.current_time=1;e._break_machine(m,1)
        self.assertIsNone(m.current_job)
        tasks=[t for t in e.task_pool if t['job'] is j]
        self.assertEqual(len(tasks),1);self.assertEqual(tasks[0]['op_idx'],0)
        self.assertEqual(tasks[0]['from'],f'machine_{m.machine_id}')
        self.assertIsNone(j.operations[0]['machine_id']);self.assertEqual(j.current_op_idx,0)
        self.assertEqual(j.deliveries_completed,0);self.assertEqual(j.assigned_count,0)

    def test_rework_cancels_advance_machine_and_agv_allocations(self):
        e,j,m=self.env_job();e._maybe_release_task(j)
        idx=next(i for i,t in enumerate(e.task_pool) if t['job'] is j)
        mt=e.task_pool[idx]['machine_type'];mid=next(x.machine_id for x in e.machines if x.machine_type==mt)
        e.step((idx,mid,0))
        self.assertEqual(j.assigned_count,2)
        e._reschedule_operation(j,0,'job_rework')
        self.assertNotIn(j,e.machines[mid].input_buffer)
        self.assertIsNone(j.operations[1]['machine_id'])
        self.assertEqual(j.tasks_released,1)
        self.assertEqual(j.assigned_count,0)
        self.assertEqual(len([t for t in e.task_pool if t['job'] is j]),1)

    def test_loaded_delivery_is_not_cancelled(self):
        e=ShopEnv(seed=9);e.reset();j=e.jobs[0];a=e.agvs[0]
        mid=next(iter(j.operations[0]['processing_times']))
        e.step((0,mid,0));a.phase='delivery'
        self.assertFalse(e._reschedule_operation(j,0,'machine_repair'))
        self.assertIsNotNone(a.current_task)

    def test_repair_releases_same_type_input_buffer_tasks(self):
        e,j,m=self.env_job();m.current_job=None;m.busy_until=0
        m.reserve_operation(j,0);m.broken_until=5;e.current_time=5
        e._repair_machine(m,5)
        self.assertNotIn(j,m.input_buffer)
        self.assertTrue(any(t['job'] is j and t['reschedule_reason']=='machine_repair' for t in e.task_pool))

    def test_repeated_reschedule_preserves_physical_pickup_source(self):
        e,j,m=self.env_job();source=j.location
        e._reschedule_operation(j,0,'first')
        e._reschedule_operation(j,0,'second')
        self.assertEqual(next(t for t in e.task_pool if t['job'] is j)['from'],source)

    def test_repeated_cancellation_does_not_subtract_delivery_twice(self):
        e=ShopEnv(seed=9);e.reset();j=e.jobs[0]
        mid=next(iter(j.operations[0]['processing_times']))
        e.step((0,mid,0));a=e.agvs[0]
        e._reschedule_operation(j,0,'first');total=a.total_transport_time
        e._reschedule_operation(j,0,'second')
        self.assertEqual(a.total_transport_time,total)

    def test_cancellation_preserves_consumed_empty_trip_utilization(self):
        e=ShopEnv(seed=9);e.reset();j=e.jobs[0]
        mid=next(iter(j.operations[0]['processing_times']))
        e.step((0,mid,0));a=e.agvs[0]
        e.current_time=min(.1,a.current_task['pickup_end']/2)
        before=a.utilization(e.current_time)
        e._reschedule_operation(j,0,'repeat')
        self.assertAlmostEqual(a.utilization(e.current_time),before)


if __name__=='__main__':unittest.main()
