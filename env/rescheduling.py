"""Paper IV-G: cancel advance allocations and return disrupted operations to the pool."""
from collections import deque


class PaperReschedulingMixin:
    def _refresh_agv_queue(self, agv):
        location = self._agv_projected_location_current(agv)
        for task in agv.task_list:
            task['pickup_time'] = self.leg_transport(location, task['from'])
            location = task['to_loc']

    @staticmethod
    def _agv_projected_location_current(agv):
        if agv.current_task:
            task = agv.current_task
            return task['from'] if task.get('cancelled') else task['to_loc']
        return agv.location

    def _reschedule_operation(self, job, index, reason):
        """Cancel this operation and its lookahead; preserve loaded delivery trips."""
        for agv in self.agvs:
            task = agv.current_task
            if (task and task['job'] is job and task['op_idx'] == index
                    and agv.phase == 'delivery'):
                return False
        # A job can already be physically at the machine for the repeated operation.
        source = (job.location if job.current_op_idx == index else
                  ('raw_material' if index == 0 else
                   f'machine_{job.operations[index-1]["machine_id"]}'))
        for machine in self.machines:
            if machine.current_job is job and job.current_op_idx >= index:
                machine.total_busy_time -= max(0.0, machine.busy_until-self.current_time)
                machine.current_job = None
                machine.busy_until = self.current_time
            retained = deque()
            for queued in machine.input_buffer:
                op = machine.queue_operations.get(queued.job_id, queued.current_op_idx)
                if queued is job and op >= index:
                    machine.queue_operations.pop(job.job_id, None)
                    machine.queue_arrivals.pop((job.job_id, op), None)
                else:
                    retained.append(queued)
            machine.input_buffer = retained
            machine.remove_from_output_buffer(job)
        for agv in self.agvs:
            agv.task_list = deque(t for t in agv.task_list
                                  if not (t['job'] is job and t['op_idx'] >= index))
            task = agv.current_task
            if task and task['job'] is job and task['op_idx'] >= index and not task.get('cancelled'):
                if agv.phase == 'delivery':
                    raise RuntimeError('Cannot cancel a loaded delivery')
                if agv.phase == 'pickup':
                    # Complete the empty trip; do not teleport the vehicle.
                    task['cancelled'] = True
                    agv.total_transport_time -= task['delivery_duration']
                else:
                    agv.total_transport_time -= task['delivery_duration']
                    agv.current_task = None
                    agv.busy_until = self.current_time
            self._refresh_agv_queue(agv)
        self.task_pool = [t for t in self.task_pool
                          if not (t['job'] is job and t['op_idx'] >= index)]
        for operation in job.operations[index:]:
            operation['machine_id'] = None
        job.deliveries_completed = min(job.deliveries_completed, index)
        job.completed = False
        job.completion_time = None
        job.tasks_released = index+1
        job.pending_released = True
        job.transport_dst = (job.operations[index-1]['machine_id'] if index else None)
        assigned = set()
        for machine in self.machines:
            if machine.current_job is job:assigned.add(job.current_op_idx)
            if job in machine.input_buffer:
                assigned.add(machine.queue_operations.get(job.job_id, job.current_op_idx))
        for agv in self.agvs:
            tasks = list(agv.task_list)+([agv.current_task] if agv.current_task else [])
            assigned.update(t['op_idx'] for t in tasks if t['job'] is job and not t.get('cancelled'))
        job.assigned_count = len(assigned)
        self.task_pool.append(dict(job=job,type='to_machine',machine_type=job.operations[index]['machine_type'],
                                   op_idx=index, **{'from':source}, reschedule_reason=reason))
        self._attribute_cache.clear()
        self.n_rescheduled += 1
        return True

    def _reschedule_machine_queue(self, machines, reason, include_running=False):
        affected={}
        for machine in machines:
            if include_running and machine.current_job:
                job=machine.current_job;affected[job.job_id]=(job,job.current_op_idx)
            for job in list(machine.input_buffer):
                idx=machine.queue_operations.get(job.job_id,job.current_op_idx)
                if job.job_id not in affected or idx<affected[job.job_id][1]:
                    affected[job.job_id]=(job,idx)
        for job,idx in affected.values():self._reschedule_operation(job,idx,reason)

    def _restart_idle_agvs(self):
        for agv in self.agvs:
            if agv.is_idle and agv.task_list:
                agv.start_next_task(self.current_time,self.current_time)
