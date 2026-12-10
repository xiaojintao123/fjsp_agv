"""Paper Algorithm 1 plus an explicit, independently motivated FCFS interpretation.

The reference implementation is evidence about an interpretation, not author code.
No branch is selected based on its SP proximity to the published result.
"""
import config
from paper_v5_protocol import configure as configure_v5, ProblemCycle, test_cases, FAMILIES

QUEUE_MODES = ('assignment_fcfs', 'arrival_fcfs')
ELIGIBILITY_MODES = ('full_pool', 'ready_priority', 'ready_wait')


def configure(family, case, queue_mode='arrival_fcfs', eligibility='full_pool'):
    if queue_mode not in QUEUE_MODES or eligibility not in ELIGIBILITY_MODES:
        raise ValueError((queue_mode, eligibility))
    configure_v5(family, case)
    config.METHOD_VERSION = 7
    config.MACHINE_QUEUE_MODE = queue_mode
    config.DECODE_FILTER_ORDER = 'after_priority'
    config.AGV_RESERVE_WITHOUT_WAIT = False
    # The learned method keeps the paper's full anticipatory pool. Other values
    # are labelled baseline sensitivity experiments and never silently mixed.
    config.REQUIRE_READY_TASK = eligibility == 'ready_wait'
    config.TASK_CANDIDATES_READY_ONLY = eligibility == 'ready_wait'

