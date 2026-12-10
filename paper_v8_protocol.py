"""Table II SF5 correction; all unresolved simulator choices remain explicit v7 choices."""
import config
from paper_v7_protocol import configure as configure_v7
from paper_v5_protocol import ProblemCycle, test_cases, FAMILIES


def configure(family, case, queue_mode='arrival_fcfs', eligibility='full_pool'):
    configure_v7(family, case, queue_mode, eligibility)
    config.METHOD_VERSION = 8
    config.MACHINE_STATE_SF5_PAPER = True
