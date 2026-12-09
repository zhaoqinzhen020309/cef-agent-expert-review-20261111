from cef.runner import Runner
from cef.stable_selection import ObjectiveAdapter
from cef.tasks import TaskAdapter
import pytest

INSTANCE={'distance_matrix':[[0,1,1],[1,0,1],[1,1,0]]}

def test_completion_wait_does_not_accept_overtime():
    source='import time\ndef solve(instance,time_limit_s,seed):\n    time.sleep(0.65)\n    return {"solution":[0,1,2]}\n'
    result=Runner(.3,1024,completion_wait_s=2).case(source,ObjectiveAdapter(TaskAdapter('tsp')),INSTANCE,2025)
    assert not result['valid']
    assert result['error']=='TimeoutError: candidate late return'
    assert result['solver_elapsed'] > .3 + .25

def test_completion_wait_preserves_timely_result():
    source='def solve(instance,time_limit_s,seed):\n    return {"solution":[0,1,2]}\n'
    result=Runner(1,1024,completion_wait_s=2).case(source,ObjectiveAdapter(TaskAdapter('tsp')),INSTANCE,2025)
    assert result['valid'] and result['objective']==3

@pytest.mark.parametrize('bad',[True,-1,float('inf'),None])
def test_invalid_completion_wait(bad):
    with pytest.raises(ValueError):Runner(60,1024,completion_wait_s=bad)
