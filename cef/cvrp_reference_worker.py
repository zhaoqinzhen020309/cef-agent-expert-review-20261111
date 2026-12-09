"""Trusted native Windows CVRP reference; original-matrix objective is recomputed."""
import json
import time
import sys

import numpy as np
from pyvrp import Model
from pyvrp.stop import MaxIterations, MaxRuntime
from .cvrp_data import route_objective


def main():
    request=json.load(sys.stdin); instance=request['instance']; started=time.monotonic()
    model=Model(); xy=instance['coordinates']; demand=instance['demands']; n=len(demand)
    locations=[model.add_location(float(x),float(y)) for x,y in xy]
    depot=model.add_depot(locations[0])
    for i in range(1,n):model.add_client(locations[i], delivery=demand[i])
    model.add_vehicle_type(num_available=n-1, capacity=instance['capacity'], start_depot=depot, end_depot=depot)
    matrix=np.asarray(instance['distance_matrix'])
    scale=1 if np.array_equal(matrix,np.rint(matrix)) else 1_000_000
    for i in range(n):
        for j in range(n):model.add_edge(locations[i], locations[j], distance=int(np.floor(matrix[i,j]*scale+.5)))
    iterations=MaxIterations(request['iterations']); runtime=MaxRuntime(request['seconds'])
    result=model.solve(lambda cost:iterations(cost) or runtime(cost), seed=request['seed'], display=False, collect_stats=False)
    if not result.best.is_feasible():raise ValueError('reference did not produce a feasible solution')
    # PyVRP 0.14 activities index clients separately from depots.
    routes=[[activity.idx+1 for activity in route if activity.is_client()] for route in result.best.routes()]
    record=dict(solution=routes, objective=route_objective(instance,routes),
        reference_kind='PyVRP_feasible_upper_bound_original_matrix', optimal=False,
        optimizer_distance_scale=scale, iterations=result.num_iterations, elapsed_s=time.monotonic()-started)
    print(json.dumps(record,allow_nan=False))


if __name__=='__main__':main()
