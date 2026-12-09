"""Feasible CVRP starting solver: randomized nearest insertion and intra-route 2-opt."""
import random
import time


def solve(instance, time_limit_s, seed):
    rng = random.Random(seed)
    distance = instance['distance_matrix']
    demands, capacity = instance['demands'], instance['capacity']
    deadline = time.monotonic() + max(0., time_limit_s - max(.03, .03*time_limit_s))
    best = [[i] for i in range(1, len(demands))]

    def cost(routes):
        return sum(distance[0][r[0]] + sum(distance[a][b] for a,b in zip(r,r[1:])) + distance[r[-1]][0] for r in routes)

    best_cost = cost(best)
    attempt = 0
    while time.monotonic() < deadline:
        remaining = set(range(1, len(demands)))
        routes = []
        while remaining:
            if time.monotonic() >= deadline:return {'solution':best}
            route, load, last = [], 0, 0
            while True:
                if time.monotonic() >= deadline:return {'solution':best}
                feasible = [i for i in remaining if load+demands[i] <= capacity]
                if not feasible:
                    break
                feasible.sort(key=lambda i:distance[last][i])
                node = feasible[0] if attempt == 0 else rng.choice(feasible[:min(3,len(feasible))])
                route.append(node); remaining.remove(node); load+=demands[node]; last=node
            routes.append(route)
        for route in routes:
            improved = True
            while improved and time.monotonic() < deadline:
                improved = False
                for i in range(len(route)-1):
                    if time.monotonic() >= deadline:break
                    for j in range(i+1,len(route)):
                        if j%16==0 and time.monotonic()>=deadline:break
                        a=route[i-1] if i else 0; b=route[i]; c=route[j]; d=route[j+1] if j+1<len(route) else 0
                        if distance[a][c]+distance[b][d] < distance[a][b]+distance[c][d]-1e-12:
                            route[i:j+1] = route[i:j+1][::-1]; improved=True
        value=cost(routes)
        if value < best_cost:best,best_cost=routes,value
        attempt+=1
    return {'solution':best}
