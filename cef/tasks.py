"""Only task input, seed, feasibility and objective live here; no edit policy."""
import math
from numbers import Integral
from pathlib import Path
import numpy as np

class TaskAdapter:
    def __init__(self,task,training_protocol=None):
        if task not in ('tsp','fssp','cvrp'): raise ValueError('unknown task')
        self.task=task
        self.training_protocol=training_protocol
    @property
    def description(self):
        if self.task=='cvrp':
            return ('Implement complete solve(instance,time_limit_s,seed)->{"solution":routes}. '
                'CVRP: node 0 is the depot, demands[0]=0; each route is a nonempty list of customer IDs, '
                'excluding depot markers. Every customer 1..n-1 is served exactly once; each route load '
                'must not exceed capacity; unlimited homogeneous vehicles, no split deliveries. '
                'Minimize closed depot-to-customers-to-depot distance using instance.distance_matrix exactly. '
                'instance also supplies coordinates, demands, capacity. All internal solver logic may change. '
                'Development uses 256 fixed EoH-S instances and 64 dynamic challenges. Formal fitness is '
                '0.5*fixed_mean_reference_gap_pct + 0.5*challenge_mean_reference_gap_pct, not the mean of 320 scores. '
                'References are feasible comparison costs, not certified optima; negative gaps are valid. '
                'External test coordinates and results are unavailable during research.')
        common='Implement the complete solve(instance, time_limit_s, seed) -> {"solution": permutation} module. All internal algorithms, functions and data structures may change; evaluator and resources may not. '
        if self.training_protocol=='relative_baseline_dynamic_v1':
            return common+'Symmetric Euclidean TSP: original64 and dynamic supplemental64, equal group weights. Minimize mean relative path-length difference percent to the immutable initial complete solver on the same matrices and execution contract. Negative values are retained. This is not an optimality gap. Supplemental challenges cover 100/500/1000 cities.'
        if self.training_protocol:
            return common+'Symmetric Euclidean TSP. Search uses fixed original64 plus supplemental64. Minimize the arithmetic mean of all 128 per-instance reference-gap percentages; each group has equal weight. Original references are author-supplied Concorde costs; supplemental references are independently numerically bounded unrounded tours with recorded lower bounds. References and group identities are hidden from the solver. Group scores describe the measured tradeoff; original-group performance is not guaranteed to remain unchanged.'
        return common+('Symmetric TSP: instance.distance_matrix is a square nonnegative matrix. Minimize tour length; search fitness is mean gap percentage relative to Concorde reference, hidden from solver.' if self.task=='tsp' else 'Permutation flowshop: instance.processing_times[job][machine] is a nonnegative matrix. All jobs visit machines in order. Minimize mean raw makespan.')
    @property
    def fitness_metric(self):
        if self.task=='cvrp':
            return dict(name='equal_group_reference_gap_pct',unit='percent',direction='minimize',
                aggregation='0.5*original256_mean_gap_pct + 0.5*supplement64_mean_gap_pct' if self.training_protocol else 'arithmetic_mean',
                groups=['original','supplement'] if self.training_protocol else [],
                reference='EoH-S author-supplied LKH costs on fixed development; independently validated feasible PyVRP upper bounds on generated challenges; not certified optima')
        if self.training_protocol=='relative_baseline_dynamic_v1':
            return dict(name='mean_relative_length_to_fixed_baseline_pct',unit='percent',direction='minimize',aggregation='arithmetic_mean; original64 + supplement64, equal group weights',groups=['original','supplement'],reference='one frozen legal execution of initial complete solver; not an optimum')
        if self.training_protocol:
            return dict(name='mean_reference_gap_pct',unit='percent',direction='minimize',
                aggregation='arithmetic_mean; 64 original + 64 supplement, equal group weights',
                groups=['original','supplement'],reference='mixed author references and independently numerically bounded tours')
        return dict(name='mean_gap' if self.task=='tsp' else 'mean_makespan',
                    unit='percent' if self.task=='tsp' else 'processing_time', direction='minimize',
                    aggregation='arithmetic_mean')
    def format_fitness(self,value):
        if value is None: return None
        return format(value,'.10g')+('%' if self.task in ('tsp','cvrp') else '')
    def aggregate_fitness(self,records):
        import statistics
        if self.task=='cvrp' and self.training_protocol:
            return statistics.fmean(statistics.fmean(r['fitness'] for r in records if r['training_group']==g)
                                    for g in ('original','supplement'))
        return statistics.fmean(r['fitness'] for r in records)
    def seed_source(self):
        return (Path(__file__).parent/'seeds'/f'{self.task}.py').read_text(encoding='utf-8')
    def load(self,row,*,matrix_array=False):
        if self.task=='cvrp':
            if 'instance' in row:
                out=dict(row['instance'])
            else:
                with np.load(row['path'],allow_pickle=False) as z:
                    out={k:z[k].tolist() for k in ('distance_matrix','coordinates','demands')}
                    out['capacity']=int(z['capacity'])
            from .cvrp_data import validate_instance
            validate_instance(out)
            if 'reference' in row:out['reference']=row['reference']
            return out
        if 'instance' in row:
            out=dict(row['instance'])
            if 'training_baseline' in row:out['training_baseline']=row['training_baseline']
            return out
        if self.task == 'tsp' and 'matrix_sha256' in row:
            from .cloud_tsplib import load_matrix
            matrix = load_matrix(row)
            return dict(distance_matrix=matrix if matrix_array else matrix.tolist(), reference=row['reference'])
        with np.load(row['path'],allow_pickle=False) as z:
            key='distance_matrix' if self.task=='tsp' else 'processing_times'
            arr=np.asarray(z[key],dtype=float)
        if not np.isfinite(arr).all() or (arr<0).any() or arr.ndim!=2: raise ValueError('invalid instance matrix')
        out={key:arr if matrix_array else arr.tolist()}
        if 'reference' in row: out['reference']=row['reference']
        if 'training_baseline' in row: out['training_baseline']=row['training_baseline']
        return out
    def solver_input(self,instance):
        if self.task=='cvrp':
            return {k:instance[k] for k in ('distance_matrix','coordinates','demands','capacity')}
        return {k:v for k,v in instance.items() if k not in ('reference','training_baseline')}
    def objective(self,instance,solution):
        """Validate a permutation and recompute its objective without references."""
        if self.task=='cvrp':
            from .cvrp_data import route_objective
            return route_objective(instance,solution)
        key='distance_matrix' if self.task=='tsp' else 'processing_times'
        p=instance[key]; n=len(p)
        if isinstance(solution, np.ndarray) and solution.ndim == 1:
            solution = solution.tolist()
        if (not isinstance(solution, (list, tuple)) or len(solution) != n
                or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) for x in solution)
                or sorted(solution) != list(range(n))):
            raise ValueError('solution must be a permutation of every index exactly once')
        solution = [int(x) for x in solution]
        if self.task=='tsp':
            objective=sum(p[solution[i]][solution[(i+1)%n]] for i in range(n))
        else:
            end=[0.]*len(p[0])
            for j in solution:
                for m in range(len(end)): end[m]=max(end[m],end[m-1] if m else 0)+p[j][m]
            objective=end[-1]
        if not math.isfinite(objective): raise ValueError('nonfinite objective')
        return float(objective)
    def score(self,instance,solution):
        objective=self.objective(instance,solution)
        if self.task in ('tsp','cvrp'):
            if self.training_protocol=='relative_baseline_dynamic_v1':
                from .relative_baseline import denominator, relative_score
                return objective,relative_score([objective],[denominator(instance)])
            ref=instance['reference']
            if ref<=0: raise ValueError('positive matched reference required')
            fitness=100*(objective/ref-1)
        else:
            fitness=objective
        return float(objective),float(fitness)
    @property
    def stage3_contract(self):
        return {
            'tsp': 'Use instance.distance_matrix. Return a permutation of all cities minimizing closed-tour length.',
            'fssp': 'Use instance.processing_times[job][machine]. Return a job permutation minimizing makespan.',
            'cvrp': 'Use instance.distance_matrix, demands and capacity. Return nonempty routes of customer IDs '
                    'without the depot 0. Serve every customer exactly once within capacity and minimize distance.'
        }[self.task]

    def stage3_sizes(self):
        return {'tsp': (128, 256, 512, 768), 'fssp': (20, 50, 100, 200),
                'cvrp': (32, 64, 128, 256)}[self.task]

    def stage3_frozen_board(self, seed):
        if self.task == 'tsp':
            from .ab_single_round_fixtures import load_ab_fixtures
            return load_ab_fixtures()['cold'].get(str(seed))
        return None

    def stage3_frozen_instance(self, case, row):
        from .fce_counterexample_witness import input_instance
        return input_instance(case, row)

    def stage3_instance(self, size, seed, *, dry_run=False):
        rng = np.random.default_rng(seed)
        if self.task == 'fssp':
            if dry_run:
                return dict(processing_times=[[8, 2], [6, 4], [4, 6], [2, 8]] + [[1, 1]] * (size - 4))
            return dict(processing_times=rng.integers(1, 100, size=(size, 10)).tolist())
        points = rng.random((size, 2))
        distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
        if dry_run and self.task == 'tsp':
            distances[:] = 4
            np.fill_diagonal(distances, 0)
            distances[:4, :4] = [[0, 4, 1, 9], [4, 0, 8, 1], [1, 8, 0, 4], [9, 1, 4, 0]]
        instance = dict(distance_matrix=distances.tolist())
        if self.task == 'cvrp':
            instance.update(coordinates=points.tolist(), capacity=40,
                            demands=[0, *rng.integers(1, 10, size=size - 1).tolist()])
        return instance

    def relabel(self, instance, seed):
        rng = np.random.default_rng(seed)
        if self.task == 'fssp':
            processing = instance['processing_times']
            order = rng.permutation(len(processing))
            if np.array_equal(order, np.arange(len(processing))):
                order[[0, 1]] = order[[1, 0]]
            return dict(processing_times=[processing[i] for i in order])
        distance = instance['distance_matrix']
        offset = int(self.task == 'cvrp')
        order = [*range(offset), *(rng.permutation(len(distance) - offset) + offset)]
        if order == list(range(len(distance))):
            order[offset], order[offset + 1] = order[offset + 1], order[offset]
        relabeled = dict(distance_matrix=[[distance[i][j] for j in order] for i in order])
        if self.task == 'cvrp':
            relabeled.update(capacity=instance['capacity'], coordinates=[instance['coordinates'][i] for i in order],
                             demands=[instance['demands'][i] for i in order])
        return relabeled

    def stage3_source(self, variant=0):
        """Generate a deterministic feasible seed and small alternative dry-run fixtures."""
        if self.task == 'cvrp':
            head = ("    n = len(instance['demands'])\n"
                    "    solution = [[i] for i in range(1, n)]\n")
            if variant:
                head += f'    solution = [list(range(1, {variant + 2}))] + solution[{variant + 1}:]\n'
        else:
            key = 'processing_times' if self.task == 'fssp' else 'distance_matrix'
            head = f"    n = len(instance[{key!r}])\n    solution = list(range(n))\n"
            if variant:
                if self.task == 'fssp':
                    head += ('    solution[:4] = [1, 2, 3, 0]\n' if variant == 1 else
                             '    solution[:4] = [3, 2, 1, 0]\n')
                else:
                    head += ('    solution[:4] = [0, 2, 1, 3]\n' if variant == 1 else
                             '    solution = min((solution, [0, 2, 3, 1] + solution[4:], '
                             '[0, 1, 3, 2] + solution[4:]), key=lambda route: sum('
                             'instance["distance_matrix"][a][b] for a, b in zip(route, route[1:] + route[:1])))\n')
        return ('def solve(instance, time_limit_s, seed, *, observer=None):\n' + head +
                '    if observer is not None:\n        observer(solution)\n    return {"solution": solution}\n')

    def group(self,instance):
        if self.task=='cvrp':return f"{len(instance['demands'])-1}customers_Q{instance['capacity']}"
        return str(len(instance['distance_matrix'])) if self.task=='tsp' else f"{len(instance['processing_times'])}x{len(instance['processing_times'][0])}"
